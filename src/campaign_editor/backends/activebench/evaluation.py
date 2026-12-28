"""Editable, fixed evaluation cameras using ActiveBench's existing samplers.

The draft stores camera centers and poses. Preparing references never silently
resamples them. Exposure labels are measured again against every dynamic profile
and the clean class requires both zero sampled exposure and swept clearance.
"""

import copy
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
import zlib

import numpy as np

from activebench.common.camera import CameraPose
from activebench.common.image import save_rgb_png
from activebench.common.transforms_export import export_transforms_json, frame_from_pose
from activebench.configuration import digest, file_digest, input_file_hashes, reference_scene, write_json
from activebench.eval.shared_eval import select_two_pole
from activebench.eval import catalog_sampling as sampling
from activebench.eval.surface_samples import SurfaceSampleConfig, build_surface_samples
from .measurements import REGIONAL_PROTOCOL, attach_measurement


def _positive(value, label, *, integer=False):
    if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
        raise ValueError(label + " must be finite and positive")
    if integer and int(value) != value:
        raise ValueError(label + " must be an integer")
    return int(value) if integer else float(value)


def _uniform(scene):
    settings = scene["evaluation"]["uniform"]
    count = _positive(settings["count"], "uniform count", integer=True)
    resolution = _positive(settings.get("resolution", 512), "uniform resolution", integer=True)
    minimum = _positive(settings.get("min_valid_fraction", 0.5), "minimum valid fraction")
    if minimum > 1:
        raise ValueError("minimum valid fraction must not exceed one")
    return settings, count, resolution, minimum


def cube_payload(payload, scene_draft):
    """Return a clean square 90-degree evaluation camera without altering input."""
    _, _, resolution, _ = _uniform(scene_draft)
    result = copy.deepcopy(payload)
    result.update(distractors=[], humans=[])
    result["habitat"].update(width=resolution, height=resolution, hfov=90.0)
    return result


def _check_cube(sim):
    intrinsics = sim.intrinsics
    if (intrinsics.width != intrinsics.height or
            not np.isclose(intrinsics.fx, intrinsics.width / 2, rtol=1e-6) or
            not np.isclose(intrinsics.fy, intrinsics.height / 2, rtol=1e-6)):
        raise ValueError("uniform cube sampling requires a square 90-degree simulator; use cube_payload")


def _surface(sim, scene):
    evaluation = scene.get("evaluation", {})
    recipe = evaluation.get("uniform", {}).get("surface_recipe", evaluation.get("surface", {}))
    cfg = SurfaceSampleConfig(**recipe)
    samples = build_surface_samples(sim, cfg)
    if len(samples.points) == 0 or not np.isfinite(samples.points).all():
        raise ValueError("clean reference surface is empty or nonfinite")
    return samples


def _workspace_box(scene):
    """The scene's declared flight workspace box (habitat.workspace_aabb), or None (scene_declared_workspace_v1)."""
    declared = scene.get("config", {}).get("habitat", {}).get("workspace_aabb")
    if declared is None:
        return None
    from activebench.gs_workspace import declared_workspace
    return declared_workspace(declared)[0]


def _inside(box, position):
    position = np.asarray(position, dtype=float)
    return bool(np.all(position >= box[0]) and np.all(position <= box[1]))


def sample_uniform(sim, scene_draft):
    """Sample navigable camera centers; callers persist the returned positions.

    A scene that declares a workspace box (habitat.workspace_aabb) rejects every camera center outside it, in the
    same walk over the ranked candidates as the depth-validity rejections: the navmesh also covers reflection regions
    (behind GS mirror walls), and the seed, ranking and the selection inside the box stay as before.
    """
    _check_cube(sim)
    options, count, _, minimum = _uniform(scene_draft)
    samples = _surface(sim, scene_draft)
    seed = int(options.get("seed", 20260727))
    height = float(options.get("eye_height_m", 1.4))
    box = _workspace_box(scene_draft)
    candidates = sampling.standing_points(sim, samples.points, count,
        float(options.get("min_clearance_m", 0.75)), seed, height,
        float(options.get("clearance_band_m", 0.5)),
        pool=count * int(options.get("candidate_factor", 8)),
        clearance_floor=float(options.get("clearance_floor_m", 0.4)))
    points, rejected, fractions = [], [], []
    for floor in candidates:
        eye_height = height
        if options.get("eye_placement", "mid-height") == "mid-height":
            eye_height = sampling.mid_height_correction(sim, floor, height)
        poses = sampling.cube_poses(np.asarray([floor]), eye_height)
        if box is not None and not _inside(box, poses[0].position):
            rejected.append({"position": poses[0].position.tolist(), "outside_workspace_box": True})
            continue
        valid = [float((sim.render_clean(pose)["depth"] > 0).mean()) for pose in poses]
        if any(fraction < minimum for fraction in valid):
            rejected.append({"position": poses[0].position.tolist(), "valid_depth_fractions": valid})
            continue
        points.append(poses[0].position.tolist())
        fractions.append(valid)
        if len(points) == count:
            break
    result = dict(points=points, requested=count, selected=len(points), seed=seed,
        valid_depth_fractions=fractions, rejected=rejected,
        shortfalls=[] if len(points) == count else ["uniform: %d/%d valid camera centers" % (len(points), count)],
        protocol="uniform-cube", camera_centers=True)
    if box is not None:
        result["workspace_box"] = box.tolist()
    return result


def _regional_options(scene):
    options = scene["evaluation"]["regional"]
    interval = _positive(options.get("reference_interval_s", 1.0), "reference interval")
    clearance_dt = _positive(options.get("clearance_dt_s", 0.1), "clearance interval")
    threshold = _positive(options.get("severe_threshold", 0.4), "severe threshold")
    if threshold > 1:
        raise ValueError("severe threshold must not exceed one")
    margin = float(options.get("clean_margin_m", 0.25))
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("clean margin must be finite and nonnegative")
    return options, interval, clearance_dt, threshold, margin


def _group(config):
    from activebench.configuration import cell_identity
    scene, _, seed = cell_identity(config)
    return "%s__s%d" % (scene, seed)


def _config_contract(configs):
    if set(configs) != {"d0", "d1", "d2", "d3"}:
        raise ValueError("evaluation requires exactly d0, d1, d2, d3 configs")
    clean = configs["d0"]
    if clean.get("distractors") or clean.get("humans"):
        raise ValueError("d0 must contain no actors")
    for difficulty, config in configs.items():
        if (_group(config) != _group(clean) or reference_scene(config) != reference_scene(clean) or
                config["campaign"]["difficulty"] != difficulty or
                config.get("episode", {}).get("max_sim_time") != clean.get("episode", {}).get("max_sim_time")):
            raise ValueError("all difficulties must share scene, seed, camera, start and duration")
    return _group(clean)


def _view(value):
    position = np.asarray(value["position"], dtype=float)
    angles = np.asarray([value.get("yaw", 0), value.get("pitch", 0)], dtype=float)
    if position.shape != (3,) or not np.isfinite(position).all() or not np.isfinite(angles).all():
        raise ValueError("regional camera must contain a finite position/yaw/pitch")
    return CameraPose.from_xyz_yaw_pitch(position, yaw=angles[0], pitch=angles[1])


def _candidate(sim, value):
    pose = _view(value)
    clean = sim.render_clean(pose)
    if float((clean["depth"] > 0.25).mean()) <= sampling.MIN_CLEAR_FRAC:
        raise ValueError("regional edited view sees insufficient scene geometry")
    candidate = sampling.Candidate(pose, value.get("stratum", "edited"),
        clean["rgb"][..., :3].copy(), clean["depth"].copy())
    candidate.visible_points = sampling.visible_region_points(candidate, sim.intrinsics)
    return candidate


def _clean_candidates(spec, payload, candidates, duration, margin, dt):
    from activebench.eval.shared_eval import sweep_centers, certify_clean
    trajectories, radii = [], []
    for index, actor in enumerate(spec.scene.distractors):
        trajectories.append(actor.build_trajectory(seed=spec.scene.trajectory_seed + index))
        raw = payload["distractors"][index]
        radii.append(float(raw.get("object_diag_m", 1.0)) * float(raw.get("scale") or 1.0) / 2)
    centers, sizes = sweep_centers(trajectories, radii, duration, dt=dt)
    for human in spec.scene.humans:
        trajectory = human.build_trajectory()
        times, positions = trajectory.data[:2]
        roots = positions[times <= duration + 1e-8, trajectory.index].copy()
        roots[:, 1] += human.body_height / 2
        radius = np.hypot(human.body_height / 2, human.body_radius)
        centers = np.concatenate([centers, roots])
        sizes = np.concatenate([sizes, np.full(len(roots), radius)])
    return np.asarray([certify_clean(candidate.visible_points, centers, sizes, margin) for candidate in candidates])


def _measure(sim_factory, configs, scene, candidates):
    from activebench.episode import EpisodeSpec
    _, interval, clearance_dt, threshold, margin = _regional_options(scene)
    duration = float(configs["d0"]["episode"]["max_sim_time"])
    times = np.arange(0, duration + 1e-9, interval)
    if len(times) > np.iinfo(np.uint16).max:
        raise ValueError("reference times exceed uint16 occlusion counter capacity")
    counts, certified = {}, {}
    for difficulty in ("d1", "d2", "d3"):
        payload = configs[difficulty]
        spec = EpisodeSpec.from_dict(payload)
        sim = sim_factory(payload)
        try:
            if sim.intrinsics != candidates[0]._intrinsics:
                raise ValueError("regional probe cameras must match across difficulties")
            counts[difficulty] = sampling.occlusion_counts(sim, candidates, times)
            certified[difficulty] = _clean_candidates(spec, payload, candidates, duration, margin, clearance_dt)
        finally:
            sim.close()
    fractions = {d: np.asarray([float((count > 0).mean()) for count in values]) for d, values in counts.items()}
    labels = {i: {d: "severe" if fractions[d][i] >= threshold else
        "clean" if certified[d][i] and fractions[d][i] == 0 else "mixed"
        for d in fractions} for i in range(len(candidates))}
    return counts, certified, fractions, labels, times


def _route_points(configs):
    from activebench.episode import EpisodeSpec
    result = []
    for difficulty in ("d1", "d2", "d3"):
        spec = EpisodeSpec.from_dict(configs[difficulty])
        for human in spec.scene.humans:
            trajectory = human.build_trajectory()
            result.extend(trajectory.data[1][::30, trajectory.index].tolist())
        for actor in configs[difficulty].get("distractors", []):
            trajectory = actor.get("trajectory", {})
            result.extend(trajectory.get("waypoints", [trajectory["center"]] if "center" in trajectory else []))
    return result


def _candidate_view(candidate):
    return dict(position=candidate.pose.position.tolist(), yaw=candidate.pose.yaw, pitch=candidate.pose.pitch,
                stratum=candidate.stratum)


def _regional_summary(candidates, counts, certified, fractions, labels, indices, options):
    persistent = {d: [float((count >= 2).mean()) for count in values] for d, values in counts.items()}
    return _summary_from_stats([_candidate_view(c) for c in candidates], persistent, certified, fractions, labels,
                               indices, options)


def _summary_from_stats(views, persistent, certified, fractions, labels, indices, options):
    """The regional summary of the selected ``indices`` from per-candidate statistics (no per-pixel counts)."""
    result = {"views": [], "labels": [], "counts": {}, "shortfalls": [], "protocol": REGIONAL_PROTOCOL}
    difficulties = list(fractions)
    for index in indices:
        result["views"].append(copy.deepcopy(views[index]))
        result["labels"].append({d: dict(frac=float(fractions[d][index]),
            frac_persistent=float(persistent[d][index]),
            certified_clean=bool(certified[d][index]), **{"class": labels[index][d]}) for d in difficulties})
    for difficulty in difficulties:
        classes = {label: sum(labels[i][difficulty] == label for i in indices)
                   for label in ("severe", "clean", "mixed")}
        result["counts"][difficulty] = classes
        for label, field in (("severe", "severe_count"), ("clean", "clean_count")):
            quota = _positive(options.get(field, 20), field, integer=True)
            if classes[label] < quota:
                result["shortfalls"].append("%s/%s: %d/%d views" % (difficulty, label, classes[label], quota))
    return result


# Rule regional_quota_topup_v1: every quota class (severe and clean, per dynamic condition) gets
# its quota of views (severe_count / clean_count, default 20) when the scene allows it. Saved views are measured
# again and kept where they still belong to a quota pool (severe in some condition, or clean in every condition).
# Round 0 draws candidate_count candidates with the document's seed scheme (the historical sampler); while a quota
# class is short, round k >= 1 draws another candidate_count candidates with a seed derived deterministically from
# the base seed (topup_seed), inside the declared workspace box / walkable space, and the selection of the earlier
# rounds is kept while the short pools are filled. Drawing stops when no class is short or REGIONAL_TOPUP_CAP
# candidates have been drawn; a class still short at the cap stays a reported shortfall. The class definitions
# (severe threshold, clean certification with zero exposure, mixed otherwise) are never relaxed.
REGIONAL_TOPUP_RULE = "regional_quota_topup_v1"
REGIONAL_TOPUP_CAP = 2000          # candidates drawn per scene, over all rounds


def topup_seed(base_seed, group, round_index):
    """Round 0: the document's seed scheme; round k >= 1: a seed derived from it (rule regional_quota_topup_v1)."""
    if round_index == 0:
        return int(base_seed)
    tag = ("%s|%s|%d" % (REGIONAL_TOPUP_RULE, group, int(round_index))).encode()
    return (int(base_seed) + zlib.crc32(tag)) % 2**32


def _label(fraction, certified, threshold):
    return "severe" if fraction >= threshold else "clean" if certified and fraction == 0 else "mixed"


def _qualifies(index, fractions, certified, threshold):
    """Whether a candidate belongs to a quota pool: severe in some condition or clean in every condition."""
    severe = any(fractions[d][index] >= threshold for d in fractions)
    clean = all(certified[d][index] and fractions[d][index] <= 0.0 for d in fractions)
    return severe or clean


def sample_regional(sim_factory, compiled_configs, scene_draft, project=None):
    """Sample paired poses and measured exposure; no classes are user-authored (rule regional_quota_topup_v1).

    Saved views of the scene are measured again and kept where they still qualify; candidate rounds are then drawn
    and measured until every severe / clean class of every dynamic condition holds its quota or REGIONAL_TOPUP_CAP
    candidates have been drawn. Without saved views and with no class short after round 0, the result is the
    historical single-round selection."""
    group = _config_contract(compiled_configs)
    options, _, _, threshold, _ = _regional_options(scene_draft)
    seed = (zlib.crc32(group.encode()) + int(options.get("seed", 20260715))) % 2**32
    batch = _positive(options.get("candidate_count", 160), "candidate count", integer=True)
    nav_samples = _positive(options.get("nav_samples", 2000), "nav samples", integer=True)
    severe_quota, clean_quota = int(options.get("severe_count", 20)), int(options.get("clean_count", 20))
    box = _workspace_box(scene_draft)
    routes = _route_points(compiled_configs)
    views, origins, keys = [], [], set()
    fractions, persistent, certified = {}, {}, {}
    state = dict(times=None)

    def key(view):
        return tuple(np.round(np.asarray(list(view["position"]) + [view["yaw"], view["pitch"]], dtype=float), 9))

    def measure(candidates, origin, exact_views=None):
        counts, cert, fracs, _, state["times"] = _measure(sim_factory, compiled_configs, scene_draft, candidates)
        for d in counts:
            fractions.setdefault(d, []).extend(float(v) for v in fracs[d])
            persistent.setdefault(d, []).extend(float((count >= 2).mean()) for count in counts[d])
            certified.setdefault(d, []).extend(bool(v) for v in cert[d])
        for index, candidate in enumerate(candidates):
            view = copy.deepcopy(exact_views[index]) if exact_views is not None else _candidate_view(candidate)
            views.append(view)
            origins.append(origin)
            keys.add(key(view))
            candidate.rgb = candidate.depth = candidate.visible_points = None   # free the images once measured

    saved = list(options.get("views", []))
    dropped, kept_saved = [], []
    if saved:
        sim = sim_factory(compiled_configs["d0"])
        try:
            candidates, exact, positions = [], [], []
            for index, value in enumerate(saved):
                try:
                    candidate = _candidate(sim, value)
                except ValueError as exc:
                    dropped.append(dict(index=index, reason=str(exc)))
                    continue
                candidate._intrinsics = copy.deepcopy(sim.intrinsics)
                candidates.append(candidate)
                exact.append(value)
                positions.append(index)
        finally:
            sim.close()
        if candidates:
            measure(candidates, "saved", exact)
        for measured, index in enumerate(positions):
            if _qualifies(measured, fractions, certified, threshold):
                kept_saved.append(measured)
            else:
                dropped.append(dict(index=index, reason="no longer in a quota pool"))

    def select(keep):
        if not views:
            return [], {}
        labels = {i: {d: _label(fractions[d][i], certified[d][i], threshold) for d in fractions}
                  for i in range(len(views))}
        selection = select_two_pole(np.asarray([v["position"] for v in views], dtype=float),
            {d: np.asarray(v) for d, v in fractions.items()}, {d: np.asarray(v) for d, v in certified.items()},
            severe_quota=severe_quota, clean_quota=clean_quota, severe_threshold=threshold, keep=keep)
        return selection.indices, labels

    indices, labels = select(kept_saved)
    summary = (_summary_from_stats(views, persistent, certified, fractions, labels, indices, options)
               if indices else None)
    rounds, drawn, round_index = [], 0, 0
    while drawn < REGIONAL_TOPUP_CAP and (summary is None or (round_index == 0 and not saved)
                                          or summary["shortfalls"]):
        requested = min(batch, REGIONAL_TOPUP_CAP - drawn)
        round_seed = topup_seed(seed, group, round_index)
        sim = sim_factory(compiled_configs["d0"])
        try:
            args = SimpleNamespace(candidates=requested, nav_samples=nav_samples)
            # A declared workspace box restricts the navmesh candidates (the navmesh also covers reflection regions).
            built = sampling.build_candidates(sim, np.random.default_rng(round_seed), args, route_points=routes,
                                              workspace_box=box)
            for candidate in built:
                candidate._intrinsics = copy.deepcopy(sim.intrinsics)
        finally:
            sim.close()
        drawn += requested
        fresh, seen = [], set()
        for candidate in built:
            identity = key(_candidate_view(candidate))
            if identity not in keys and identity not in seen:
                fresh.append(candidate)
                seen.add(identity)
        if fresh:
            measure(fresh, round_index)
        indices, labels = select(indices)
        summary = (_summary_from_stats(views, persistent, certified, fractions, labels, indices, options)
                   if indices else None)
        rounds.append(dict(round=round_index, seed=round_seed, requested=requested, built=len(built),
                           duplicates=len(built) - len(fresh), measured=len(fresh), selected=len(indices),
                           shortfalls=list(summary["shortfalls"]) if summary else ["no valid regional candidates"]))
        round_index += 1
    if summary is None:
        result = dict(views=[], labels=[], counts={}, shortfalls=["no valid regional candidates"],
                      protocol=REGIONAL_PROTOCOL)
    else:
        result = summary
        result.update(reference_times=state["times"].tolist())
    result.update(candidate_seed=seed, candidates_total=len(views), topup=dict(
        rule=REGIONAL_TOPUP_RULE, cap=REGIONAL_TOPUP_CAP, batch=batch, drawn=drawn, rounds=rounds,
        saved_views=len(saved), kept_saved_views=len(kept_saved), dropped_saved_views=dropped,
        selected_origins=[origins[i] for i in indices],
        cap_reached_with_shortfalls=drawn >= REGIONAL_TOPUP_CAP and bool(result["shortfalls"])))
    return attach_measurement(result, project, scene_draft) if project is not None else result


def measure_current_regional(sim_factory, compiled_configs, scene_draft, project=None):
    """Remeasure edited camera poses without changing positions or resampling."""
    _config_contract(compiled_configs)
    options, _, _, _, _ = _regional_options(scene_draft)
    values = options.get('views', [])
    if not values:
        raise ValueError('save regional camera poses before measuring current views')
    sim = sim_factory(compiled_configs['d0'])
    try:
        candidates = [_candidate(sim, value) for value in values]
        for candidate in candidates:
            candidate._intrinsics = copy.deepcopy(sim.intrinsics)
    finally:
        sim.close()
    counts, certified, fractions, labels, times = _measure(
        sim_factory, compiled_configs, scene_draft, candidates)
    result = _regional_summary(candidates, counts, certified, fractions, labels,
        range(len(candidates)), options)
    # CameraPose normalizes orientation internally. Keep the exact authored
    # representation so currentness survives equivalent angles and Save As.
    result['views'] = copy.deepcopy(values)
    result['reference_times'] = times.tolist()
    return attach_measurement(result, project, scene_draft) if project is not None else result


def _fixed_cube(sim, scene, destination):
    _check_cube(sim)
    settings, count, _, minimum = _uniform(scene)
    centers = np.asarray(settings.get("points", []), dtype=float)
    if centers.shape != (count, 3) or not np.isfinite(centers).all():
        raise ValueError("save exactly the requested number of finite uniform camera centers before preparation")
    frames, fractions = [], []
    (destination / "gt").mkdir(parents=True)
    for center in centers:
        observed = [sim.render_clean(pose) for pose in sampling.cube_poses(np.asarray([center]), 0.0)]
        valid = [float((item["depth"] > 0).mean()) for item in observed]
        if any(value < minimum for value in valid):
            raise ValueError("edited cube center fails full six-face positive-depth validation: " + str(center.tolist()))
        fractions.append(valid)
        for (face, _, _), pose, item in zip(sampling.CUBE_DIRECTIONS,
                sampling.cube_poses(np.asarray([center]), 0.0), observed):
            index = len(frames)
            rgb, depth = "gt/eval_%04d.png" % index, "gt/eval_depth_%04d.npy" % index
            save_rgb_png(destination / rgb, item["rgb"])
            np.save(destination / depth, np.asarray(item["depth"], dtype=np.float32))
            frames.append(frame_from_pose(pose, rgb, depth, stratum=face))
    export_transforms_json(destination, sim.intrinsics, frames, filename="transforms_eval_shared.json")
    write_json(destination / "meta.json", dict(protocol="uniform-cube", points=count, views_per_point=6,
        views_total=len(frames), hfov_deg=90, point_centers=centers.tolist(), camera_centers=True,
        seed=int(settings.get("seed", 20260727)), edited_fixed_poses=True,
        min_valid_depth_frac=minimum, valid_depth_fraction_per_point=fractions))


def _fixed_regional(sim_factory, configs, scene, destination):
    options, interval, clearance_dt, threshold, margin = _regional_options(scene)
    values = options.get("views", [])
    if not values:
        raise ValueError("save regional camera poses before preparation")
    sim = sim_factory(configs["d0"])
    try:
        candidates = [_candidate(sim, value) for value in values]
        intrinsics = copy.deepcopy(sim.intrinsics)
        for candidate in candidates:
            candidate._intrinsics = intrinsics
    finally:
        sim.close()
    counts, certified, fractions, labels, times = _measure(sim_factory, configs, scene, candidates)
    summary = _regional_summary(candidates, counts, certified, fractions, labels, range(len(candidates)), options)
    if any(summary["counts"][d][label] == 0 for d in counts for label in ("severe", "clean")):
        raise ValueError("regional references need at least one severe and clean view for every dynamic profile; " + "; ".join(summary["shortfalls"]))
    (destination / "gt").mkdir(parents=True)
    frames = []
    for index, candidate in enumerate(candidates):
        rgb, depth = "gt/eval_%04d.png" % index, "gt/eval_depth_%04d.npy" % index
        save_rgb_png(destination / rgb, candidate.rgb)
        np.save(destination / depth, np.asarray(candidate.depth, dtype=np.float32))
        frame = frame_from_pose(candidate.pose, rgb, depth, stratum=candidate.stratum)
        frame["occlusion"] = summary["labels"][index]
        frames.append(frame)
    export_transforms_json(destination, intrinsics, frames, filename="transforms_eval_shared.json")
    for difficulty in counts:
        np.savez_compressed(destination / ("masks_%s.npz" % difficulty), occ_count=np.stack(counts[difficulty]))
    write_json(destination / "meta.json", dict(group=_group(configs["d0"]), protocol=REGIONAL_PROTOCOL,
        class_counts=summary["counts"], shortfalls=summary["shortfalls"], selected=len(candidates),
        train_times=times.tolist(), occlusion_interval_s=interval, clearance_dt_s=clearance_dt,
        severe_threshold=threshold, clean_margin_m=margin, clean_margin_applications=1,
        edited_fixed_poses=True, time_semantics="fixed exposure probes, independent of native method keyframes"))
    write_json(destination / "assets.json", dict(schema_version=1, protocol=REGIONAL_PROTOCOL,
        configs=configs, config_digests={d: digest(p) for d, p in configs.items()},
        input_files={d: input_file_hashes(p) for d, p in configs.items()},
        recipe=copy.deepcopy(options), files={str(p.relative_to(destination)): file_digest(p)
            for p in sorted(destination.rglob("*")) if p.is_file()}))
    return summary


def _coverage_shell(scene):
    """The declared coverage shell of the scene (evaluation.coverage_shell_aabb), validated; None when undeclared."""
    from activebench.eval.coverage_reference import declared_shell
    return declared_shell(scene.get("evaluation", {}).get("coverage_shell_aabb"),
                          scene.get("config", {}).get("habitat", {}).get("workspace_aabb"))


def _coverage_reference(clean, scene, recipe, path, builder, inputs=None):
    """Build the coverage reference of the scene at ``path`` under the coverage reference policy; returns its record.

    Policy (activebench.eval.coverage_reference, docs/BENCHMARK.md, "Coverage"): the flyable reference v2
    (``build_flyable_reference`` on the clean episode, whose collision_config holds the runtime proxy), clipped to the
    declared coverage shell of the scene (scene_shell_clip_v1, reference_version flyable_consistent_v2_shell) when it
    declares one. A scene of the declared default reference set must reproduce that default: its build inputs are
    checked before the build (``inputs``, from ``reference_inputs``) and its points and normals after it; a refused
    build stays at ``path`` for diagnosis. ``recipe`` names an explicit historical recipe instead: ``surface_grid_v1``
    (the grid sampler this preparation used before 2026-11-09) or ``flyable_consistent_v2`` (v2 without the clip). A
    reference whose version differs from the one the policy requires for the recipe is refused.
    """
    from activebench.eval import coverage_reference as policy
    shell = _coverage_shell(scene)
    expected = policy.expected_version(shell, recipe)
    name = clean["campaign"]["scene"]
    record = dict(policy=policy.POLICY, recipe=recipe, shell_aabb=None)
    if recipe == policy.SURFACE_GRID_V1:
        sim = builder["simulator"](cube_payload(clean, scene))
        try:
            samples = _surface(sim, scene)
        finally:
            sim.close()
        record["build"] = dict(builder="build_surface_samples", config=samples.config)
    else:
        record["inputs"] = inputs = policy.reference_inputs(clean) if inputs is None else inputs
        if recipe == policy.CURRENT:
            policy.check_default_inputs(name, inputs, shell)
        samples, receipt = builder["flyable"](clean)
        policy.require_version(samples.config, policy.FLYABLE_V2, "flyable reference build")
        record["build"] = dict(builder="build_flyable_reference", receipt=receipt)
        if recipe == policy.CURRENT and shell is not None:
            samples, clip = policy.clip_to_shell(samples, shell, source="in_memory:build_flyable_reference",
                                                 source_sha256=policy.content_digest(samples))
            record.update(shell_aabb=shell.tolist(), shell_rule=policy.SHELL_RULE, shell_margin_m=policy.SHELL_MARGIN_M,
                          shell_declaration=policy.SHELL_DECLARATION, clip=clip)
    if len(samples.points) == 0 or not np.isfinite(samples.points).all():
        raise ValueError("clean reference surface is empty or nonfinite")
    record["reference_version"] = policy.require_version(samples.config, expected)
    samples.save(path)
    record.update(points=int(len(samples.points)), content_sha256=policy.content_digest(samples),
                  arrays_sha256=policy.arrays_digest(samples), file_sha256=file_digest(path))
    if recipe == policy.CURRENT:
        record["declared_default"] = policy.check_default_arrays(name, samples)
    return record


def _flyable_from_runtime_proxy(clean):
    """build_flyable_reference on the clean episode; its viewpoints come from the runtime collision proxy."""
    from activebench.eval.surface_samples import build_flyable_reference
    episode = clean.get("episode") or {}
    if episode.get("collision") != "swept3d_v1" or not isinstance(episode.get("collision_config"), dict):
        raise ValueError("the flyable coverage reference needs the swept3d_v1 runtime collision proxy of the episode")
    return build_flyable_reference(clean)


def _default_builders(sim_factory):
    return dict(simulator=sim_factory, flyable=_flyable_from_runtime_proxy)


def _require_flyable_builder(builders, recipe):
    """Refuse before any work when this interpreter cannot run the real flyable builder (torch with CUDA).

    Returns the requirement probe, or None when the recipe or the injected builders need no torch."""
    from activebench.eval import coverage_reference as policy
    if recipe not in policy.FLYABLE_RECIPES or builders.get("flyable") is not _flyable_from_runtime_proxy:
        return None
    found = policy.flyable_builder_requirements()
    if not found["ok"]:
        raise ValueError("%s: %s (%s)" % (policy.INTERPRETER_REQUIREMENT, "; ".join(found["problems"]), found["python"]))
    return found


def expanded_configs(compiled_configs_by_scene):
    """Expand ``${VAR}``/``~`` paths of compiled configs exactly as ``load_yaml`` does."""
    from activebench.configuration import expand_values
    return {sid: {difficulty: expand_values(payload) for difficulty, payload in configs.items()}
            for sid, configs in compiled_configs_by_scene.items()}


def _enabled_scenes(project, compiled_configs_by_scene):
    scenes = [scene for scene in project["scenes"] if scene.get("enabled", True)]
    if not scenes or {scene["id"] for scene in scenes} != set(compiled_configs_by_scene):
        raise ValueError("compiled configs must exactly match enabled project scenes")
    for scene in scenes:
        _config_contract(compiled_configs_by_scene[scene["id"]])
        _coverage_shell(scene)
    return scenes


def _default_inputs(scenes, compiled_configs_by_scene, recipe):
    """Reference inputs per scene id, checked against the declared default set before any rendering (current)."""
    from activebench.eval import coverage_reference as policy
    if recipe not in policy.FLYABLE_RECIPES:
        return {}
    inputs = {}
    for scene in scenes:
        clean = compiled_configs_by_scene[scene["id"]]["d0"]
        sid = scene["id"]
        inputs[sid] = policy.reference_inputs(clean)
        if recipe == policy.CURRENT:
            policy.check_default_inputs(clean["campaign"]["scene"], inputs[sid], _coverage_shell(scene))
    return inputs


COVERAGE_REFERENCES_SCHEMA = "activebench_editor_coverage_references_v1"


def prepare_coverage_reference(project, compiled_configs_by_scene, destination, *,
                               coverage_reference_recipe="current", reference_builders=None):
    """Build only the coverage references ``surface/<scene>.npz`` of the enabled scenes, in this interpreter.

    The flyable reference v2 needs torch with CUDA (``build_flyable_reference``), which the acquisition simulator
    interpreter may lack (the mesh Habitat venv has no torch). The campaign editor therefore runs this step under its
    declared reference interpreter and passes the result to ``prepare_fixed_references(coverage_references=...)``,
    which renders the evaluation cameras with the acquisition simulator. The record of each scene is the one
    ``prepare_fixed_references`` would write itself; ``coverage_references.json`` holds them. ``surface_grid_v1`` is
    rendered by the acquisition simulator and is refused here. The destination is immutable; a failure keeps its
    receipt and any refused build for diagnosis.
    """
    from activebench.eval import coverage_reference as policy
    policy.expected_version(None, coverage_reference_recipe)
    if coverage_reference_recipe not in policy.FLYABLE_RECIPES:
        raise ValueError("surface_grid_v1 is rendered by the acquisition simulator in prepare_fixed_references")
    builders = reference_builders or _default_builders(None)
    compiled_configs_by_scene = expanded_configs(compiled_configs_by_scene)
    destination = Path(destination)
    if destination.exists():
        raise ValueError("coverage references are immutable; choose a new destination")
    scenes = _enabled_scenes(project, compiled_configs_by_scene)
    requirements = _require_flyable_builder(builders, coverage_reference_recipe)
    inputs = _default_inputs(scenes, compiled_configs_by_scene, coverage_reference_recipe)
    (destination / "surface").mkdir(parents=True)
    record = dict(schema=COVERAGE_REFERENCES_SCHEMA, complete=False, coverage_reference_policy=policy.POLICY,
                  recipe=coverage_reference_recipe, coverage_references={}, requirements=requirements,
                  python=sys.executable, project_sha256=digest(project))
    try:
        for scene in scenes:
            clean = compiled_configs_by_scene[scene["id"]]["d0"]
            name = clean["campaign"]["scene"]
            record["coverage_references"][name] = _coverage_reference(
                clean, scene, coverage_reference_recipe, destination / "surface" / (name + ".npz"), builders,
                inputs=inputs.get(scene["id"]))
        record["complete"] = True
        return record
    except Exception as exc:
        record["failure"] = type(exc).__name__ + ": " + str(exc)
        raise
    finally:
        write_json(destination / "coverage_references.json", record)


def _prebuilt_coverage_references(directory, recipe, names):
    """The record of a completed ``prepare_coverage_reference`` destination for exactly ``names``."""
    from activebench.eval import coverage_reference as policy
    directory = Path(directory)
    built = json.loads((directory / "coverage_references.json").read_text())
    if built.get("schema") != COVERAGE_REFERENCES_SCHEMA or built.get("complete") is not True:
        raise ValueError("prebuilt coverage references are incomplete or of another schema: " + str(directory))
    if built.get("coverage_reference_policy") != policy.POLICY or built.get("recipe") != recipe:
        raise ValueError("prebuilt coverage references follow another policy or recipe than requested: %s, %s"
                         % (built.get("coverage_reference_policy"), built.get("recipe")))
    if set(built["coverage_references"]) != set(names):
        raise ValueError("prebuilt coverage references hold other scenes: " + ", ".join(sorted(built["coverage_references"])))
    return directory, built


def _install_coverage_reference(prebuilt, clean, scene, recipe, target):
    """Move one prebuilt coverage reference into the assets; returns its unchanged record."""
    from activebench.eval import coverage_reference as policy
    directory, built = prebuilt
    name = clean["campaign"]["scene"]
    entry = built["coverage_references"][name]
    source = directory / "surface" / (name + ".npz")
    if not source.is_file() or file_digest(source) != entry.get("file_sha256"):
        raise ValueError("prebuilt coverage reference of %s is missing or changed: %s" % (name, source))
    shell = _coverage_shell(scene)
    expected = policy.expected_version(shell, recipe)
    if entry.get("recipe") != recipe or entry.get("reference_version") != expected:
        raise ValueError("prebuilt coverage reference of %s is %s (%s); the policy requires %s"
                         % (name, entry.get("reference_version"), entry.get("recipe"), expected))
    if recipe == policy.CURRENT:
        recorded = entry.get("shell_aabb")
        same = (recorded is None and shell is None) or (
            recorded is not None and shell is not None and np.array_equal(np.asarray(recorded, float), shell))
        if not same:
            raise ValueError("prebuilt coverage reference of %s used a different shell than the scene declares" % name)
    shutil.move(str(source), str(target))
    return copy.deepcopy(entry)


def prepare_fixed_references(project, compiled_configs_by_scene, destination, sim_factory, *,
                             coverage_reference_recipe="current", reference_builders=None, coverage_references=None):
    """Freeze standard reference packages from the exact edited camera poses.

    ``sim_factory(payload)`` owns an isolated Habitat simulator. Every returned
    simulator is closed here. Existing destinations are never overwritten;
    partial failures retain a failure receipt and require a fresh destination.
    Scene identities and file hashes use the expanded configs (environment
    variables and ~ resolved), the form campaign-ros loads (``load_yaml``) and
    validates the references against.

    The coverage reference ``surface/<scene>.npz`` follows the coverage reference
    policy (``_coverage_reference``); ``assets.json`` records its reference_version,
    shell, build inputs, digests and build receipt under ``coverage_references``.
    ``coverage_reference_recipe`` selects an explicit historical recipe instead
    (``surface_grid_v1``, ``flyable_consistent_v2``). ``coverage_references`` names a
    completed ``prepare_coverage_reference`` destination whose references are moved
    in instead of built here (the flyable build needs torch with CUDA, which the
    acquisition simulator interpreter may lack); without it a flyable build runs in
    this interpreter and is refused up front when torch with CUDA is missing.
    ``reference_builders`` replaces the simulator-backed builders (tests).
    """
    from activebench.eval import coverage_reference as policy
    policy.expected_version(None, coverage_reference_recipe)  # refuses an unknown recipe before any work
    builders = reference_builders or _default_builders(sim_factory)
    compiled_configs_by_scene = expanded_configs(compiled_configs_by_scene)
    destination = Path(destination)
    if destination.exists():
        raise ValueError("reference assets are immutable; choose a new destination")
    scenes = _enabled_scenes(project, compiled_configs_by_scene)
    prebuilt, inputs = None, {}
    if coverage_references is not None:
        if coverage_reference_recipe not in policy.FLYABLE_RECIPES:
            raise ValueError("surface_grid_v1 is built here by the acquisition simulator, never prebuilt")
        names = []
        for scene in scenes:
            names.append(compiled_configs_by_scene[scene["id"]]["d0"]["campaign"]["scene"])
        prebuilt = _prebuilt_coverage_references(coverage_references, coverage_reference_recipe, names)
    else:
        _require_flyable_builder(builders, coverage_reference_recipe)
        inputs = _default_inputs(scenes, compiled_configs_by_scene, coverage_reference_recipe)
    destination.mkdir(parents=True)
    assets, regional = destination / "assets", destination / "regional"
    (assets / "surface").mkdir(parents=True)
    record = dict(schema_version=1, protocol="editor-fixed-evaluation-v1", groups={}, files={},
        recipe={"edited_project_sha256": digest(project), "scenes": {s["id"]: s["evaluation"] for s in scenes}},
        coverage_reference_policy=policy.POLICY, coverage_references={})
    summaries = {}
    try:
        for scene in scenes:
            configs = compiled_configs_by_scene[scene["id"]]
            clean, group = configs["d0"], _group(configs["d0"])
            target = assets / "surface" / (clean["campaign"]["scene"] + ".npz")
            if prebuilt is None:
                # The reference builder owns its own clean simulator; it is closed before the cube simulator opens.
                entry = _coverage_reference(clean, scene, coverage_reference_recipe, target, builders,
                                            inputs=inputs.get(scene["id"]))
            else:
                entry = _install_coverage_reference(prebuilt, clean, scene, coverage_reference_recipe, target)
            record["coverage_references"][clean["campaign"]["scene"]] = entry
            sim = sim_factory(cube_payload(clean, scene))
            try:
                _fixed_cube(sim, scene, assets / "eval" / group)
            finally:
                sim.close()
            record["groups"][group] = dict(scene_identity=digest(reference_scene(clean)),
                scene_files=input_file_hashes(dict(clean, distractors=[], humans=[])))
            summaries[group] = _fixed_regional(sim_factory, configs, scene, regional / group)
        record["files"] = {str(p.relative_to(assets)): file_digest(p) for p in sorted(assets.rglob("*")) if p.is_file()}
        write_json(assets / "assets.json", record)
        result = dict(complete=True, assets_dir=str(assets.absolute()), regional_dir=str(regional.absolute()),
            groups=summaries, project_sha256=digest(project))
        write_json(destination / "preparation.json", result)
        return result
    except Exception as exc:
        write_json(destination / "preparation.json", dict(complete=False, project_sha256=digest(project),
            failure=type(exc).__name__ + ": " + str(exc)))
        raise
