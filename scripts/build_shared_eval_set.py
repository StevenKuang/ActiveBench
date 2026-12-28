"""Build shared held-out eval sets for a campaign config directory.

One eval set per (scene, seed) group, reused by every method AND difficulty
(clean GT is difficulty-invariant, so d0 -> dyn deltas are paired on
pixel-identical ground truth). Per group, in the habitat env:

1. candidate poses spread over the navmesh (farthest-point, strata cycled),
   validity-checked against the clean render;
2. per dynamic difficulty: occlusion count maps over fixed reference times
   (human and object silhouettes in front of the clean surface) plus a
   geometric clean certification (bounding-sphere sweep at 10 Hz against the
   pose's visible 3D region);
3. two-pole selection (default 20 severe + 20 clean = 40 views, in line
   with or above per-scene NVS test-set sizes), written as clean GT
   renders, per-difficulty occlusion count maps, and
   transforms_eval_shared.json with per-frame class labels.

Run in the habitat env (one group per invocation isolates GL context reuse):
    for g in $(python scripts/build_shared_eval_set.py --configs-dir \
            configs/bench/campaign_v2 --list-groups); do
        python scripts/build_shared_eval_set.py --configs-dir \
            configs/bench/campaign_v2 --group "$g"
    done
"""

import argparse
import sys
import time
import zlib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from activebench.episode import EpisodeSpec
from activebench.configuration import digest, file_digest, input_file_hashes, load_yaml
from activebench.eval.geometry import unproject_depth_cv
from activebench.eval.shared_eval import (
    DEFAULT_CLEAN_MARGIN_M,
    DEFAULT_SEVERE_THRESHOLD,
    aim_at,
    candidate_orientations,
    certify_clean,
    farthest_point_indices,
    route_biased_positions,
    select_two_pole,
    sweep_centers,
)
from activebench.sim import MASK_DEPTH_EPS, DynamicSceneSim
from activebench.common.transforms_export import export_transforms_json, frame_from_pose
from activebench.common.camera import CameraPose
from activebench.common.image import save_rgb_png
from activebench.common.io import ensure_dir, save_json, save_npz_compressed
from activebench.eval.catalog_sampling import (
    _GL_CV_FLIP,
    MAX_REGION_DEPTH_M,
    VISIBLE_POINT_STRIDE,
    EYE_HEIGHT_RANGE_M,
    MIN_CLEAR_FRAC,
    Candidate,
    visible_region_points,
    build_candidates,
    occlusion_counts,
    clean_certifications,
)


def discover_groups(configs_dir: Path) -> Dict[str, Dict[str, Path]]:
    """(scene__seed) -> {difficulty: config path}, from <scene>__<diff>__<seed>.yaml."""

    groups: Dict[str, Dict[str, Path]] = {}
    for path in sorted(configs_dir.glob("*.yaml")):
        try:
            scene, difficulty, seed = path.stem.rsplit("__", 2)
        except ValueError:
            continue
        groups.setdefault("%s__%s" % (scene, seed), {})[difficulty] = path
    return groups


def process_group(group: str, config_paths: Dict[str, Path], args) -> None:
    payloads = {d: load_yaml(p) for d, p in sorted(config_paths.items())}
    dynamic = {d: p for d, p in payloads.items() if p.get("distractors") or p.get("humans")}
    if not dynamic:
        print("[%s] dynamic condition unavailable; skipped" % group)
        return
    out_dir = Path(args.out_dir) / group
    transforms_path = out_dir / "transforms_eval_shared.json"
    if transforms_path.exists() and not args.overwrite:
        print("[%s] exists; skipped (use --overwrite)" % group)
        return

    candidate_seed = (zlib.crc32(group.encode()) + args.eval_seed) % 2**32
    specs = {d: EpisodeSpec.from_yaml(config_paths[d]) for d in dynamic}
    first = specs[sorted(dynamic)[0]]
    intrinsics = first.scene.habitat.intrinsics
    interval = getattr(args, "occlusion_interval", None) or first.reconstruction_interval or 1.0
    t_end = first.max_sim_time
    train_times = np.arange(0.0, t_end + 1e-9, interval)
    if len(train_times) > np.iinfo(np.uint16).max:
        raise ValueError("too many reference times for uint16 occlusion counts")

    route_points: List[List[float]] = []
    for difficulty in sorted(dynamic):
        for human in specs[difficulty].scene.humans:
            trajectory = human.build_trajectory()
            route_points.extend(trajectory.data[1][::30, trajectory.index].tolist())
        for distractor in payloads[difficulty].get("distractors", []):
            trajectory = distractor.get("trajectory", {})
            if "waypoints" in trajectory:
                route_points.extend(trajectory["waypoints"])
            elif "center" in trajectory:
                route_points.append(trajectory["center"])

    budget = args.candidates
    maximum = getattr(args, "max_candidates", None) or budget
    attempts = []
    while True:
        rng = np.random.default_rng(candidate_seed)
        candidate_args = argparse.Namespace(**{**vars(args), "candidates": budget})
        candidates: List[Candidate] = []
        occ: Dict[str, List[np.ndarray]] = {}
        clean: Dict[str, np.ndarray] = {}
        for index, difficulty in enumerate(sorted(dynamic)):
            spec = specs[difficulty]
            sim = DynamicSceneSim(spec.scene)
            try:
                if index == 0:
                    candidates = build_candidates(sim, rng, candidate_args, route_points=route_points)
                    print("[%s] %d / %d valid candidates" % (group, len(candidates), budget), flush=True)
                occ[difficulty] = occlusion_counts(sim, candidates, train_times)
                clean[difficulty] = clean_certifications(
                    spec, payloads[difficulty], candidates, t_end, args.clean_margin
                )
            finally:
                sim.close()

        positions = np.asarray([c.pose.position for c in candidates]).reshape(-1, 3)
        fracs = {
            d: np.asarray([float((count > 0).mean()) for count in counts])
            for d, counts in occ.items()
        }
        selection = select_two_pole(
            positions, fracs, clean,
            severe_quota=args.severe, clean_quota=args.clean,
            severe_threshold=args.severe_threshold,
        )
        attempts.append({"requested": budget, "valid": len(candidates),
                         "shortfalls": selection.shortfalls,
                         "severe_pool": {d: int((f >= args.severe_threshold).sum()) for d, f in fracs.items()}})
        if not selection.shortfalls or budget >= maximum:
            break
        budget = min(2 * budget, maximum)
        print("[%s] expand candidate budget to %d; thresholds unchanged" % (group, budget), flush=True)
    for shortfall in selection.shortfalls:
        print("[%s] SHORTFALL %s" % (group, shortfall))
    if not selection.indices:
        raise RuntimeError("no severe or clean candidates selected for %s" % group)

    # Classify at the fixed probe resolution, then render just the selected
    # clean targets at the scoring resolution, preserving poses/FOV/labels.
    probe_resolution = [intrinsics.width, intrinsics.height]
    width = getattr(args, "render_width", None) or intrinsics.width
    height = getattr(args, "render_height", None) or intrinsics.height
    if abs(width / height - intrinsics.width / intrinsics.height) > 1e-9:
        raise ValueError("regional target resolution must preserve the probe aspect ratio")
    if [width, height] != probe_resolution:
        habitat = replace(first.scene.habitat, width=width, height=height)
        sim = DynamicSceneSim(replace(first.scene, habitat=habitat, distractors=[], humans=[]))
        try:
            intrinsics = sim.intrinsics
            for index in selection.indices:
                observed = sim.render_clean(candidates[index].pose)
                candidates[index].rgb = observed["rgb"][..., :3].copy()
                candidates[index].depth = observed["depth"].copy()
        finally:
            sim.close()

    ensure_dir(out_dir / "gt")
    frames = []
    for out_index, cand_index in enumerate(selection.indices):
        candidate = candidates[cand_index]
        rgb_rel = "gt/eval_%04d.png" % out_index
        depth_rel = "gt/eval_depth_%04d.npy" % out_index
        save_rgb_png(out_dir / rgb_rel, candidate.rgb)
        np.save(out_dir / depth_rel, candidate.depth)
        frame = frame_from_pose(candidate.pose, rgb_rel, depth_path=depth_rel)
        frame["stratum"] = candidate.stratum
        frame["occlusion"] = {
            d: {
                "frac": round(float(fracs[d][cand_index]), 5),
                # Brief close passes flash-cover whole frames once; persistent
                # occlusion (at least two reference times) separates them.
                "frac_persistent": round(
                    float((occ[d][cand_index] >= 2).mean()), 5
                ),
                "class": selection.labels[cand_index][d],
            }
            for d in sorted(dynamic)
        }
        frames.append(frame)
    for difficulty in sorted(dynamic):
        save_npz_compressed(
            out_dir / ("masks_%s.npz" % difficulty),
            occ_count=np.stack([occ[difficulty][i] for i in selection.indices]),
        )
    export_transforms_json(
        out_dir, intrinsics, frames, filename=transforms_path.name
    )
    save_json(out_dir / "meta.json", {
        "group": group,
        "configs": {d: str(p) for d, p in config_paths.items()},
        "train_times": [float(t) for t in train_times],
        "time_semantics": "fixed exposure probes, independent of native method keyframes",
        "occlusion_interval_s": interval,
        "probe_resolution": probe_resolution,
        "target_resolution": [width, height],
        "severe_threshold": args.severe_threshold,
        "clean_margin_m": args.clean_margin,
        "quotas": {"severe": args.severe, "clean": args.clean},
        "candidates_total": len(candidates),
        "candidate_attempts": attempts,
        "clean_margin_applications": 1,
        "selected": len(selection.indices),
        "shortfalls": selection.shortfalls,
        "class_counts": {
            d: {
                label: sum(
                    1 for i in selection.indices
                    if selection.labels[i][d] == label
                )
                for label in ("severe", "clean", "mixed")
            }
            for d in sorted(dynamic)
        },
    })
    # Freeze inputs, labels and clean targets together before any method runs.
    cache = {}
    save_json(out_dir / "assets.json", {
        "schema_version": 1,
        "protocol": "severe-clean-v3",
        "configs": payloads,
        "config_digests": {d: digest(p) for d, p in payloads.items()},
        "input_files": {d: input_file_hashes(p, cache) for d, p in payloads.items()},
        "recipe": {"eval_seed": args.eval_seed, "candidates": args.candidates,
                   "max_candidates": maximum, "candidate_expansion": "double_budget_same_seed",
                   "clean_margin_applications": 1,
                   "nav_samples": args.nav_samples, "severe": args.severe, "clean": args.clean,
                   "severe_threshold": args.severe_threshold, "clean_margin_m": args.clean_margin,
                   "occlusion_interval_s": interval, "probe_resolution": probe_resolution,
                   "target_resolution": [width, height]},
        "files": {str(p.relative_to(out_dir)): file_digest(p) for p in sorted(out_dir.rglob("*"))
                  if p.is_file() and p != out_dir / "assets.json"},
    })
    print("[%s] wrote %d shared eval views -> %s" % (group, len(frames), out_dir))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs-dir", default=str(_REPO_ROOT / "configs/bench/campaign_v2"))
    parser.add_argument("--out-dir", default=str(_REPO_ROOT / "eval_assets/shared_eval"))
    parser.add_argument("--group", default=None, help="process one <scene>__s<seed> group")
    parser.add_argument("--list-groups", action="store_true")
    parser.add_argument("--candidates", type=int, default=160)
    parser.add_argument("--max-candidates", type=int, default=None,
                        help="double candidate budget on quota shortage, up to this cap; thresholds stay fixed")
    parser.add_argument("--nav-samples", type=int, default=2000)
    parser.add_argument("--severe", type=int, default=20)
    parser.add_argument("--clean", type=int, default=20)
    parser.add_argument("--severe-threshold", type=float, default=DEFAULT_SEVERE_THRESHOLD)
    parser.add_argument("--clean-margin", type=float, default=DEFAULT_CLEAN_MARGIN_M)
    parser.add_argument("--eval-seed", type=int, default=20260715)
    parser.add_argument("--occlusion-interval", type=float, default=None,
                        help="fixed reference probe interval; default follows configured stream interval")
    parser.add_argument("--render-width", type=int, default=None)
    parser.add_argument("--render-height", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.candidates <= 0 or args.max_candidates is not None and args.max_candidates < args.candidates:
        parser.error("candidate budgets must be positive and max-candidates >= candidates")
    if args.occlusion_interval is not None and args.occlusion_interval <= 0:
        parser.error("occlusion interval must be positive")
    if bool(args.render_width) != bool(args.render_height) or any(
            value is not None and value <= 0 for value in (args.render_width, args.render_height)):
        parser.error("provide both positive render width and height")

    groups = discover_groups(Path(args.configs_dir))
    if args.list_groups:
        print("\n".join(sorted(groups)))
        return
    if args.group:
        if args.group not in groups:
            sys.exit("unknown group %r; --list-groups shows options" % args.group)
        groups = {args.group: groups[args.group]}
    for group, config_paths in sorted(groups.items()):
        process_group(group, config_paths, args)


if __name__ == "__main__":
    main()
