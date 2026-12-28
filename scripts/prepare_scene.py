"""Prepare static/dynamic episode YAMLs for an installed Habitat mesh or GS scene.

Run in habitat for mesh scenes and habitat-gs for Gaussian-splat stages.
The generated configuration records the actual start, camera and route geometry.
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from activebench.common.habitat_env import HabitatEnvConfig
from activebench.common.camera import CameraPose
from activebench.configuration import safe_name, write_json
from activebench.sim import DynamicSceneConfig, DynamicSceneSim


def patrol_routes(sim, points, count, seed, clearance):
    """Use navmesh polylines; reject insufficient clearance and short routes."""
    if count == 0:
        return []
    rng = np.random.default_rng(seed)
    routes = []
    for _ in range(2000):
        a, b = points[rng.integers(len(points), size=2)]
        route = sim.navmesh_route(a, b)
        if route is None or not 1.0 <= route[1] <= 10.0:
            continue
        waypoints = route[0]
        dense = []
        for start, end in zip(waypoints[:-1], waypoints[1:]):
            steps = max(1, int(np.ceil(np.linalg.norm(end - start) / 0.2)))
            dense.extend(start + (end - start) * t for t in np.linspace(0, 1, steps + 1))
        pf = sim.env.sim.pathfinder
        if not dense or min(float(pf.distance_to_closest_obstacle(p.astype(np.float32), 3.0))
                            for p in dense) < clearance:
            continue
        routes.append(waypoints)
        if len(routes) == count:
            return routes
    raise RuntimeError("only %d/%d routes satisfy clearance; use fewer/smaller distractors or another scene"
                       % (len(routes), count))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene-path", required=True, help="installed stage file or scene-dataset handle")
    ap.add_argument("--dataset-config", default="default")
    ap.add_argument("--name", required=True, help="unique output scene name")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--conditions", nargs="+", choices=["d0", "dyn"], default=["d0"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--protocol", default="native-first-syncwall-v2")
    ap.add_argument("--seconds", type=float, default=300)
    ap.add_argument("--max-captures", type=int, default=100000)
    ap.add_argument("--rgb-rate", type=float, default=10.0, help="recorded RGB cadence; use 1 for explicit legacy gsplat runs")
    ap.add_argument("--imu-rate", type=float, default=100.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--hfov", type=float, default=75.1781789379499)
    ap.add_argument("--eye-height", type=float, default=1.4)
    ap.add_argument("--start-pose", type=float, nargs=5, metavar=("X", "Y", "Z", "YAW_RAD", "PITCH_RAD"))
    ap.add_argument("--collision", choices=["navmesh", "none"], default="navmesh")
    ap.add_argument("--object-template", type=Path, action="append", help="repeat for multiple object types; assigned round-robin")
    ap.add_argument("--object-diag-m", type=float, default=0.5, help="conservative scaled object diagonal")
    ap.add_argument("--object-center-height", type=float, default=0.5, help="template origin above floor (m)")
    ap.add_argument("--object-scale", type=float, default=1.0)
    ap.add_argument("--distractors", type=int, default=3)
    ap.add_argument("--humans", type=int, default=0, help="independent pedestrian count; --distractors 0 for humans only")
    ap.add_argument("--human-assets", type=Path, help="installed Habitat humanoids root")
    ap.add_argument("--human-types", nargs="+", default=["female_0", "male_0", "neutral_0"],
                    help="avatar directory names, assigned round-robin")
    ap.add_argument("--human-speed", nargs=2, type=float, default=[0.8, 1.2], metavar=("MIN", "MAX"))
    ap.add_argument("--human-radius", type=float, default=0.3,
                    help="minimum body radius; automatically enlarged to cover the measured gait")
    ap.add_argument("--human-clearance-margin", type=float, default=0.05)
    ap.add_argument("--human-grid-cell", type=float, default=0.1)
    ap.add_argument("--human-rate", type=float, default=30., help="ORCA integration Hz (independent of RGB/IMU)")
    ap.add_argument("--human-area-per-person", type=float,
                    help="choose ceil(certified walking area / m2), capped by --humans")
    ap.add_argument("--human-goal-distance", type=float, default=1.,
                    help="minimum walking goal distance; shorter paths suit small rooms without reducing clearance")
    ap.add_argument("--start-ground-island", action="store_true",
                    help="choose an automatic start on the dominant floor whose camera snaps to that same navigation island")
    ap.add_argument("--human-seed", type=int, help="override crowd seed; otherwise use episode seed")
    args = ap.parse_args()
    safe_name(args.name)
    if min(args.seconds, args.max_captures, args.width, args.height, args.eye_height, args.rgb_rate, args.imu_rate) <= 0:
        ap.error("time, capture budget, image dimensions and eye height must be positive")
    if not 0 < args.hfov < 180 or any(s < 0 for s in args.seeds):
        ap.error("hfov must be in (0, 180); seeds must be nonnegative")
    if args.human_area_per_person is not None and (not np.isfinite(args.human_area_per_person) or args.human_area_per_person <= 0):
        ap.error("human area per person must be positive")
    if not np.isfinite(args.human_goal_distance) or args.human_goal_distance <= .2:
        ap.error("human goal distance must exceed the 0.2m arrival tolerance")
    if args.start_ground_island and args.start_pose:
        ap.error("--start-ground-island applies to automatic starts only")
    if "dyn" in args.conditions:
        if args.distractors < 0 or args.humans < 0 or args.distractors + args.humans == 0:
            ap.error("dyn requires nonnegative object/human counts and at least one dynamic entity")
        if args.distractors and (not args.object_template or not all(p.is_file() for p in args.object_template)):
            ap.error("nonzero --distractors requires installed --object-template files")
        if min(args.object_diag_m, args.object_scale) <= 0:
            ap.error("object diagonal and scale must be positive")
        if args.humans:
            from activebench.crowd import CrowdSettings
            from activebench.humans import HumanSpec
            if not args.human_assets:
                ap.error("--humans requires --human-assets")
            for name in args.human_types:
                safe_name(name)
                root = args.human_assets.expanduser().resolve() / name
                h = HumanSpec(name, str(root / (name + ".urdf")),
                              str(root / (name + "_motion_data_smplx.pkl")), {"type": "recorded_crowd"})
                for path in h.asset_files():
                    if not path.is_file():
                        ap.error("missing human asset: %s" % path)
    targets = [args.out_dir / ("%s__%s__s%d.yaml" % (args.name, d, s))
               for d in set(args.conditions) for s in set(args.seeds)]
    if any(p.exists() for p in targets):
        ap.error("a target config already exists; use a new name/output directory")
    stage = Path(args.scene_path).expanduser()
    scene_path = str(stage.resolve()) if stage.is_file() else args.scene_path
    dataset_config = (str(Path(args.dataset_config).expanduser().resolve())
                      if args.dataset_config != "default" else "default")
    if stage.suffix and not stage.is_file():
        ap.error("scene file does not exist: %s" % stage)
    if dataset_config != "default" and not Path(dataset_config).is_file():
        ap.error("dataset config does not exist")
    hab = HabitatEnvConfig(scene_path=scene_path, scene_dataset_config_file=dataset_config,
                           width=args.width, height=args.height, hfov=args.hfov, enable_physics=True)
    sim = DynamicSceneSim(DynamicSceneConfig(habitat=hab, distractors=[]))
    generated, diagnostics = [], []
    try:
        points = sim.sample_navigable_points(500, seed=0)
        if points is None or not len(points):
            raise RuntimeError("scene preparation needs a loadable navmesh; install/build it first")
        # Prefer a central point; then render all candidate starts to avoid an
        # eye placed inside geometry. The fixed start is shared across seeds.
        ranked = points[np.argsort(np.linalg.norm(points - np.median(points, axis=0), axis=1))]
        if args.start_ground_island:
            pf = sim.env.sim.pathfinder
            floor = float(np.median(points[:, 1]))
            valid = []
            for p in ranked:
                if abs(p[1] - floor) > .2:
                    continue
                camera = (p + [0, args.eye_height, 0]).astype(np.float32)
                snapped = np.asarray(pf.snap_point(camera))
                if (np.isfinite(snapped).all() and
                        pf.get_island(snapped.astype(np.float32)) == pf.get_island(p.astype(np.float32)) and
                        abs(snapped[1] - floor) <= .2):
                    valid.append(p)
            if not valid:
                raise RuntimeError("no ground-island start camera; provide a verified start pose")
            ranked = np.asarray(valid)
        if args.start_pose:
            candidates = [args.start_pose]
        else:
            candidates = [[*list(p + [0, args.eye_height, 0]), yaw, 0.0]
                          for p in ranked[:32] for yaw in (0.0, np.pi / 2, np.pi, -np.pi / 2)]
        best = None
        for values in candidates:
            pose = CameraPose.from_xyz_yaw_pitch(values[:3], yaw=values[3], pitch=values[4])
            depth = sim.render_clean(pose)["depth"]
            quality = float((depth > 0.2).mean())
            if best is None or quality > best[0]:
                best = quality, [float(v) for v in values]
            if quality >= 0.95:
                break
        if best[0] < 0.6:
            raise RuntimeError("no start view with sufficient valid depth; provide --start-pose")
        start = best[1]
        sim.set_navigation_anchor(start[:3])
        points = sim.sample_navigable_points(500, seed=1, anchor_xyz=start[:3])
        envelopes = []
        human_specs = []
        human_count = args.humans
        population = None
        if "dyn" in args.conditions and args.humans:
            from activebench.humans import measure_gait_envelope
            for index in range(args.humans):
                name = args.human_types[index % len(args.human_types)]
                root = args.human_assets.expanduser().resolve() / name
                human_specs.append(HumanSpec("human_%d" % index, str(root / (name + ".urdf")),
                                             str(root / (name + "_motion_data_smplx.pkl")),
                                             {"type": "recorded_crowd"}, appearance=name,
                                             body_radius=args.human_radius))
            envelopes = measure_gait_envelope(sim.env.sim, human_specs)
            print("Measured gait envelopes:", [(e["appearance"], round(e["radius"], 3)) for e in envelopes], flush=True)
            if args.human_area_per_person is not None:
                from activebench.human_navigation import HumanNavigation
                from activebench.crowd import population_from_area
                navigation = HumanNavigation(sim.env.sim.pathfinder, float(np.median(points[:, 1])),
                            max(e["radius"] for e in envelopes) + args.human_clearance_margin,
                            args.human_grid_cell)
                human_count, population = population_from_area(navigation, args.human_area_per_person, args.humans)
                human_specs = human_specs[:human_count]
                envelopes = envelopes[:human_count]
                print("Area-based human population:", population, flush=True)
        for seed in sorted(set(args.seeds)):
            moving = []
            humans = []
            if "dyn" in args.conditions:
                routes = patrol_routes(sim, points, args.distractors, seed, args.object_diag_m / 2 + 0.1)
                for index, route in enumerate(routes):
                    moving.append({"name": "distractor_%d" % index,
                                   "object_template": str(args.object_template[index % len(args.object_template)].resolve()),
                                   "object_diag_m": args.object_diag_m, "scale": args.object_scale,
                                   "trajectory": {"type": "waypoint_patrol", "speed": 0.35,
                                                  "mode": "pingpong", "waypoints":
                                                  (route + [0, args.object_center_height, 0]).tolist()}})
                if args.humans:
                    from activebench.crowd import CrowdSettings, generate_crowd
                    settings = CrowdSettings(seed=seed if args.human_seed is None else args.human_seed,
                                             duration=args.seconds, frequency=args.human_rate,
                                             speed_min=args.human_speed[0], speed_max=args.human_speed[1],
                                             radius=max(e["radius"] for e in envelopes),
                                             clearance_margin=args.human_clearance_margin,
                                             grid_cell=args.human_grid_cell,
                                             goal_distance=args.human_goal_distance)
                    recording = generate_crowd(sim, points, human_count, settings,
                                               args.out_dir / ("%s__humans__s%d.npz" % (args.name, seed)),
                                               gait_envelopes=envelopes)
                    for index, human in enumerate(human_specs):
                        humans.append(dict(human.to_dict(), trajectory=dict(recording, index=index),
                                           body_radius=settings.radius, gait_phase=(index * 0.381966) % 1.0))
            for condition in sorted(set(args.conditions)):
                payload = {"habitat": {"scene_path": scene_path, "scene_dataset_config_file": dataset_config,
                                      "width": args.width, "height": args.height, "hfov": args.hfov,
                                      "enable_physics": True},
                           "start_pose": start, "seed": seed, "trajectory_seed": seed,
                           "motion": {"speed": 0.5, "yaw_rate_deg": 60.0, "pitch_rate_deg": 60.0},
                           "episode": {"max_captures": args.max_captures, "max_sim_time": args.seconds,
                                       "capture_cost": 0.0, "reconstruction_interval": 1.0 / args.rgb_rate,
                                       "clock_mode": "sync_wall", "input_mode": "minimal",
                                       "stream_observations": True, "provide_depth": True,
                                       "collision": args.collision},
                           "imu": {"frequency": args.imu_rate},
                           "distractors": moving if condition == "dyn" else [],
                           "humans": humans if condition == "dyn" else [],
                           "campaign": {"protocol": args.protocol, "scene": args.name, "difficulty": condition}}
                if population is not None:
                    payload["campaign"]["human_population"] = population
                generated.append((args.out_dir / ("%s__%s__s%d.yaml" % (args.name, condition, seed)), payload))
        diagnostics.append({"start_pose": start, "start_valid_depth_fraction": best[0],
                            "navmesh_floor_samples": len(points), "collision": args.collision,
                            "human_population": population, "human_count": human_count,
                            "human_goal_distance_m": args.human_goal_distance})
    finally:
        sim.close()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for path, payload in generated:
        path.write_text(yaml.safe_dump(payload, sort_keys=False))
        print(path)
    write_json(args.out_dir / (args.name + ".preparation.json"), diagnostics)


if __name__ == "__main__":
    main()
