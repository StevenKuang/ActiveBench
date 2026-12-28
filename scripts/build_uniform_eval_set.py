"""Build a clean cube catalog: spatially spread points x six square 90° views.

The separate severe/clean catalog targets distractor-exposed regions. This cube
catalog instead samples navigable space independently of acquisition routes and
distractor masks. Farthest-point spreading follows estimated surface clearance;
each retained point contributes front/right/back/left/up/down views. Their frusta
cover all directions, while per-image PSNR is not solid-angle-weighted and a
finite set of positions cannot cover every scene surface.

All six faces must pass the configured positive-depth fraction. This rejects
mostly escaping views without dropping individual faces and changing point
weights. Clearance and depth checks depend on the renderer and sampled geometry;
they do not certify collision-free cameras or physically correct floor depths.
The depth-based height adjustment needs separate validation on GS assets.

Output: transforms_eval_shared.json plus clean gt/ RGB-D, compatible with
retrain_eval.py --shared-dir. For new campaigns, use prepare_evaluation.py to
prepare this catalog and the reference surface together. The Phase 1 report
uses its archived catalogs for report reproduction.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from activebench.episode import EpisodeSpec  # noqa: E402
from activebench.sim import DynamicSceneSim  # noqa: E402
from activebench.common.transforms_export import (  # noqa: E402
    export_transforms_json,
    frame_from_pose,
)
from activebench.common.camera import CameraIntrinsics, CameraPose  # noqa: E402
from activebench.common.image import save_rgb_png  # noqa: E402
from activebench.common.io import ensure_dir, save_json  # noqa: E402

from activebench.eval.catalog_sampling import (
    NAV_SAMPLES,
    farthest_points,
    view_is_valid,
    standing_points,
    CUBE_DIRECTIONS,
    cube_poses,
    _central_depth,
    mid_height_correction,
)


def _repo_relative(path: Path) -> str:
    """Repo-relative path for provenance, tolerating a cwd-relative argument."""

    try:
        return str(path.resolve().relative_to(_REPO_ROOT))
    except ValueError:
        return str(path)


def discover_groups(configs_dir: Path) -> Dict[str, Path]:
    """(scene__seed) -> the d0 config, which defines the distractor-free scene."""

    groups: Dict[str, Path] = {}
    for path in sorted(configs_dir.glob("*.yaml")):
        parts = path.stem.split("__")
        if len(parts) != 3:
            continue
        scene, difficulty, seed = parts
        if difficulty == "d0":
            groups["%s__%s" % (scene, seed)] = path
    return groups


def process_group(group: str, config_path: Path, args) -> None:
    out_dir = Path(args.out_dir) / group
    if (out_dir / "transforms_eval_shared.json").exists() and not args.overwrite:
        print("[uniform-eval] %s exists, skipping" % group, flush=True)
        return

    payload = yaml.safe_load(config_path.read_text())
    payload["distractors"] = []  # the map metric is measured on the clean scene
    payload["humans"] = []
    if args.width and args.height:
        # Render at the canonical reconstruction resolution rather than the
        # planner's, matching what the shared-eval catalog is re-rendered to.
        payload.setdefault("habitat", {})["width"] = int(args.width)
        payload["habitat"]["height"] = int(args.height)
    # The eval camera is independent of the planner camera: retrain_eval reads
    # fl_x from this set's own transforms, so the FOV here does not have to be
    # the episode's. A cube needs a square 90 deg frustum to tile the sphere.
    payload.setdefault("habitat", {})["hfov"] = float(args.hfov)
    if payload["habitat"]["width"] != payload["habitat"]["height"]:
        raise ValueError(
            "cube views need a square frustum: got %dx%d. Pass --width/--height "
            "equal (e.g. 1200x1200)."
            % (payload["habitat"]["width"], payload["habitat"]["height"])
        )
    spec = EpisodeSpec.from_dict(payload)
    sim = DynamicSceneSim(spec.scene)
    try:
        surface_path = Path(getattr(args, "surface_dir", None) or _REPO_ROOT / "eval_assets/surface") / ("%s.npz" % group.split("__")[0])
        surface = (
            np.load(surface_path)["points"] if surface_path.exists() else np.zeros((0, 3))
        )
        if not len(surface):
            print(
                "[uniform-eval] WARN no surface samples at %s; clearance unchecked"
                % surface_path,
                flush=True,
            )

        pool = max(args.points * max(1, args.candidate_factor), args.points)
        candidates = standing_points(
            sim, surface, args.points, args.min_clearance, args.seed,
            args.eye_height, args.clearance_band, pool=pool,
            clearance_floor=args.clearance_floor,
        )

        # Walk the farthest-point ranking and keep a point only if its whole
        # panorama sees geometry. Renders of accepted points are reused, so a
        # scene with no escaping views costs exactly what it did before.
        gt_dir = ensure_dir(out_dir / "gt")
        eye_heights: List[float] = []
        centers: List[np.ndarray] = []
        frames = []
        valid_fractions: List[List[float]] = []
        rejected: List[Dict] = []
        for center in candidates:
            if len(centers) >= args.points:
                break
            height = args.eye_height
            if args.eye_placement == "mid-height":
                height = mid_height_correction(sim, center, height)
            panorama = cube_poses(np.asarray([center]), height)
            # The scene carries no distractors here, so the plain render at any
            # time is already the clean GT.
            observations = [sim.observe(pose, 0.0) for pose in panorama]
            fractions = [
                float((obs["depth"] > 0.0).mean()) for obs in observations
            ]
            bad = [
                i for i, obs in enumerate(observations)
                if not view_is_valid(obs["depth"], args.min_valid_depth_frac)
            ]
            if bad:
                rejected.append({
                    "center": np.asarray(center).tolist(),
                    "failing_faces": [CUBE_DIRECTIONS[i][0] for i in bad],
                    "valid_depth_fraction": [round(v, 4) for v in fractions],
                })
                print(
                    "[uniform-eval] %s: rejected standing point %s -- faces %s "
                    "escape the scene (valid-depth fraction %s < %.2f)"
                    % (group, np.round(center, 2).tolist(), bad,
                       [round(fractions[i], 3) for i in bad],
                       args.min_valid_depth_frac),
                    flush=True,
                )
                continue
            for (face, _, _), pose, obs in zip(CUBE_DIRECTIONS, panorama, observations):
                index = len(frames)
                rgb_rel = "gt/eval_%04d.png" % index
                depth_rel = "gt/eval_depth_%04d.npy" % index
                save_rgb_png(out_dir / rgb_rel, obs["rgb"])
                np.save(out_dir / depth_rel, obs["depth"].astype(np.float32))
                frames.append(frame_from_pose(pose, rgb_rel, depth_rel, stratum=face))
            centers.append(np.asarray(center))
            eye_heights.append(round(float(height), 4))
            valid_fractions.append([round(v, 4) for v in fractions])

        if len(centers) < args.points:
            raise RuntimeError(
                "%s: only %d/%d standing points have a fully valid panorama out of "
                "%d ranked candidates. Raise --candidate-factor, lower "
                "--min-valid-depth-frac, or accept a smaller --points; do not ship "
                "a set with escaping views, they add a psnr() sentinel constant to "
                "every score." % (group, len(centers), args.points, len(candidates))
            )
        centers = np.asarray(centers)

        intrinsics = CameraIntrinsics.from_hfov(
            spec.scene.habitat.width, spec.scene.habitat.height, spec.scene.habitat.hfov
        )
        export_transforms_json(
            out_dir, intrinsics, frames, filename="transforms_eval_shared.json"
        )
        save_json(
            out_dir / "meta.json",
            {
                "group": group,
                "config": _repo_relative(config_path),
                "protocol": "uniform-cube",
                "points": int(len(centers)),
                "views_per_point": len(CUBE_DIRECTIONS),
                "views_total": int(len(frames)),
                "cube_directions": [d[0] for d in CUBE_DIRECTIONS],
                "hfov_deg": float(args.hfov),
                "eye_placement": args.eye_placement,
                "eye_height_m": float(args.eye_height),
                "eye_heights_m": eye_heights,
                "min_clearance_m": float(args.min_clearance),
                "clearance_band_m": float(args.clearance_band),
                "min_valid_depth_frac": float(args.min_valid_depth_frac),
                "candidate_factor": int(args.candidate_factor),
                "candidates_ranked": int(len(candidates)),
                "points_rejected": len(rejected),
                "rejected_points": rejected,
                "valid_depth_fraction_per_point": valid_fractions,
                "nav_samples": NAV_SAMPLES,
                "seed": int(args.seed),
                "point_centers": centers.tolist(),
                "note": (
                    "Map-quality metric on the distractor-free scene; the "
                    "severe/clean damage probe lives in the shared-eval "
                    "catalog and is unaffected by this set. Every view is "
                    "render-verified to see geometry, so no view can contribute "
                    "the psnr() identical-images sentinel."
                ),
            },
        )
        print(
            "[uniform-eval] %s: %d points x %d views = %d frames at %dx%d "
            "(%d candidate points rejected for escaping views)"
            % (group, len(centers), len(CUBE_DIRECTIONS), len(frames),
               spec.scene.habitat.width, spec.scene.habitat.height, len(rejected)),
            flush=True,
        )
    finally:
        sim.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--surface-dir", type=Path, help="prepared clean reference surfaces")
    parser.add_argument("--group", default=None, help="process one <scene>__s<seed>")
    parser.add_argument(
        "--points", type=int, default=24,
        help="standing points per scene (drives the effective sample size: the "
             "views at one point are spatially correlated)",
    )
    parser.add_argument(
        "--hfov", type=float, default=90.0,
        help="eval camera horizontal FOV, degrees. With a square frame, 90 is "
             "the only value at which the six cube faces tile the sphere "
             "exactly; anything smaller leaves blind wedges between faces and "
             "anything larger double-counts their borders",
    )
    parser.add_argument("--width", type=int, default=None,
                        help="render width override (default: the config's)")
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--eye-height", type=float, default=1.0,
                        help="metres above the floor; with --eye-placement "
                             "mid-height this is only the fallback")
    parser.add_argument(
        "--eye-placement", choices=("mid-height", "fixed"), default="mid-height",
        help="mid-height puts the camera halfway between floor and ceiling so "
             "the up and down cube faces sample symmetrically; fixed keeps the "
             "camera at --eye-height above the floor",
    )
    parser.add_argument(
        "--min-clearance", type=float, default=0.75,
        help="minimum horizontal distance from GT surface samples, metres",
    )
    parser.add_argument(
        "--clearance-floor", type=float, default=0.4,
        help="clearance is relaxed no further than this when a scene cannot "
             "supply a full candidate pool at --min-clearance; 0.4 m matches "
             "the route audit's obstacle-clearance rule",
    )
    parser.add_argument(
        "--clearance-band", type=float, default=0.5,
        help="half-thickness of the eye-height slab the clearance is measured "
             "against, metres; excludes floor and ceiling",
    )
    parser.add_argument(
        "--min-valid-depth-frac", type=float, default=0.5,
        help="a view must have at least this fraction of pixels with valid "
             "depth, indicating visible geometry. All faces at a point must "
             "pass this check. Measured "
             "separation on the existing sets is wide: legitimate views sit at "
             "0.57-1.00 while escaping ones sit at 0.00-0.20",
    )
    parser.add_argument(
        "--candidate-factor", type=int, default=8,
        help="rank this many times --points candidates so rejected points can "
             "be replaced; the farthest-point order is prefix-stable, so this "
             "does not change the selection when nothing is rejected",
    )
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    groups = discover_groups(args.configs_dir)
    if args.group:
        groups = {k: v for k, v in groups.items() if k == args.group}
        if not groups:
            parser.error("group %s not found in %s" % (args.group, args.configs_dir))
    for group, config_path in groups.items():
        process_group(group, config_path, args)


if __name__ == "__main__":
    main()
