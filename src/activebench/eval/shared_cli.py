"""Two-class shared-eval PSNR (with SSIM and LPIPS) over saved Gaussian reconstructions.

Renders each episode's saved Gaussian splats (a named reconstruction run or
the legacy root artifact) at the shared eval poses built by
build_shared_eval_set.py and reports mean PSNR per occlusion class
(severe / clean / mixed) under every difficulty's labels; every view and class
also carries SSIM and LPIPS (the main scorer's definitions). Because the shared
poses and clean GT are identical across methods and difficulties, d0 -> dyn
class deltas are paired comparisons.

Rendering uses ``gsplat`` (the maintained standard 3DGS rasterizer), so the
benchmark evaluator has no dependency on any participant method's repository.
Run in the ``bencheval`` env:
    python scripts/eval_shared_psnr.py --runs-dir runs_campaign_v2 \
        --shared-dir eval_assets/shared_eval --reconstruction-run auto

NOTE: saved npz splats carry SH0 colors only, so renders approximate the full
view-dependent model, and gsplat differs slightly from the rasterizer a model
was trained with. Both offsets are shared across methods, so paired deltas
are unaffected; regenerate renders from a live retrain for headline absolute
numbers.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]

from activebench.eval.reconstruction import (
    reconstruction_artifacts,
    resolve_reconstruction_eval,
)
from activebench.eval.retrain import _LPIPS_MIN_SIDE, _load_lpips_model, _torch_ssim, psnr

_GL_CV_FLIP = np.diag([1.0, -1.0, -1.0, 1.0])


def resolve_gaussians(episode_dir: Path, run_name: str) -> Optional[Path]:
    """Locate the splat archive matching how eval results are resolved."""

    eval_path = resolve_reconstruction_eval(episode_dir, run_name)
    if eval_path is None:
        return None
    if eval_path.name == "retrain_eval.json":  # legacy root artifacts
        legacy = episode_dir / "retrain_gaussians.npz"
        return legacy if legacy.exists() else None
    gaussians = reconstruction_artifacts(episode_dir, eval_path.parent.name).gaussians_path
    return gaussians if gaussians.exists() else None


def render_views(
    gaussians_path: Path, shared_dir: Path, transforms: Dict[str, Any]
) -> Dict[int, Dict[str, Optional[float]]]:
    """Per-view PSNR, SSIM and LPIPS of the saved splats against the shared clean GT.

    The three metrics of the main scorer (retrain.run_retrain_eval), with its SSIM, its
    LPIPS model and its rule for views too small for LPIPS; LPIPS is None when the model
    cannot be loaded.
    """

    from activebench.eval.gsplat_backend import ensure_gsplat_build_env

    ensure_gsplat_build_env()   # as the main scorer: a launcher with a bare PATH cannot load gsplat otherwise
    import torch
    from PIL import Image
    from gsplat import rasterization

    payload = np.load(gaussians_path)
    to_cuda = lambda key: torch.from_numpy(payload[key]).float().cuda()
    means, quats = to_cuda("centers"), to_cuda("quats_wxyz")
    scales, opacities = to_cuda("scales"), to_cuda("opacities")
    colors = to_cuda("colors")

    width, height = int(transforms["w"]), int(transforms["h"])
    intrinsics = torch.tensor([
        [transforms["fl_x"], 0.0, transforms["cx"]],
        [0.0, transforms["fl_y"], transforms["cy"]],
        [0.0, 0.0, 1.0],
    ], dtype=torch.float32, device="cuda")[None]

    try:
        lpips_model = _load_lpips_model("cuda")
    except Exception:
        lpips_model = None
    scores: Dict[int, Dict[str, Optional[float]]] = {}
    for index, frame in enumerate(transforms["frames"]):
        c2w_cv = np.asarray(frame["transform_matrix"], dtype=np.float64) @ _GL_CV_FLIP
        viewmat = torch.from_numpy(np.linalg.inv(c2w_cv)).float().cuda()[None]
        with torch.no_grad():
            rendered, _alphas, _meta = rasterization(
                means=means, quats=quats, scales=scales, opacities=opacities,
                colors=colors, viewmats=viewmat, Ks=intrinsics,
                width=width, height=height, render_mode="RGB",
            )
        pred = rendered[0].clamp(0, 1).cpu().numpy()
        gt = np.asarray(Image.open(shared_dir / frame["file_path"]))[..., :3] / 255.0
        pred32, gt32 = pred.astype(np.float32), gt.astype(np.float32)
        perceptual = None
        with torch.no_grad():
            structure = _torch_ssim(pred32, gt32)
            if lpips_model is not None and min(width, height) >= _LPIPS_MIN_SIDE:
                perceptual = float(lpips_model(
                    torch.from_numpy(pred32).permute(2, 0, 1)[None].cuda() * 2 - 1,
                    torch.from_numpy(gt32).permute(2, 0, 1)[None].cuda() * 2 - 1,
                ))
        scores[index] = {"psnr": psnr(pred, gt.astype(np.float64)), "ssim": float(structure),
                         "lpips": perceptual}
    return scores


def evaluate_episode(episode_dir: Path, shared_root: Path, args) -> Optional[Dict[str, Any]]:
    scene, difficulty, seed = episode_dir.parent.name.rsplit("__", 2)
    shared_dir = shared_root / ("%s__%s" % (scene, seed))
    transforms_path = shared_dir / "transforms_eval_shared.json"
    if not transforms_path.exists():
        return None
    gaussians_path = resolve_gaussians(episode_dir, args.reconstruction_run)
    if gaussians_path is None:
        return None
    out_path = (
        gaussians_path.parent / "eval_shared.json"
        if gaussians_path.parent != episode_dir
        else episode_dir / "eval_shared.json"
    )
    if out_path.exists() and not args.overwrite:
        return json.loads(out_path.read_text())

    transforms = json.loads(transforms_path.read_text())
    scores = render_views(gaussians_path, shared_dir, transforms)

    views = []
    label_keys = sorted(
        {key for frame in transforms["frames"] for key in frame.get("occlusion", {})}
    )
    for index, frame in enumerate(transforms["frames"]):
        views.append({
            "index": index,
            "stratum": frame.get("stratum"),
            "psnr": round(scores[index]["psnr"], 3),
            "ssim": round(scores[index]["ssim"], 4),
            "lpips": None if scores[index]["lpips"] is None else round(scores[index]["lpips"], 4),
            "occlusion": frame.get("occlusion", {}),
        })
    class_psnr: Dict[str, Dict[str, Any]] = {}
    for key in label_keys:
        groups: Dict[str, list] = {}
        for view in views:
            label = view["occlusion"].get(key, {}).get("class")
            if label:
                groups.setdefault(label, []).append(view)
        class_psnr[key] = {}
        for label, members in sorted(groups.items()):
            perceptual = [view["lpips"] for view in members]
            class_psnr[key][label] = {
                "psnr": round(float(np.mean([view["psnr"] for view in members])), 3),
                "n": len(members),
                "ssim": round(float(np.mean([view["ssim"] for view in members])), 4),
                "lpips": (None if any(value is None for value in perceptual)
                          else round(float(np.mean(perceptual)), 4)),
            }

    import gsplat

    result = {
        "episode_dir": str(episode_dir),
        "difficulty": difficulty,
        "shared_set": str(shared_dir),
        "gaussians": str(gaussians_path),
        "renderer": "gsplat-%s" % gsplat.__version__,
        "color_model": "sh0-precomputed",
        "views": views,
        "class_psnr": class_psnr,
    }
    out_path.write_text(json.dumps(result, indent=2))
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", nargs="*", help="episode dirs (default: whole --runs-dir)")
    parser.add_argument("--runs-dir", default=str(_REPO_ROOT / "runs_campaign_v2"))
    parser.add_argument(
        "--shared-dir", default=str(_REPO_ROOT / "eval_assets/shared_eval_v3"),
        help="shared eval root matching the campaign protocol (v2 sets: eval_assets/shared_eval)",
    )
    parser.add_argument("--reconstruction-run", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    episode_dirs = (
        [Path(p) for p in args.episodes]
        if args.episodes
        else sorted(p.parent for p in Path(args.runs_dir).glob("*/*/manifest.json"))
    )
    shared_root = Path(args.shared_dir)
    done = skipped = failed = 0
    for episode_dir in episode_dirs:
        try:
            result = evaluate_episode(episode_dir, shared_root, args)
        except Exception as error:  # one bad artifact must not kill the sweep
            failed += 1
            print("FAILED %s: %s: %s" % (episode_dir, type(error).__name__, error))
            continue
        if result is None:
            skipped += 1
            continue
        done += 1
        cells = []
        for key, groups in sorted(result["class_psnr"].items()):
            for label in ("severe", "clean"):
                if label in groups:
                    cells.append("%s/%s %.2f(n=%d)" % (
                        key, label, groups[label]["psnr"], groups[label]["n"]))
        print("%-46s %s" % (
            "%s/%s" % (episode_dir.parent.name, episode_dir.name), "  ".join(cells)))
    print("evaluated %d episodes (%d skipped: no shared set or no gaussians; %d failed)" % (
        done, skipped, failed))


if __name__ == "__main__":
    main()
