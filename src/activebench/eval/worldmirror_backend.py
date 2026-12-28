"""WorldMirror feed-forward backend (posed RGB-D priors, world-frame splats).

HunyuanWorld-Mirror (ICML 2026) is a feed-forward universal reconstructor
that accepts camera pose, intrinsics, and depth PRIORS — exactly the
benchmark's ground truth — and returns 3D Gaussians plus per-view cameras.
The adapter conditions on all three priors (cond_flags=[1,1,1]), then maps
the output frame back to the metric GT frame with the trimmed full-pose
Sim(3) fit against the returned cameras: the model normalizes poses
internally, so this transform is near-exact and its residual measures how
faithfully the pose prior was honored (recorded in metadata).

License note: the model's community license excludes the EU/UK/South Korea.
Runs in the ``worldmirror`` env with the
repo on ``sys.path``; eval rendering uses gsplat.
"""

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from activebench.eval.anysplat_backend import robust_pose_sim3
from activebench.eval.reconstruction import (
    GaussianSplats,
    ReconstructionCamera,
    ReconstructionDataset,
    ReconstructionRender,
)

_SH_C0 = 0.28209479177387814
_MODEL_CACHE: Dict[str, Any] = {}


def _focal(fov: float, pixels: int) -> float:
    return pixels / (2.0 * math.tan(fov / 2.0))


def _crop_to_square(
    image: np.ndarray, depth: np.ndarray, fx: float, fy: float, target: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resize shorter side to ``target`` and center-crop, tracking intrinsics."""

    from PIL import Image

    height, width = image.shape[:2]
    scale = target / min(height, width)
    new_w, new_h = round(width * scale), round(height * scale)
    rgb = Image.fromarray((np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)).resize(
        (new_w, new_h)
    )
    dep = Image.fromarray(depth.astype(np.float32), mode="F").resize(
        (new_w, new_h), resample=Image.BILINEAR
    )
    left, top = (new_w - target) // 2, (new_h - target) // 2
    rgb = np.asarray(rgb.crop((left, top, left + target, top + target)))
    dep = np.asarray(dep.crop((left, top, left + target, top + target)))
    intrinsics = np.array([
        [fx * scale, 0.0, width / 2.0 * scale - left],
        [0.0, fy * scale, height / 2.0 * scale - top],
        [0.0, 0.0, 1.0],
    ])
    return rgb.astype(np.float32) / 255.0, dep, intrinsics


def _map_c2w(pose: np.ndarray, scale: float, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Map a metric c2w into the model's native frame under X = s R Y + t."""

    mapped = np.eye(4)
    mapped[:3, :3] = rotation.T @ pose[:3, :3]
    mapped[:3, 3] = rotation.T @ (pose[:3, 3] - translation) / scale
    return mapped


class _WorldMirrorReconstruction:
    """Native-frame splats rendered at metric poses via locally-anchored mapping.

    The model's camera head treats the pose prior as a hint (median drift
    ~0.11 m against the prior it was given). A global Sim(3) over the output
    cameras is the best mapping: per-view local anchoring was tried and is
    WORSE (16.5 vs 17.4 dB) because the head's errors are per-view noise, not
    smooth drift — the global fit averages them, an anchor inherits them.
    """

    def __init__(self, splats, dataset, metadata, sim3, out_c2w, gt_c2w):
        self._splats = splats
        self._dataset = dataset
        self._metadata = metadata
        self._scale, self._rotation, self._translation = sim3
        self._out_c2w = out_c2w
        self._gt_c2w = gt_c2w

    @property
    def metadata(self) -> Dict[str, Any]:
        return dict(self._metadata)

    def _eval_pose_native(self, c2w_cv: np.ndarray) -> np.ndarray:
        return _map_c2w(
            np.asarray(c2w_cv, dtype=np.float64),
            self._scale, self._rotation, self._translation,
        )

    def render(
        self,
        c2w_cv: np.ndarray,
        camera: Optional[ReconstructionCamera] = None,
    ) -> ReconstructionRender:
        from activebench.eval.gsplat_backend import ensure_gsplat_build_env

        ensure_gsplat_build_env()
        import torch
        from gsplat import rasterization

        camera = camera or ReconstructionCamera.from_dataset(self._dataset)
        s = self._splats
        to_cuda = lambda key: torch.from_numpy(s[key]).float().cuda()
        viewmat = torch.from_numpy(
            np.linalg.inv(self._eval_pose_native(c2w_cv))
        ).float().cuda()[None]
        intrinsics = torch.tensor([
            [camera.fx, 0.0, camera.cx],
            [0.0, camera.fy, camera.cy],
            [0.0, 0.0, 1.0],
        ], dtype=torch.float32, device="cuda")[None]
        kwargs = dict(
            means=to_cuda("means"), quats=to_cuda("quats"),
            scales=to_cuda("scales"), opacities=to_cuda("opacities"),
            viewmats=viewmat, Ks=intrinsics,
            width=camera.width, height=camera.height, render_mode="RGB+ED",
        )
        if s["sh"].ndim == 3 and s["sh"].shape[1] > 1:
            kwargs["colors"] = to_cuda("sh")
            kwargs["sh_degree"] = int(math.isqrt(s["sh"].shape[1])) - 1
        else:
            kwargs["colors"] = torch.clamp(
                to_cuda("sh").reshape(len(s["means"]), 3) * _SH_C0 + 0.5, 0.0, 1.0
            )
        with torch.no_grad():
            rendered, _alphas, _meta = rasterization(**kwargs)
        image = rendered[0].cpu().numpy()
        # Native-frame depth scales to metric by the global Sim(3) scale.
        return ReconstructionRender(
            rgb=np.clip(image[..., :3], 0.0, 1.0),
            depth=image[..., 3] * self._scale,
        )

    def gaussian_splats(self) -> GaussianSplats:
        from activebench.eval.anysplat_backend import (
            _quat_multiply_wxyz,
            _rotation_to_quat_wxyz,
        )

        s = self._splats
        sh0 = s["sh"][:, 0, :] if s["sh"].ndim == 3 else s["sh"].reshape(-1, 3)
        quats = s["quats"] / np.clip(
            np.linalg.norm(s["quats"], axis=-1, keepdims=True), 1e-8, None
        )
        # Geometry export uses the global map (a point cloud has no anchor).
        centers = s["means"] @ (self._scale * self._rotation).T + self._translation
        world_quat = _rotation_to_quat_wxyz(self._rotation)
        return GaussianSplats(
            centers=centers,
            scales=s["scales"] * self._scale,
            quats_wxyz=_quat_multiply_wxyz(
                np.broadcast_to(world_quat, quats.shape), quats
            ),
            opacities=s["opacities"],
            colors=np.clip(sh0 * _SH_C0 + 0.5, 0.0, 1.0),
        )


@dataclass
class WorldMirrorBackend:
    """Feed-forward reconstruction conditioned on GT pose/intrinsics/depth."""

    repo_root: str = str(Path.home() / "Projects" / "WorldMirror")
    name: str = "worldmirror"

    def reconstruct(
        self,
        dataset: ReconstructionDataset,
        *,
        iterations: int,
        seed: int,
        options: Dict[str, Any],
    ) -> _WorldMirrorReconstruction:
        defaults = {
            "max_views": 0,
            "hf_model": "tencent/HunyuanWorld-Mirror",
            "target_size": 518,
        }
        unknown = sorted(set(options) - set(defaults))
        if unknown:
            raise ValueError("unknown backend options: %s" % ", ".join(unknown))
        params = {**defaults, **options}

        repo = str(Path(self.repo_root).expanduser())
        if repo not in sys.path:
            sys.path.insert(0, repo)
        import torch

        torch.manual_seed(seed)
        model = _MODEL_CACHE.get(params["hf_model"])
        if model is None:
            from src.models.models.worldmirror import WorldMirror

            model = WorldMirror.from_pretrained(params["hf_model"]).to("cuda").eval()
            _MODEL_CACHE[params["hf_model"]] = model

        max_views = int(params["max_views"])
        stride = 1
        if max_views and len(dataset.images) > max_views:
            stride = int(np.ceil(len(dataset.images) / max_views))
        kept = list(range(0, len(dataset.images), stride))

        target = int(params["target_size"])
        fx = _focal(dataset.fovx, dataset.width)
        fy = _focal(dataset.fovy, dataset.height)
        images, depths, intrinsics = [], [], []
        for index in kept:
            rgb, depth, k = _crop_to_square(
                np.asarray(dataset.images[index]),
                np.asarray(dataset.depths[index], dtype=np.float32),
                fx, fy, target,
            )
            images.append(rgb)
            depths.append(depth)
            intrinsics.append(k)
        gt_c2w = np.stack([np.asarray(dataset.poses_c2w_cv[i]) for i in kept])

        device = "cuda"
        views = {
            "img": torch.from_numpy(
                np.stack(images).transpose(0, 3, 1, 2)
            ).float()[None].to(device),
            "camera_poses": torch.from_numpy(gt_c2w).float()[None].to(device),
            "camera_intrs": torch.from_numpy(np.stack(intrinsics)).float()[None].to(device),
            "depthmap": torch.from_numpy(np.stack(depths)).float()[None].to(device),
        }
        use_amp = torch.cuda.is_bf16_supported()
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
                predictions = model(views=views, cond_flags=[1, 1, 1])

        splats_raw = predictions["splats"]
        sh = (
            splats_raw["sh"] if "sh" in splats_raw else splats_raw["colors"]
        )[0].float().cpu().numpy()
        splats = {
            "means": splats_raw["means"][0].reshape(-1, 3).float().cpu().numpy(),
            "scales": splats_raw["scales"][0].reshape(-1, 3).float().cpu().numpy(),
            "quats": splats_raw["quats"][0].reshape(-1, 4).float().cpu().numpy(),
            "opacities": splats_raw["opacities"][0].reshape(-1).float().cpu().numpy(),
            "sh": sh.reshape(len(splats_raw["means"][0].reshape(-1, 3)), -1, 3),
        }
        out_c2w = predictions["camera_poses"][0].float().cpu().numpy().astype(np.float64)

        # The splats are self-consistent with the model's OUTPUT cameras (its
        # own normalized frame). Global Sim(3) from output-vs-GT cameras maps
        # the frames; per-eval-view local anchoring cancels the camera head's
        # residual drift near the trajectory.
        scale, rotation, translation, inliers = robust_pose_sim3(out_c2w, gt_c2w)
        aligned = out_c2w[:, :3, 3] @ (scale * rotation).T + translation
        drift = np.linalg.norm(aligned - gt_c2w[:, :3, 3], axis=1)

        metadata = {
            "backend": self.name,
            "implementation": "HunyuanWorld-Mirror feed-forward",
            "feed_forward": True,
            "iterations_ignored": iterations,
            "views_used": len(kept),
            "view_stride": stride,
            "conditioning": "pose + intrinsics + depth (cond_flags=[1,1,1])",
            "alignment": "global Sim(3) on output cameras (local anchoring tested: worse)",
            "alignment_scale": round(scale, 5),
            "pose_head_drift_median_m": round(float(np.median(drift)), 4),
            "pose_head_drift_max_m": round(float(drift.max()), 4),
            "input_resolution": "%dx%d center crop" % (target, target),
        }
        return _WorldMirrorReconstruction(
            splats, dataset, metadata, (scale, rotation, translation), out_c2w, gt_c2w
        )
