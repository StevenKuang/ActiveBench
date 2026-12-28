"""AnySplat feed-forward backend (unposed; aligned to GT by Sim(3)).

AnySplat (SIGGRAPH Asia 2025, MIT) predicts 3D Gaussians AND per-view camera
poses from unposed images in a single forward pass. The benchmark supplies
ground-truth poses, so the adapter estimates a Sim(3) between AnySplat's
predicted context cameras and the GT cameras (Umeyama on camera centers) and

- renders held-out views with AnySplat's own decoder, mapping each GT eval
  camera into the model's native frame (no splat-side SH rotation needed);
- exports Gaussian centers/scales/quats transformed into the world frame for
  the geometry metrics and the viewer (SH0 colors only).

The alignment residual is recorded in the metadata — it is measurement noise
this backend adds on top of reconstruction quality, so report it alongside
results. ``iterations`` is ignored (feed-forward). Runs in the ``anysplat``
env with the AnySplat repo on ``sys.path``.
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from activebench.eval.reconstruction import (
    GaussianSplats,
    ReconstructionCamera,
    ReconstructionDataset,
    ReconstructionRender,
)

_SH_C0 = 0.28209479177387814
_MODEL_CACHE: Dict[str, Any] = {}


def umeyama_sim3(source: np.ndarray, target: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Similarity (s, R, t) minimizing ||target - (s R source + t)||^2."""

    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    mu_s, mu_t = source.mean(axis=0), target.mean(axis=0)
    xs, xt = source - mu_s, target - mu_t
    covariance = xt.T @ xs / len(source)
    u, d, vt = np.linalg.svd(covariance)
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1.0
    rotation = u @ sign @ vt
    variance = (xs**2).sum() / len(source)
    scale = float(np.trace(np.diag(d) @ sign) / max(variance, 1e-12))
    translation = mu_t - scale * rotation @ mu_s
    return scale, rotation, translation


def robust_pose_sim3(
    pred_c2w: np.ndarray,
    gt_c2w: np.ndarray,
    rounds: int = 3,
    keep: float = 0.75,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Trimmed full-pose Sim(3): Wahba on rotations, centers for scale/shift.

    Indoor walk trajectories are quasi-planar, so estimating the world
    rotation from camera CENTERS alone (plain Umeyama) is ill-conditioned;
    camera orientations pin it down. AnySplat's pose head also produces
    occasional gross outliers (observed: 3.7 m in a 3 m room against a
    0.37 m median), so the fit is trimmed. Returns (s, R, t, inlier_mask).
    """

    pred_c2w = np.asarray(pred_c2w, dtype=np.float64)
    gt_c2w = np.asarray(gt_c2w, dtype=np.float64)
    pred_centers, gt_centers = pred_c2w[:, :3, 3], gt_c2w[:, :3, 3]

    def fit(indices: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        moment = np.zeros((3, 3))
        for i in indices:
            moment += gt_c2w[i, :3, :3] @ pred_c2w[i, :3, :3].T
        u, _, vt = np.linalg.svd(moment)
        sign = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
        rotation = u @ sign @ vt
        xs = pred_centers[indices] - pred_centers[indices].mean(axis=0)
        xt = gt_centers[indices] - gt_centers[indices].mean(axis=0)
        denominator = float((xs**2).sum())
        scale = float((xt * (xs @ rotation.T)).sum() / max(denominator, 1e-12))
        translation = gt_centers[indices].mean(axis=0) - scale * rotation @ pred_centers[
            indices
        ].mean(axis=0)
        return scale, rotation, translation

    indices = np.arange(len(pred_c2w))
    scale, rotation, translation = fit(indices)
    for _ in range(rounds):
        residuals = np.linalg.norm(
            pred_centers @ (scale * rotation).T + translation - gt_centers, axis=1
        )
        kept = max(4, int(len(pred_c2w) * keep))
        indices = np.argsort(residuals)[:kept]
        scale, rotation, translation = fit(indices)
    inliers = np.zeros(len(pred_c2w), dtype=bool)
    inliers[indices] = True
    return scale, rotation, translation, inliers


def _quat_multiply_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], axis=-1)


def _rotation_to_quat_wxyz(rotation: np.ndarray) -> np.ndarray:
    w = np.sqrt(max(0.0, 1.0 + rotation[0, 0] + rotation[1, 1] + rotation[2, 2])) / 2.0
    if w < 1e-8:
        # Fall back through the largest diagonal element.
        i = int(np.argmax(np.diag(rotation)))
        j, k = (i + 1) % 3, (i + 2) % 3
        r = np.sqrt(max(1e-12, 1.0 + rotation[i, i] - rotation[j, j] - rotation[k, k]))
        q = np.zeros(4)
        q[0] = (rotation[k, j] - rotation[j, k]) / (2 * r)
        q[1 + i] = r / 2.0
        q[1 + j] = (rotation[j, i] + rotation[i, j]) / (2 * r)
        q[1 + k] = (rotation[k, i] + rotation[i, k]) / (2 * r)
        return q
    return np.array([
        w,
        (rotation[2, 1] - rotation[1, 2]) / (4 * w),
        (rotation[0, 2] - rotation[2, 0]) / (4 * w),
        (rotation[1, 0] - rotation[0, 1]) / (4 * w),
    ])


def _prepare_images(dataset: ReconstructionDataset, stride: int):
    """Replicate AnySplat's process_image (resize short side, center crop 448)."""

    import torch
    from PIL import Image

    tensors = []
    kept = list(range(0, len(dataset.images), stride))
    for index in kept:
        array = np.asarray(dataset.images[index])
        img = Image.fromarray((np.clip(array, 0.0, 1.0) * 255).astype(np.uint8))
        width, height = img.size
        if width > height:
            new_h = 448
            new_w = int(width * (new_h / height))
        else:
            new_w = 448
            new_h = int(height * (new_w / width))
        img = img.resize((new_w, new_h))
        left, top = (new_w - 448) // 2, (new_h - 448) // 2
        img = img.crop((left, top, left + 448, top + 448))
        tensors.append(
            torch.from_numpy(np.asarray(img).astype(np.float32) / 255.0).permute(2, 0, 1)
        )
    return torch.stack(tensors, dim=0), kept


class _AnySplatReconstruction:
    def __init__(self, model, gaussians, sim3, dataset, metadata):
        self._model = model
        self._gaussians = gaussians
        self._scale, self._rotation, self._translation = sim3
        self._dataset = dataset
        self._metadata = metadata

    @property
    def metadata(self) -> Dict[str, Any]:
        return dict(self._metadata)

    def _to_native_extrinsic(self, c2w_cv: np.ndarray) -> np.ndarray:
        """Map a GT-world camera into AnySplat's native frame."""

        pose = np.asarray(c2w_cv, dtype=np.float64)
        native = np.eye(4)
        native[:3, :3] = self._rotation.T @ pose[:3, :3]
        native[:3, 3] = self._rotation.T @ (pose[:3, 3] - self._translation) / self._scale
        return native

    def render(
        self,
        c2w_cv: np.ndarray,
        camera: Optional[ReconstructionCamera] = None,
    ) -> ReconstructionRender:
        import torch

        camera = camera or ReconstructionCamera.from_dataset(self._dataset)
        device = next(self._model.parameters()).device
        extrinsic = torch.from_numpy(
            self._to_native_extrinsic(c2w_cv)
        ).float().to(device)[None, None]
        intrinsic = torch.tensor([
            [camera.fx / camera.width, 0.0, camera.cx / camera.width],
            [0.0, camera.fy / camera.height, camera.cy / camera.height],
            [0.0, 0.0, 1.0],
        ], dtype=torch.float32, device=device)[None, None]
        ones = torch.ones(1, 1, device=device)
        with torch.no_grad():
            output = self._model.decoder.forward(
                self._gaussians, extrinsic, intrinsic,
                ones * 0.01, ones * 100.0, (camera.height, camera.width),
                depth_mode="depth",
            )
        rgb = output.color[0, 0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        depth = None
        if getattr(output, "depth", None) is not None:
            # Native-frame depth scales back to metric by the Sim(3) scale.
            # Their decoder's depth layout varies ([b,v,H,W] vs [b,H,W]);
            # normalize by collapsing every leading dimension.
            depth = np.asarray(output.depth.detach().cpu().numpy(), dtype=np.float32)
            depth = depth.reshape(-1, camera.height, camera.width)[0] * self._scale
        return ReconstructionRender(rgb=rgb, depth=depth)

    def gaussian_splats(self) -> GaussianSplats:
        g = self._gaussians
        means = g.means[0].float().cpu().numpy()
        scales = g.scales[0].float().cpu().numpy()
        quats = g.rotations[0].float().cpu().numpy()  # wxyz (3DGS ply layout)
        opacities = g.opacities[0].float().cpu().numpy()
        sh0 = g.harmonics[0][:, :, 0].float().cpu().numpy()  # (N, 3)

        means_world = means @ (self._scale * self._rotation).T + self._translation
        norm = np.linalg.norm(quats, axis=-1, keepdims=True)
        quats = quats / np.clip(norm, 1e-8, None)
        world_quat = _rotation_to_quat_wxyz(self._rotation)
        quats_world = _quat_multiply_wxyz(np.broadcast_to(world_quat, quats.shape), quats)
        return GaussianSplats(
            centers=means_world,
            scales=scales * self._scale,
            quats_wxyz=quats_world,
            opacities=opacities,
            colors=np.clip(sh0 * _SH_C0 + 0.5, 0.0, 1.0),
        )


@dataclass
class AnySplatBackend:
    """Feed-forward reconstruction; Sim(3)-aligned to the benchmark frame."""

    repo_root: str = str(Path.home() / "Projects" / "AnySplat")
    name: str = "anysplat"

    def reconstruct(
        self,
        dataset: ReconstructionDataset,
        *,
        iterations: int,
        seed: int,
        options: Dict[str, Any],
    ) -> _AnySplatReconstruction:
        defaults = {"max_views": 0, "hf_model": "lhjiang/anysplat"}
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
            from src.model.model.anysplat import AnySplat

            model = AnySplat.from_pretrained(params["hf_model"])
            model = model.to("cuda").eval()
            for parameter in model.parameters():
                parameter.requires_grad = False
            _MODEL_CACHE[params["hf_model"]] = model

        max_views = int(params["max_views"])
        stride = 1
        if max_views and len(dataset.images) > max_views:
            stride = int(np.ceil(len(dataset.images) / max_views))
        images, kept = _prepare_images(dataset, stride)
        with torch.no_grad():
            gaussians, pred_context_pose = model.inference(images[None].to("cuda"))

        predicted_c2w = pred_context_pose["extrinsic"][0].float().cpu().numpy()
        gt_c2w = np.stack([np.asarray(dataset.poses_c2w_cv[i]) for i in kept])
        scale, rotation, translation, inliers = robust_pose_sim3(
            predicted_c2w, gt_c2w
        )
        predicted_centers, gt_centers = predicted_c2w[:, :3, 3], gt_c2w[:, :3, 3]
        aligned = predicted_centers @ (scale * rotation).T + translation
        residuals = np.linalg.norm(aligned - gt_centers, axis=1)
        residual = float(np.sqrt((residuals**2).mean()))
        inlier_rmse = float(np.sqrt((residuals[inliers] ** 2).mean()))

        metadata = {
            "backend": self.name,
            "implementation": "AnySplat feed-forward (lhjiang/anysplat)",
            "feed_forward": True,
            "iterations_ignored": iterations,
            "views_used": len(kept),
            "view_stride": stride,
            "alignment": "trimmed full-pose Sim(3) (Wahba rotations + center scale/shift)",
            "alignment_rmse_m": round(residual, 4),
            "alignment_inlier_rmse_m": round(inlier_rmse, 4),
            "alignment_inliers": int(inliers.sum()),
            "alignment_scale": round(scale, 5),
            "input_resolution": "448x448 center crop",
            "sh_export": "SH0 colors only (viewer); appearance rendered natively",
        }
        return _AnySplatReconstruction(
            model, gaussians, (scale, rotation, translation), dataset, metadata
        )
