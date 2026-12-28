"""Historical GAVIS-repo reconstruction backend (depth + isotropic loss).

Kept only to reproduce archived rounds; the standard backend is
``gsplat`` (eval/gsplat_backend.py)."""

import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional

import numpy as np

from activebench.eval.reconstruction import (
    GaussianSplats,
    ReconstructionCamera,
    ReconstructionDataset,
    ReconstructionRender,
)


def _activate_repo(repo_root: str) -> None:
    repo = str(Path(repo_root).expanduser())
    if repo not in sys.path:
        sys.path.insert(0, repo)


def _options(defaults: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    unknown = sorted(set(overrides) - set(defaults))
    if unknown:
        raise ValueError("unknown backend options: %s" % ", ".join(unknown))
    return {**defaults, **overrides}


class _GavisGaussianReconstruction:
    """Adapter around a graphdeco-compatible model and the GAVIS rasterizer."""

    def __init__(self, model, dataset: ReconstructionDataset, metadata: Dict[str, Any]):
        self._model = model
        self._dataset = dataset
        self._metadata = metadata

    @property
    def metadata(self) -> Dict[str, Any]:
        return dict(self._metadata)

    def render(
        self,
        c2w_cv: np.ndarray,
        camera: Optional[ReconstructionCamera] = None,
    ) -> ReconstructionRender:
        import torch

        from gavis.backend.renderer import render
        from gavis.pose_utils import pose_to_camera

        camera = camera or ReconstructionCamera.from_dataset(self._dataset)
        camera = pose_to_camera(
            c2w_cv,
            camera.height,
            camera.width,
            camera.fovx,
            camera.fovy,
            name="eval",
        )
        pipe = SimpleNamespace(
            convert_SHs_python=False, compute_cov3D_python=False, debug=False
        )
        background = torch.zeros(3, device="cuda")
        with torch.no_grad():
            output = render(camera, self._model, pipe, background)
        rgb = output["render"].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        depth = None
        if output.get("depth") is not None:
            inv_depth = output["depth"].squeeze().cpu().numpy()
            with np.errstate(divide="ignore", invalid="ignore"):
                depth = np.where(inv_depth > 1e-6, 1.0 / inv_depth, 0.0)
        return ReconstructionRender(rgb=rgb, depth=depth)

    def gaussian_splats(self) -> GaussianSplats:
        import torch

        with torch.no_grad():
            centers = self._model.get_xyz.cpu().numpy()
            scales = self._model.get_scaling.cpu().numpy()
            quats = self._model.get_rotation.cpu().numpy()
            opacities = self._model.get_opacity.squeeze(-1).cpu().numpy()
            sh_dc = self._model.get_features[:, 0, :].cpu().numpy()
        colors = np.clip(sh_dc * 0.28209479177 + 0.5, 0.0, 1.0)
        return GaussianSplats(
            centers=centers,
            scales=scales,
            quats_wxyz=quats,
            opacities=opacities,
            colors=colors,
        )


@dataclass
class GavisDepthBackend:
    """The historical GAVIS depth-supervised trainer, kept for reproduction."""

    gavis_repo: str
    name: str = "gavis-depth"

    def reconstruct(
        self,
        dataset: ReconstructionDataset,
        *,
        iterations: int,
        seed: int,
        options: Dict[str, Any],
    ) -> _GavisGaussianReconstruction:
        _activate_repo(self.gavis_repo)
        import torch

        from gavis.train_utils import train_gaussian_model

        defaults = {
            "depth_init_pts_per_view": 10_000,
            "depth_l1_weight_init": 1.0,
            "depth_l1_weight_final": 0.01,
            "sh_degree": 3,
            "lambda_dssim": 0.2,
            "densify_from": 500,
            "densify_until": 15_000,
            "densification_interval": 100,
            "opacity_reset_interval": 3_000,
            "densify_grad_threshold": 0.0002,
            "random_background": True,
            "use_isotropic_loss": True,
        }
        params = _options(defaults, options)
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = train_gaussian_model(
            images=list(dataset.images),
            poses=list(dataset.poses_c2w_cv),
            fovx=dataset.fovx,
            fovy=dataset.fovy,
            H=dataset.height,
            W=dataset.width,
            aabb=dataset.aabb,
            depths=list(dataset.depths),
            alpha_masks=list(dataset.alpha_masks) if dataset.alpha_masks is not None else None,
            use_depth_init=True,
            use_depth_supervision=True,
            iterations=iterations,
            verbose=False,
            **params,
        )
        metadata = {
            "backend": self.name,
            "implementation": "GAVIS train_gaussian_model",
            "initialization": "RGB-D point cloud",
            "supervision": "RGB + inverse depth",
            "iterations": iterations,
            **params,
        }
        return _GavisGaussianReconstruction(model, dataset, metadata)
