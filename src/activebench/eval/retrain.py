"""Tier-2 metric: standardized reconstruction + quality evaluation.

Protocol (identical for every method, that is the point):

1. Pass exactly the episode's standardized reconstruction frames to a selected
   backend. The default is vanilla 3DGS optimization with RGB-D point-cloud
   initialization and RGB-only supervision. Distractor masks are NOT applied
   by default: contaminated captures bake ghosts into the model and cost score
   against the clean ground truth (``use_masks=True`` gives the masked upper
   bound).
2. Render the held-out clean eval views and report appearance
   (PSNR / SSIM / optional LPIPS) and depth MAE **per eval stratum**
   (level / lookup / lookdown, Tier-3).
3. Compare opacity-filtered Gaussian means against the GT surface samples
   and report completeness@τ **per orientation bin** (up / side / down,
   Tier-1 bins) plus accuracy (recon→GT distances, floaters penalized).

The geometry helpers and evaluation schema are backend-independent. Individual
backends declare their own runtime dependencies.
"""

import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from activebench.eval.reconstruction import (
    ReconstructionBackend,
    ReconstructionCamera,
    create_reconstruction_backend,
    reconstruction_artifacts,
)

from activebench.eval.dataset import load_training_dataset
from activebench.entry_tables import table as entry_table

# Episode method identities that a native map of ActiveGS may belong to.
ACTIVEGS_ENTRIES = entry_table('retrain.activegs_entries', ("activegs-native-loop-v1",))


DEFAULT_TAUS = (0.05, 0.10)
DEFAULT_BIN_COS = 0.7
DEFAULT_OPACITY_THRESHOLD = 0.5
# Gaussians below this opacity are dropped from the exported model: they are
# individually invisible and keeping them roughly doubles the artifact. Scoring
# runs on the export, so this defines the evaluated model rather than creating a
# gap between the measured and the shipped one.
_VISIBILITY_CUTOFF = 0.05
ACCURACY_CAP = 1.0  # meters; keeps far floaters from dominating the mean
_SH_C0 = 0.28209479177387814
_GAUSSIAN_3D = "gaussian_3d_v1"
_ACTIVEGS_SURFEL_2D = "activegs_surfel_2d_v1"


def _episode_method_identity(manifest: Dict[str, Any]) -> Any:
    """The registry identity the acquisition ran under.

    The black-box native-loop adapters report the upstream method name
    (``activegs``, ``trace``) as ``method.name``; the runtime records the
    registry identity it launched them under in the native-final export binding
    and in the factory declaration source. Both are used when present and must
    agree; episodes without them (legacy) keep ``method.name``.
    """
    bound = (manifest.get("native_final_reconstruction") or {}).get("method_name")
    source = ((manifest.get("runtime") or {}).get("factory_inputs") or {}).get("declaration_source")
    declared = source.split(":", 1)[1] if isinstance(source, str) and source.startswith("registry:") else None
    identities = {name for name in (bound, declared) if name is not None}
    if len(identities) > 1:
        raise ValueError("episode method identities disagree: %s" % sorted(identities))
    return identities.pop() if identities else manifest.get("method", {}).get("name")


def _native_primitive_model(episode_dir: Path, native_record: Dict[str, Any]) -> str:
    """Bind the native rendering family to the acquisition method identity.

    A zero scale does not identify a surfel model. ActiveGS needs both its
    external episode identity and its validated exporter receipt; legacy 3D
    Gaussian exports remain evaluable without an acquisition manifest.
    """
    from activebench.native_deadline import _primitive_model

    manifest_path = Path(episode_dir) / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    method_name = _episode_method_identity(manifest)
    activegs_names = ACTIVEGS_ENTRIES
    if native_record.get("method") == "activegs" and method_name not in activegs_names:
        raise ValueError("ActiveGS native renderer requires its matching episode method identity")
    if native_record.get("method") == "trace" and method_name not in ("trace", "trace-blackbox-v1"):
        raise ValueError("TRACE native renderer requires its matching episode method identity")
    family = _primitive_model(method_name, native_record)
    declared = native_record.get("primitive_model")
    if declared is not None and declared != family:
        raise ValueError("native primitive model conflicts with the episode method identity")
    return family


def psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    """PSNR in dB between images scaled to [0, 1]."""

    mse = float(np.mean((pred.astype(np.float64) - gt.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10(1.0 / mse))


def _torch_ssim(pred: np.ndarray, gt: np.ndarray) -> float:
    """Channel-averaged SSIM matching the standard 3DGS metric."""

    import torch
    import torch.nn.functional as functional

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.from_numpy(pred).permute(2, 0, 1).unsqueeze(0).to(device)
    y = torch.from_numpy(gt).permute(2, 0, 1).unsqueeze(0).to(device)
    coords = torch.arange(11, dtype=x.dtype, device=device) - 5
    gaussian = torch.exp(-(coords**2) / (2 * 1.5**2))
    gaussian /= gaussian.sum()
    window = (gaussian[:, None] * gaussian[None, :]).expand(3, 1, 11, 11)
    mu_x = functional.conv2d(x, window, padding=5, groups=3)
    mu_y = functional.conv2d(y, window, padding=5, groups=3)
    mu_x_sq = mu_x.square()
    mu_y_sq = mu_y.square()
    mu_xy = mu_x * mu_y
    sigma_x = functional.conv2d(x * x, window, padding=5, groups=3) - mu_x_sq
    sigma_y = functional.conv2d(y * y, window, padding=5, groups=3) - mu_y_sq
    sigma_xy = functional.conv2d(x * y, window, padding=5, groups=3) - mu_xy
    score = ((2 * mu_xy + 0.01**2) * (2 * sigma_xy + 0.03**2)) / (
        (mu_x_sq + mu_y_sq + 0.01**2) * (sigma_x + sigma_y + 0.03**2)
    )
    return float(score.mean())


def geometry_metrics(
    recon_points: np.ndarray,
    gt_points: np.ndarray,
    gt_normals: np.ndarray,
    taus=DEFAULT_TAUS,
    bin_cos: float = DEFAULT_BIN_COS,
) -> Dict[str, Any]:
    """Completeness@τ per orientation bin and recon→GT accuracy."""

    from scipy.spatial import cKDTree

    result: Dict[str, Any] = {"num_recon_points": int(len(recon_points))}
    n_y = gt_normals[:, 1]
    bins = {
        "up": n_y > bin_cos,
        "down": n_y < -bin_cos,
        "side": np.abs(n_y) <= bin_cos,
    }
    if len(recon_points) == 0:
        result["bins"] = {
            name: {"num_points": int(mask.sum()), **{"completeness@%.2f" % t: 0.0 for t in taus}}
            for name, mask in bins.items()
        }
        result.update({"completeness@%.2f" % t: 0.0 for t in taus})
        result["accuracy"] = {"mean": ACCURACY_CAP, "median": ACCURACY_CAP,
                              "frac_within@%.2f" % taus[0]: 0.0}
        return result

    recon_tree = cKDTree(recon_points)
    gt_to_recon, _ = recon_tree.query(gt_points, k=1)
    result["bins"] = {}
    for name, mask in bins.items():
        entry = {"num_points": int(mask.sum())}
        for tau in taus:
            entry["completeness@%.2f" % tau] = (
                float((gt_to_recon[mask] < tau).mean()) if mask.any() else 0.0
            )
        result["bins"][name] = entry
    for tau in taus:
        result["completeness@%.2f" % tau] = float((gt_to_recon < tau).mean())

    gt_tree = cKDTree(gt_points)
    recon_to_gt, _ = gt_tree.query(recon_points, k=1)
    recon_to_gt = np.minimum(recon_to_gt, ACCURACY_CAP)
    result["accuracy"] = {
        "mean": float(recon_to_gt.mean()),
        "median": float(np.median(recon_to_gt)),
        "frac_within@%.2f" % taus[0]: float((recon_to_gt < taus[0]).mean()),
    }
    return result


@dataclass
class RetrainConfig:
    backend: str = "vanilla-3dgs"
    run_name: Optional[str] = None
    backend_options: Dict[str, Any] = field(default_factory=dict)
    train_iterations: int = 30_000
    use_masks: bool = False
    opacity_threshold: float = DEFAULT_OPACITY_THRESHOLD
    aabb_margin: float = 0.1
    seed: int = 0
    max_depth: float = 8.0
    # Additional common output sizes scored from the canonical eval render.
    # Targets must not exceed the eval-set resolution.
    evaluation_resolutions: Tuple[Tuple[int, int], ...] = ()
    # Protocol runs use LPIPS for model selection and must not silently emit
    # null values when its package or pretrained weights are unavailable.
    require_lpips: bool = False
    # Persist renders and generic Gaussian artifacts under the named backend run.
    save_renders: bool = False
    # Re-score an existing gaussians.npz without retraining (e.g. against a
    # rerendered higher-resolution shared eval set). Training-time fields of
    # a previous eval.json are preserved; only scores are recomputed.
    eval_only: bool = False
    # Ignore a raw sh0 band on reload so that a matrix mixing pre- and
    # post-sh0 artifacts is scored in one regime. See NpzGaussianReconstruction.
    force_legacy_dc: bool = False
    # Inherit completeness/accuracy from the eval being replaced instead of
    # recomputing an identical value. Only valid when the model and the GT
    # surface samples are unchanged, i.e. for an eval-set-only re-score.
    reuse_geometry: bool = False


class NpzGaussianReconstruction:
    """Renderable reconstruction reloaded from a saved ``gaussians.npz``.

    The artifact stores post-activation parameters (linear scales, sigmoid
    opacities, normalized wxyz quaternions) above the visibility cutoff, plus
    ``sh_rest``/``sh_degree`` when the backend trained view-dependent color.

    Colour comes from the raw ``sh0`` band when present, which reproduces the
    exported model exactly. Artifacts written before ``sh0`` was stored only
    carry the clamped [0, 1] ``colors``; the DC is then recovered from those and
    every gaussian that had clamped out of gamut comes back altered, so such a
    file cannot reproduce the numbers it was scored with (``raw_dc`` is False).
    """

    def __init__(self, npz_path: Path, force_legacy_dc: bool = False,
                 primitive_model: str = _GAUSSIAN_3D):
        from activebench.eval.gsplat_backend import ensure_gsplat_build_env

        ensure_gsplat_build_env()
        import torch

        if primitive_model not in (_GAUSSIAN_3D, _ACTIVEGS_SURFEL_2D):
            raise ValueError("unsupported Gaussian primitive model: %r" % primitive_model)
        self.primitive_model = primitive_model
        self._npz_path = Path(npz_path)
        data = np.load(self._npz_path)
        self.num_loaded = int(data["opacities"].shape[0])
        self.sh_degree = int(data["sh_degree"]) if "sh_degree" in data else 0
        stored_family = str(data["primitive_model"]) if "primitive_model" in data else None
        if stored_family is not None and stored_family != primitive_model:
            raise ValueError("saved Gaussian primitive model conflicts with the selected renderer")
        scales = np.asarray(data["scales"])
        if scales.shape != (self.num_loaded, 3) or not np.isfinite(scales).all():
            raise ValueError("invalid Gaussian scales")
        if primitive_model == _ACTIVEGS_SURFEL_2D:
            if not ((scales[:, :2] > 0).all() and (scales[:, 2] == 0).all()):
                raise ValueError("ActiveGS surfel renderer requires two positive scales and a zero third scale")
            if self.sh_degree != 0 or ("sh_rest" in data and data["sh_rest"].size):
                raise ValueError("ActiveGS surfel renderer requires raw RGB without higher-order SH")
            if "sh0" not in data or force_legacy_dc:
                raise ValueError("ActiveGS surfel renderer requires preserved raw color in sh0")
        elif not (scales > 0).all():
            raise ValueError("3D Gaussian renderer requires positive scales on all three axes")
        # ``force_legacy_dc`` exists for cross-cell homogeneity, not fidelity:
        # when part of a matrix predates the ``sh0`` export, scoring the newer
        # cells through their raw band and the older ones through clamped RGB
        # mixes two regimes and biases the comparison between them. Forcing the
        # clamped path everywhere costs ~0.15 dB uniformly and keeps the matrix
        # internally comparable, which is what a ranking needs.
        if "sh0" in data and not force_legacy_dc:
            sh0 = data["sh0"].astype(np.float32)
            self.raw_dc = True
        else:
            # Legacy artifact: recover the DC band from the clamped RGB. Any
            # gaussian whose DC mapped outside [0, 1] comes back changed, so a
            # re-score of such a file cannot reproduce its original numbers.
            sh0 = ((data["colors"].astype(np.float32) - 0.5) / _SH_C0)[:, None, :]
            self.raw_dc = False
        if self.sh_degree > 0 and "sh_rest" in data:
            sh = np.concatenate([sh0, data["sh_rest"].astype(np.float32)], axis=1)
        else:
            self.sh_degree = 0
            sh = sh0
        to_cuda = lambda a: torch.from_numpy(np.ascontiguousarray(a)).float().cuda()
        self._means = to_cuda(data["centers"])
        self._scales = to_cuda(data["scales"])
        self._quats = to_cuda(data["quats_wxyz"])
        opacity = np.asarray(data['opacities'])
        if opacity.shape not in ((self.num_loaded,), (self.num_loaded, 1)):
            raise ValueError('Gaussian opacities must have shape N or Nx1')
        self._opacities = to_cuda(opacity.reshape(-1))
        self._sh = to_cuda(sh)
        # ActiveGS uses direct per-primitive RGB, including values outside the
        # viewer range. Passing it through an SH renderer would clamp negative
        # colors before compositing and change the exported native model.
        self._raw_rgb = to_cuda(sh0[:, 0, :] * _SH_C0 + 0.5) if primitive_model == _ACTIVEGS_SURFEL_2D else None
        self._sh0 = sh0
        self._arrays = {
            key: np.asarray(data[key])
            for key in ("centers", "scales", "quats_wxyz", "opacities", "colors")
        }
        self._arrays['opacities'] = opacity.reshape(-1)
        self._sh_rest = np.asarray(data["sh_rest"]) if "sh_rest" in data else None

    @property
    def metadata(self) -> Dict[str, Any]:
        return {
            "renderer": ("npz-reload (gsplat rasterization_2dgs)"
                         if self.primitive_model == _ACTIVEGS_SURFEL_2D
                         else "npz-reload (gsplat rasterization)"),
            "primitive_model": self.primitive_model,
            "source_npz": str(self._npz_path),
            "num_loaded_gaussians": self.num_loaded,
            "sh_degree": self.sh_degree,
        }

    def render(self, c2w_cv: np.ndarray, camera) -> "ReconstructionRender":
        import torch
        from activebench.eval.reconstruction import ReconstructionRender

        viewmat = torch.from_numpy(
            np.linalg.inv(np.asarray(c2w_cv, dtype=np.float64))
        ).float().cuda()[None]
        intrinsics = torch.tensor([
            [camera.fx, 0.0, camera.cx],
            [0.0, camera.fy, camera.cy],
            [0.0, 0.0, 1.0],
        ], dtype=torch.float32, device="cuda")[None]
        with torch.no_grad():
            render_kwargs = dict(
                means=self._means,
                quats=self._quats,
                scales=self._scales,
                opacities=self._opacities,
                colors=self._sh,
                sh_degree=self.sh_degree,
                viewmats=viewmat,
                Ks=intrinsics,
                width=camera.width,
                height=camera.height,
                render_mode="RGB+ED",
            )
            if self.primitive_model == _ACTIVEGS_SURFEL_2D:
                from gsplat import rasterization_2dgs

                # gsplat 1.5.3 accepts per-camera raw RGB but its 2D RGB+ED
                # path does not broadcast Nx3 colors before appending CxNx1
                # depths. Supply the single camera axis explicitly.
                render_kwargs.update(colors=self._raw_rgb[None], sh_degree=None)
                rendered, _alphas, _normals, _surf_normals, _distort, _median, _meta = rasterization_2dgs(**render_kwargs)
            else:
                from gsplat import rasterization

                rendered, _alphas, _meta = rasterization(**render_kwargs)
        image = rendered[0].cpu().numpy()
        return ReconstructionRender(
            rgb=np.clip(image[..., :3], 0.0, 1.0), depth=image[..., 3]
        )

    def gaussian_splats(self):
        from activebench.eval.reconstruction import GaussianSplats

        kwargs: Dict[str, Any] = dict(
            centers=self._arrays["centers"],
            scales=self._arrays["scales"],
            quats_wxyz=self._arrays["quats_wxyz"],
            opacities=self._arrays["opacities"],
            colors=self._arrays["colors"],
        )
        if self.primitive_model == _ACTIVEGS_SURFEL_2D:
            kwargs["sh0"] = self._sh0
        if self._sh_rest is not None and self.sh_degree > 0:
            kwargs["sh_rest"] = self._sh_rest
            kwargs["sh_degree"] = self.sh_degree
        return GaussianSplats(**kwargs)


class EvaluationAlignedGaussian:
    """Evaluate an unchanged saved model in a rigidly fixed world gauge.

    Rendering transforms cameras into the original model frame, preserving SH
    directions and original Gaussian bytes. Geometry uses world-frame centers.
    This wrapper performs no fitting, scaling, model export or optimization.
    """

    def __init__(self, reconstruction, model_to_world):
        transform = np.asarray(model_to_world, dtype=np.float64)
        if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                or not np.allclose(transform[3], [0., 0., 0., 1.], atol=1e-9, rtol=0)
                or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-6, rtol=0)
                or not np.isclose(np.linalg.det(transform[:3, :3]), 1., atol=1e-6, rtol=0)):
            raise ValueError('evaluation alignment must be a finite rigid SE3 with scale one')
        self.reconstruction = reconstruction
        self.model_to_world = transform.copy()
        self.world_to_model = np.linalg.inv(transform)

    def __getattr__(self, name):
        return getattr(self.reconstruction, name)

    @property
    def metadata(self):
        return {**self.reconstruction.metadata, 'evaluation_alignment': dict(
            evaluation_only=True, scale=1., transform_model_to_world=self.model_to_world.tolist(),
            rendering='inverse rigid transform of evaluation cameras; saved model unchanged')}

    def render(self, c2w_cv, camera=None):
        return self.reconstruction.render(self.world_to_model @ np.asarray(c2w_cv), camera=camera)

    def gaussian_splats(self):
        from scipy.spatial.transform import Rotation
        splats = self.reconstruction.gaussian_splats()
        rotation = self.model_to_world[:3, :3]
        quats = (Rotation.from_matrix(rotation) *
                 Rotation.from_quat(splats.quats_wxyz[:, [1, 2, 3, 0]])).as_quat()
        return replace(splats,
            centers=splats.centers @ rotation.T + self.model_to_world[:3, 3],
            quats_wxyz=quats[:, [3, 0, 1, 2]])


def _camera_from_payload(
    payload: Dict[str, Any],
    fallback: ReconstructionCamera,
) -> ReconstructionCamera:
    """Read exact eval intrinsics, falling back for legacy local eval sets."""

    return ReconstructionCamera(
        width=int(payload.get("w", fallback.width)),
        height=int(payload.get("h", fallback.height)),
        fx=float(payload.get("fl_x", fallback.fx)),
        fy=float(payload.get("fl_y", fallback.fy)),
        cx=float(payload.get("cx", fallback.cx)),
        cy=float(payload.get("cy", fallback.cy)),
    )


def export_gaussian_artifacts(reconstruction, artifacts, config) -> Dict[str, Any]:
    """Write ``points.npz`` + ``gaussians.npz`` and describe what was kept.

    ``gaussians.npz`` is both the viewer's model and the unit a re-score loads,
    so it stores everything rendering depends on:

    - the raw DC band as ``sh0``. ``colors`` is the clamped [0, 1] RGB the
      viewer wants, and on real scenes ~22% of its channels sit on a clamp
      boundary; reconstructing the DC from it would silently darken or brighten
      those gaussians on reload. ``colors`` stays for viewer compatibility.
    - ``sh_rest``/``sh_degree`` when the backend trained view-dependent colour.

    The ``opacity > 0.05`` visibility cutoff is kept: it roughly halves the file
    and those gaussians are individually invisible. Because scoring now happens
    on this artifact, the cutoff is part of the evaluated model rather than a
    discrepancy between what is measured and what is shipped.
    """

    from activebench.common.io import save_npz_compressed

    splats = reconstruction.gaussian_splats()
    opacity = splats.opacities
    keep = opacity > config.opacity_threshold
    save_npz_compressed(
        artifacts.points_path,
        points=splats.centers[keep].astype(np.float32),
        colors=(splats.colors[keep] * 255).astype(np.uint8),
    )

    vis = opacity > _VISIBILITY_CUTOFF
    npz_payload = dict(
        centers=splats.centers[vis].astype(np.float32),
        scales=splats.scales[vis].astype(np.float32),
        quats_wxyz=splats.quats_wxyz[vis].astype(np.float32),
        opacities=opacity[vis].astype(np.float32),
        colors=splats.colors[vis].astype(np.float32),
    )
    if splats.sh0 is not None:
        npz_payload["sh0"] = splats.sh0[vis].astype(np.float32)
    if splats.sh_rest is not None:
        npz_payload["sh_rest"] = splats.sh_rest[vis].astype(np.float32)
        npz_payload["sh_degree"] = int(splats.sh_degree)
    if getattr(reconstruction, "primitive_model", _GAUSSIAN_3D) == _ACTIVEGS_SURFEL_2D:
        npz_payload["primitive_model"] = _ACTIVEGS_SURFEL_2D
    save_npz_compressed(artifacts.gaussians_path, **npz_payload)
    return {
        "trained_gaussians": int(len(splats.centers)),
        "exported_gaussians": int(vis.sum()),
        "visibility_cutoff": _VISIBILITY_CUTOFF,
        "raw_dc_exported": splats.sh0 is not None,
        "scored_from_export": True,
    }


def fixed_depth_metrics(pred_depth, gt_depth, max_depth):
    """Score every valid reference pixel, charging invalid predictions as missing."""
    gt_valid = np.isfinite(gt_depth) & (gt_depth > 0) & (gt_depth < max_depth)
    if not gt_valid.any():
        return None
    pred, gt = np.asarray(pred_depth)[gt_valid], np.asarray(gt_depth)[gt_valid]
    valid = np.isfinite(pred) & (pred > 0)
    errors = np.abs(np.where(valid, pred, 0)-gt)
    capped = np.where(valid, errors, max_depth)
    return dict(render_coverage=float(valid.mean()), depth_mae_fixed=float(capped.mean()),
                depth_p50_fixed=float(np.median(capped)),
                depth_mae_zerofill=float(np.where(valid, errors, gt).mean()))


def _finite_mean(values):
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    return float(values[valid].mean()) if valid.any() else None


def _aggregate_appearance(per_stratum: Dict[str, Dict[str, list]]) -> Dict[str, Any]:
    appearance = {
        stratum: {
            metric: _finite_mean(values)
            for metric, values in metrics.items()
        }
        for stratum, metrics in per_stratum.items()
    }
    all_metrics: Dict[str, Any] = {}
    for metric in (
        "psnr", "ssim", "lpips", "depth_mae",
        "render_coverage", "depth_mae_fixed", "depth_p50_fixed",
        "depth_mae_zerofill",
    ):
        values = [
            value
            for metrics in per_stratum.values()
            for value in metrics.get(metric, [])
        ]
        all_metrics[metric] = _finite_mean(values)
    appearance["all"] = all_metrics
    return appearance


def _resize_rgb(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Area-resample an RGB float image without an 8-bit round trip."""

    import torch
    import torch.nn.functional as functional

    if image.shape[:2] == (height, width):
        return image
    tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None]
    resized = functional.interpolate(tensor, size=(height, width), mode="area")
    return resized[0].permute(1, 2, 0).numpy()


# LPIPS's AlexNet backbone pools the input five times, so a side shorter than
# this collapses an intermediate feature map to zero width and raises inside
# torch. Measured on the pinned net: 31 px per side still runs, 24 px does not.
# Benchmark evaluations are 640x480 and up, so this only guards degenerate
# resolutions (unit fixtures, smoke episodes), where lpips is reported as null
# via the existing empty-metric path rather than crashing the whole eval.
_LPIPS_MIN_SIDE = 32


def _load_lpips_model(device: str):
    """Load the pinned AlexNet LPIPS model on ``device``."""

    import lpips

    return lpips.LPIPS(net="alex").eval().to(device)


def run_retrain_eval(
    episode_dir: Path,
    surface_samples_path: Path,
    config: Optional[RetrainConfig] = None,
    gavis_repo: str = str(Path.home() / "Projects" / "gavis"),
    output_name: Optional[str] = None,
    backend_impl: Optional[ReconstructionBackend] = None,
    eval_set_dir: Optional[Path] = None,
    native_model_path: Optional[Path] = None,
    native_model_metadata: Optional[Dict[str, Any]] = None,
    model_to_world=None,
) -> Dict[str, Any]:
    """Run one named reconstruction backend and score its output.

    Held-out appearance is scored on the SHARED eval set when
    ``eval_set_dir`` is given (fixed poses reused across methods and
    difficulties; also writes the two-class ``eval_shared.json`` summary at
    full model fidelity). Without it, legacy episode-local
    ``transforms_eval.json`` views are used — kept only so archived pre-shared
    episodes stay evaluable.
    """

    config = config or RetrainConfig()
    native_record = None
    primitive_model = _GAUSSIAN_3D
    if native_model_path is not None or native_model_metadata is not None:
        from activebench.configuration import file_digest
        if (config.backend != 'native' or native_model_path is None
                or not isinstance(native_model_metadata, dict)):
            raise ValueError('external native model requires backend=native, path and metadata')
        native_model_path = Path(native_model_path)
        native_record = dict(native_model_metadata)
        # A model trained after the acquisition is scored only when it is declared as a post-deadline refinement
        # (never an online result): the caller labels its output accordingly (native_final.evaluate_refined).
        refinement = native_record.get('post_deadline_refinement')
        declared_refinement = (native_record.get('additional_training') is True and isinstance(refinement, dict)
                               and refinement.get('post_deadline') is True and refinement.get('online_credit') is False)
        if (native_record.get('kind') != 'gaussians'
                or native_record.get('source') != 'method_native'
                or not (native_record.get('additional_training') is False or declared_refinement)
                or file_digest(native_model_path) != native_record.get('sha256')):
            raise ValueError('external native Gaussian model is missing, changed or invalid')
        frame = native_record.get('coordinate_frame')
        if frame == 'native_estimated_world_no_GT_orientation':
            if model_to_world is None:
                raise ValueError('estimated-gauge native model requires evaluator-only rigid alignment')
        elif frame != 'benchmark_world_y_up_meters' or model_to_world is not None:
            raise ValueError('native coordinate frame/alignment conflict')
    elif model_to_world is not None:
        raise ValueError('evaluation alignment requires an explicit unchanged native model')
    if config.backend == "native":
        from activebench.native import validate_native
        from activebench.configuration import write_json
        native_dir = reconstruction_artifacts(Path(episode_dir), config.run_name or "native").root
        if native_record is None:
            native_record = validate_native(native_dir)
        config = replace(config, eval_only=True, train_iterations=0)
        if native_record['kind'] == 'points':
            with np.load(native_dir / native_record['artifact']) as data:
                points = data['points']
            with np.load(surface_samples_path) as data:
                geometry = geometry_metrics(points, data['points'], data['normals'])
            result = {'episode_dir': str(episode_dir), 'config': {'backend': 'native',
                'run_name': config.run_name or 'native', 'train_iterations': 0,
                'backend_metadata': native_record}, 'geometry': geometry,
                'appearance_per_stratum': {'all': {k: None for k in ('psnr', 'ssim', 'lpips', 'depth_mae')}},
                'appearance_unavailable_reason': 'native method supplies a surface point cloud, not a radiance model',
                'num_reconstruction_points': len(points)}
            write_json(native_dir / 'eval.json', result)
            return result
        if native_record['kind'] != 'gaussians':
            raise ValueError('unsupported native reconstruction artifact')
        primitive_model = _native_primitive_model(episode_dir, native_record)

    import torch
    from PIL import Image

    from activebench.eval.dataset import training_transforms_path

    episode_dir = Path(episode_dir)
    config = config or RetrainConfig()
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    # Validate the package and pretrained weights before an expensive protocol
    # fit. Keep the probe on CPU so it does not consume reconstruction VRAM.
    lpips_model = None
    lpips_error = None
    if config.require_lpips:
        try:
            lpips_model = _load_lpips_model("cpu")
        except Exception as exc:
            lpips_error = "%s: %s" % (type(exc).__name__, exc)
            raise RuntimeError(
                "LPIPS is required for this evaluation but could not be initialized: %s"
                % lpips_error
            ) from exc

    def load_split(name):
        payload = json.loads((episode_dir / name).read_text())
        return payload

    train_transforms = training_transforms_path(episode_dir)
    train_payload = json.loads(train_transforms.read_text())
    if eval_set_dir is not None:
        eval_root = Path(eval_set_dir)
        eval_payload = json.loads(
            (eval_root / "transforms_eval_shared.json").read_text()
        )
    else:
        eval_root = episode_dir
        eval_payload = load_split("transforms_eval.json")
    if not config.eval_only and len(train_payload["frames"]) < 3:
        raise ValueError(
            "episode has only %d captured frames; the standardized retrain "
            "needs at least 3 (degenerate/aborted episode)" % len(train_payload["frames"])
        )
    w, h = int(train_payload["w"]), int(train_payload["h"])
    train_camera = ReconstructionCamera(
        width=w,
        height=h,
        fx=float(train_payload["fl_x"]),
        fy=float(train_payload["fl_y"]),
        cx=float(train_payload.get("cx", w / 2.0)),
        cy=float(train_payload.get("cy", h / 2.0)),
    )
    eval_camera = _camera_from_payload(eval_payload, train_camera)
    evaluation_resolutions = []
    for width, height in ((eval_camera.width, eval_camera.height),) + tuple(
        config.evaluation_resolutions
    ):
        width, height = int(width), int(height)
        if width > eval_camera.width or height > eval_camera.height:
            raise ValueError(
                "evaluation resolution %dx%d exceeds canonical eval set %dx%d"
                % (width, height, eval_camera.width, eval_camera.height)
            )
        if (width, height) not in evaluation_resolutions:
            evaluation_resolutions.append((width, height))

    gl_cv = np.diag([1.0, -1.0, -1.0, 1.0])
    samples = np.load(surface_samples_path)
    gt_points = samples["points"].astype(np.float64)
    gt_normals = samples["normals"].astype(np.float64)
    run_name = config.run_name or config.backend
    artifacts = reconstruction_artifacts(episode_dir, run_name)

    if config.eval_only:
        # Reload the saved model; the (possibly large) training images are
        # never touched and training-time provenance is preserved below.
        saved_model_path = Path(native_model_path) if native_model_path is not None else artifacts.gaussians_path
        if not saved_model_path.exists():
            raise FileNotFoundError(
                "eval_only needs an existing %s" % artifacts.gaussians_path
            )
        reconstruction = NpzGaussianReconstruction(
                saved_model_path, force_legacy_dc=config.force_legacy_dc,
                primitive_model=primitive_model,
            )
        if model_to_world is not None:
            reconstruction = EvaluationAlignedGaussian(reconstruction, model_to_world)
        backend = None
        resource_usage = None
    else:
        # Build the backend first so we know whether it streams frames from
        # disk (i3dgs) and can skip materializing the whole frame set in RAM.
        backend = backend_impl or create_reconstruction_backend(
            config.backend, gavis_repo=gavis_repo, work_dir=artifacts.root / "backend"
        )
        dataset = load_training_dataset(
            episode_dir, train_payload, train_camera, gt_points, backend, config)
        isolated_solver = bool(getattr(backend, 'requires_imu', False))
        if not isolated_solver and torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        train_started = time.perf_counter()
        reconstruction = backend.reconstruct(
            dataset,
            iterations=config.train_iterations,
            seed=config.seed,
            options=dict(config.backend_options),
        )
        if not isolated_solver and torch.cuda.is_available():
            torch.cuda.synchronize()
        train_wall_time = time.perf_counter() - train_started
        # Gauge fixing is evaluator work, after fitting and outside the model
        # input boundary. Metric VIO backends must not fit a scale to truth.
        if hasattr(reconstruction, "align_for_evaluation"):
            reconstruction.align_for_evaluation([
                np.asarray(f["transform_matrix"], dtype=np.float64) @ gl_cv
                for f in train_payload["frames"]])
        resource_usage = {
            "train_wall_time_s": train_wall_time,
            "peak_cuda_allocated_bytes": (
                int(torch.cuda.max_memory_allocated()) if not isolated_solver and torch.cuda.is_available() else None
            ),
            "peak_cuda_reserved_bytes": (
                int(torch.cuda.max_memory_reserved()) if not isolated_solver and torch.cuda.is_available() else None
            ),
        }
        resource_usage.update(getattr(reconstruction, "resource_usage", {}))
    artifacts.root.mkdir(parents=True, exist_ok=True)

    # Move the preflighted model to CUDA, or try an optional late load for
    # legacy ad-hoc evaluations.
    try:
        if lpips_model is None:
            lpips_model = _load_lpips_model("cuda")
        else:
            lpips_model = lpips_model.cuda()
    except Exception as exc:
        lpips_error = "%s: %s" % (type(exc).__name__, exc)
        lpips_model = None
        if config.require_lpips:
            raise RuntimeError(
                "LPIPS is required for this evaluation but could not be initialized: %s"
                % lpips_error
            ) from exc

    # Export the model BEFORE scoring, then score the exported artifact rather
    # than the in-memory one. The artifact is what ships (viewer, PLY, RAD) and
    # what anyone re-scoring the run will load, so making it the thing measured
    # keeps a single number per cell instead of a train-time score that a reload
    # cannot reproduce. See ``export_gaussian_artifacts``.
    exported = None
    # The backend's own provenance must survive the swap below: the reloaded
    # artifact only knows it is an npz, not which backend or settings made it.
    backend_metadata = reconstruction.metadata
    if config.save_renders and not config.eval_only:
        exported = export_gaussian_artifacts(reconstruction, artifacts, config)
        # Only re-score through the export when the backend says a flat gsplat
        # re-render reproduces its own renderer. i3dgs renders a hierarchical
        # LOD cut and the feed-forward backends bring their own rasterizers, so
        # for them the export is a viewer artifact, not the measured model --
        # and their envs need not even have gsplat installed.
        if getattr(reconstruction, "scores_from_export", False):
            reconstruction = NpzGaussianReconstruction(
                artifacts.gaussians_path, force_legacy_dc=config.force_legacy_dc,
                primitive_model=getattr(reconstruction, "primitive_model", _GAUSSIAN_3D),
            )
        else:
            exported["scored_from_export"] = False

    renders_dir = artifacts.renders_dir
    if config.save_renders:
        renders_dir.mkdir(parents=True, exist_ok=True)

    metric_stores: Dict[str, Dict[str, Dict[str, list]]] = {
        "%dx%d" % resolution: {} for resolution in evaluation_resolutions
    }
    canonical_key = "%dx%d" % (eval_camera.width, eval_camera.height)
    view_records: list = []
    for index, frame in enumerate(eval_payload["frames"]):
        stratum = frame.get("stratum", "unstratified")
        gt_rgb = np.asarray(Image.open(eval_root / frame["file_path"]))[..., :3].astype(np.float32) / 255.0
        gt_depth = np.load(eval_root / frame["depth_path"]).astype(np.float32)
        c2w_cv = np.asarray(frame["transform_matrix"], dtype=np.float64) @ gl_cv
        rendered = reconstruction.render(c2w_cv, camera=eval_camera)
        pred = np.clip(rendered.rgb, 0.0, 1.0)
        pred_depth = rendered.depth
        if pred.shape != gt_rgb.shape:
            raise ValueError(
                "render shape %s does not match eval GT %s"
                % (pred.shape, gt_rgb.shape)
            )

        view_psnr = view_ssim = view_lpips = None
        for width, height in evaluation_resolutions:
            key = "%dx%d" % (width, height)
            pred_scaled = _resize_rgb(pred, width, height)
            gt_scaled = _resize_rgb(gt_rgb, width, height)
            entry = metric_stores[key].setdefault(
                stratum,
                {
                    "psnr": [], "ssim": [], "lpips": [], "depth_mae": [],
                    # Geometry measured on a FIXED pixel set. ``depth_mae``
                    # above only averages pixels the reconstruction rendered,
                    # which silently drops its worst failures.
                    "render_coverage": [], "depth_mae_fixed": [],
                    "depth_p50_fixed": [], "depth_mae_zerofill": [],
                },
            )
            score = psnr(pred_scaled, gt_scaled)
            entry["psnr"].append(score)
            with torch.no_grad():
                structure = _torch_ssim(pred_scaled, gt_scaled)
                entry["ssim"].append(structure)
                perceptual = None
                if lpips_model is not None and min(width, height) >= _LPIPS_MIN_SIDE:
                    perceptual = float(
                        lpips_model(
                            torch.from_numpy(pred_scaled).permute(2, 0, 1)[None].cuda() * 2 - 1,
                            torch.from_numpy(gt_scaled).permute(2, 0, 1)[None].cuda() * 2 - 1,
                        )
                    )
                    entry["lpips"].append(perceptual)
            if key == canonical_key:
                view_psnr, view_ssim, view_lpips = score, structure, perceptual
        assert view_psnr is not None
        record = {
            "index": index,
            "stratum": stratum,
            "psnr": round(view_psnr, 3),
            # SSIM / LPIPS of the same view (LPIPS null when its model is unavailable): the class summary below
            # averages them per occlusion class beside the PSNR.
            "ssim": round(float(view_ssim), 4),
            "lpips": None if view_lpips is None else round(view_lpips, 4),
            "occlusion": frame.get("occlusion", {}),
        }
        view_records.append(record)
        if pred_depth is not None:
            valid = (np.isfinite(gt_depth) & (gt_depth > 0.0) & (gt_depth < config.max_depth)
                     & np.isfinite(pred_depth) & (pred_depth > 0.0))
            view_depth_mae = (
                float(np.abs(pred_depth[valid] - gt_depth[valid]).mean())
                if valid.any()
                else float("nan")
            )
            metric_stores[canonical_key][stratum]["depth_mae"].append(view_depth_mae)

            # Geometry on a FIXED pixel set: every pixel with valid GT depth,
            # whether or not the reconstruction rendered there. ``depth_mae``
            # above averages only rendered pixels, so a model that produces no
            # geometry is not penalised -- those pixels simply leave the average,
            # and the number of views scored then varies with quality (5 to 10
            # of 10 across one root).
            gt_valid = np.isfinite(gt_depth) & (gt_depth > 0.0) & (gt_depth < config.max_depth)
            if gt_valid.any():
                metrics = fixed_depth_metrics(pred_depth, gt_depth, config.max_depth)
                store = metric_stores[canonical_key][stratum]
                for name, value in metrics.items():
                    store[name].append(value)
                    record[name] = round(value, 4)
            # Record depth per view, not only in the aggregate. Whether a metric
            # is outlier-driven cannot be judged from a mean, and the aggregate
            # already hid one defect this way: an escaping view contributes the
            # psnr() 99.0 sentinel but is *silently dropped* from depth_mae
            # (no valid pixels -> NaN -> nanmean), so the two metrics disagree
            # about which views they even measure.
            record["depth_mae"] = (
                None if np.isnan(view_depth_mae) else round(view_depth_mae, 4)
            )
            record["depth_valid_fraction"] = round(float(valid.mean()), 4)
        if config.save_renders:
            side = np.concatenate([pred, gt_rgb], axis=1)
            Image.fromarray((side * 255).astype(np.uint8)).save(
                renders_dir / ("%s_%03d_pred_vs_gt.png" % (stratum, index))
            )

    appearance_by_resolution = {
        key: _aggregate_appearance(store) for key, store in metric_stores.items()
    }
    appearance = appearance_by_resolution[canonical_key]

    # Geometry is a function of (model, GT samples) alone -- no camera enters
    # it -- so re-scoring one model against a different eval set recomputes an
    # identical number. That recompute is two KD-trees over millions of points
    # and dominates an eval-only run (measured: 180 s against 6 s of rendering),
    # so a re-score may inherit it from the eval it replaces.
    splats = reconstruction.gaussian_splats()
    geometry = None
    if config.eval_only and config.reuse_geometry:
        prior_path = episode_dir / output_name if output_name else artifacts.eval_path
        if prior_path.exists():
            prior_geometry = json.loads(prior_path.read_text()).get("geometry")
            if prior_geometry:
                geometry = dict(prior_geometry)
                geometry["reused_from"] = str(prior_path)
    if geometry is None:
        keep = splats.opacities > config.opacity_threshold
        recon_points = splats.centers[keep]
        geometry = geometry_metrics(recon_points, gt_points, gt_normals)

    result = {
        "episode_dir": str(episode_dir),
        "train_transforms": train_transforms.name,
        "config": {
            "backend": config.backend,
            "run_name": run_name,
            "train_iterations": config.train_iterations,
            "use_masks": config.use_masks,
            "opacity_threshold": config.opacity_threshold,
            "seed": config.seed,
            "require_lpips": config.require_lpips,
            "lpips_available": lpips_model is not None,
            "lpips_error": lpips_error,
            "evaluation_resolutions": [list(value) for value in evaluation_resolutions],
            "backend_metadata": backend_metadata,
        },
        "num_train_views": len(train_payload["frames"]),
        "num_gaussians": int(len(splats.centers)),
        # What was actually scored: with save_renders the exported artifact is
        # reloaded and measured, so these numbers are reproducible from the npz.
        "scored_artifact": exported,
        "train_resolution": [w, h],
        "eval_resolution": [eval_camera.width, eval_camera.height],
        "resource_usage": resource_usage,
        "appearance_per_stratum": appearance,
        "appearance_by_resolution": appearance_by_resolution,
        "geometry": geometry,
    }
    if config.eval_only:
        # Preserve training-time provenance from the eval this one replaces;
        # only the scoring context (eval set, resolutions, metrics) is new.
        result_path_existing = episode_dir / output_name if output_name else artifacts.eval_path
        prior = (
            json.loads(result_path_existing.read_text())
            if result_path_existing.exists() else {}
        )
        for key in ("resource_usage", "num_gaussians", "train_resolution"):
            if key in prior:
                result[key] = prior[key]
        prior_metadata = (prior.get("config") or {}).get("backend_metadata")
        if prior_metadata:
            result["config"]["backend_metadata"] = prior_metadata
        result["eval_mode"] = {
            "reloaded_npz": True,
            "loaded_gaussians": reconstruction.num_loaded,
            "renderer": reconstruction.metadata["renderer"],
        }
        if result_path_existing.exists():
            backup = result_path_existing.with_suffix(".json.bak")
            if not backup.exists():
                backup.write_text(result_path_existing.read_text())
    if native_record is not None:
        result['config']['backend_metadata'] = {**backend_metadata, **native_record,
            'primitive_model': primitive_model,
            'evaluation_renderer': reconstruction.metadata['renderer']}
        result['num_train_views'] = native_record.get('num_training_views')
        result['scored_artifact'] = {'path': str(saved_model_path),
            'sha256': native_record['sha256'], 'source': 'method_native', 'visibility_cutoff': None}
    if eval_set_dir is not None:
        label_keys = sorted({key for view in view_records for key in view["occlusion"]})
        class_psnr: Dict[str, Dict[str, Any]] = {}
        for key in label_keys:
            groups: Dict[str, list] = {}
            for view in view_records:
                label = view["occlusion"].get(key, {}).get("class")
                if label:
                    groups.setdefault(label, []).append(view)
            class_psnr[key] = {}
            for label, members in sorted(groups.items()):
                # psnr and n as before; ssim / lpips of the same views (lpips null unless every view has it)
                perceptual = [view["lpips"] for view in members]
                class_psnr[key][label] = {
                    "psnr": round(float(np.mean([view["psnr"] for view in members])), 3),
                    "n": len(members),
                    "ssim": round(float(np.mean([view["ssim"] for view in members])), 4),
                    "lpips": (None if any(value is None for value in perceptual)
                              else round(float(np.mean(perceptual)), 4)),
                }
        parts = episode_dir.parent.name.rsplit("__", 2)
        (artifacts.root / "eval_shared.json").write_text(json.dumps({
            "episode_dir": str(episode_dir),
            "difficulty": parts[1] if len(parts) == 3 else "-",
            "shared_set": str(eval_set_dir),
            "renderer": (
                "%s full model" % backend.name if backend is not None
                else reconstruction.metadata["renderer"]
            ),
            "color_model": "full",
            "views": view_records,
            "class_psnr": class_psnr,
        }, indent=2))
        result["eval_set"] = str(eval_set_dir)

    result_path = episode_dir / output_name if output_name else artifacts.eval_path
    result_path.write_text(json.dumps(result, indent=2))
    return result
