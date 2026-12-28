"""i3dgs backend (online incremental 3DGS, pose-free by default).

i3dgs (SIGGRAPH 2026, Meuleman et al., graphdeco-inria/i3dgs) reconstructs a
3D Gaussian scene incrementally with its own place-recognition matching, pose
estimation, cluster loop closure, and progressive Gaussian hierarchy — with no
input poses at all. It is the online peer of the ``anysplat``/``worldmirror``
feed-forward backends rather than of the posed ``gsplat`` upper bound, and is
mapped into the benchmark frame the same way: a trimmed Sim(3) between its
estimated keyframe poses and the GT poses of the same frames (Wahba on
rotations, centers for scale/shift).

Estimating poses is the deployment-realistic setting -- a SLAM solution is more
trustworthy than dead-reckoned inertial odometry -- so it is the default. The
benchmark's poses can still be supplied with ``use_gt_poses=True``, but read
that mode's limits first: they are an *initialization*, not a constraint.
``--use_colmap_poses`` substitutes them when a keyframe is built, and
``--lr_poses 0`` stops the Gaussian stage refining them, but ``local_ba()`` and
``close_loop()`` run regardless and re-estimate the map. Measured on a real
cell: the Sim(3) residual came back 0.23 m rather than the ~0 an actually-fixed
pose set would give. The adapter prints that check.

**Neither mode fixes the input-rate problem.** The supplied or estimated pose is
only reached after i3dgs's own incremental PnP accepts the frame, so a
rotationally undersampled stream sheds keyframes either way (1 Hz registers ~9
of 301; 1.67 Hz registered 362 of 502). Feed >=~1.67 Hz.

Because i3dgs renders through a *hierarchical* Gaussian representation with a
render-time level-of-detail cut, a flat external rasterizer would double-count
nodes; this adapter therefore renders held-out views with i3dgs's OWN rasterizer
(``SceneModel.render``), mapping each GT eval camera into i3dgs's native gauge
via the inverse Sim(3) — the native gauge is internally consistent with i3dgs's
rasterizer, so no splat-side SH rotation is needed for appearance.

Notes worth reporting alongside results:
- ``iterations`` is ignored: i3dgs owns its per-keyframe optimization schedule.
- i3dgs uses *monocular* depth internally and never consumes the benchmark's
  input depth; rendered depth is i3dgs's own inverse-depth rescaled by the
  Sim(3) scale, so treat depth metrics as a lower-confidence signal.
- The alignment residual is measurement noise this backend adds on top of
  reconstruction quality; it is recorded in the metadata.

Runs in the ``i3dgs`` env with the i3dgs repo on ``sys.path``.
"""

import math
import os
import random
import sys
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional, Tuple

import numpy as np

from activebench.eval.anysplat_backend import (
    _SH_C0,
    _quat_multiply_wxyz,
    _rotation_to_quat_wxyz,
    robust_pose_sim3,
)
from activebench.eval.reconstruction import (
    GaussianSplats,
    ReconstructionCamera,
    ReconstructionDataset,
    ReconstructionRender,
)


def _ensure_cupy_cuda_runtime() -> None:
    """Point cupy's NVRTC at this env's CUDA 12.x headers, not a system CUDA.

    i3dgs JIT-compiles cupy kernels (RANSAC / mini-BA / triangulation). By
    default cupy sets CUDA_PATH to ``/usr/local/cuda``, whose newer headers its
    bundled 12.x NVRTC cannot parse (``cuda_fp8.hpp`` syntax errors). Force
    CUDA_PATH to the conda-forge 12.x toolkit shipped in this env, and preload
    ``libnvrtc.so.12`` by full path so cupy's bare ``dlopen`` resolves it even
    when the process is launched via ``<env>/bin/python`` (no ``conda activate``
    to seed ``LD_LIBRARY_PATH``). Best-effort: silently skips if the layout
    differs, leaving the default behavior.
    """

    import ctypes
    import glob

    prefix = sys.prefix
    targets = os.path.join(prefix, "targets", "x86_64-linux")
    if os.path.isfile(os.path.join(targets, "include", "cuda_fp8.hpp")):
        os.environ["CUDA_PATH"] = targets
    for lib in glob.glob(
        os.path.join(prefix, "lib", "python*", "site-packages", "nvidia",
                     "cuda_nvrtc", "lib", "libnvrtc.so.12")
    ):
        try:
            ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass
        break


def _disable_xformers_flash_attention() -> None:
    """Force DINOv2 backbones onto vanilla / SDPA attention.

    i3dgs's depth and place-recognition backbones use DINOv2 layers that call
    ``xformers.ops.memory_efficient_attention`` whenever xformers imports. On
    Blackwell (sm_120, e.g. RTX 5090) xformers 0.0.31's bundled flash-attention
    kernel aborts with ``flash_fwd_launch_template.h: invalid argument``. These
    layers all fall back to a numerically equivalent ``q@k`` / SDPA path when
    the xformers import fails, so block it in-process (before i3dgs imports).
    ``XFORMERS_DISABLED`` is not honored by these particular layers, so blocking
    the module is the reliable lever. Must run before i3dgs is imported.
    """

    for name in ("xformers", "xformers.ops"):
        sys.modules.setdefault(name, None)


def _frame_name(index: int) -> str:
    """On-disk name for a training frame; the stem recovers the frame index."""

    return "%06d.png" % index


def _focal(fov: float, pixels: int) -> float:
    return pixels / (2.0 * math.tan(fov / 2.0))


# Sim(3) alignment residual above which a GT-pose run is not believable — the
# fit should only be absorbing align_colmap_poses' analytic normalization.
_GT_POSE_ALIGN_TOL_M = 0.01


def _write_colmap_poses(
    dataset: ReconstructionDataset, workdir: Path, names: List[str]
) -> Path:
    """Write the benchmark's GT poses as a COLMAP text model i3dgs can read.

    ``ImageDataset.load_colmap_data`` reads ``<source>/sparse/0`` via
    ``read_model_poses`` (``.bin`` preferred, else ``.txt``), takes a single
    PINHOLE camera, and builds each pose as ``Rt[:3,:3]=qvec2rotmat(qvec)``,
    ``Rt[:3,3]=tvec`` — i.e. COLMAP's world-to-camera in the OpenCV camera
    gauge, which is exactly ``inv(poses_c2w_cv)``. Images are matched by
    ``basename``, so the names written here must be the ones in ``images/``.

    Note the file layout is not free-form: ``read_images_text_poses``
    unconditionally consumes one line after every header (it skips COLMAP's
    POINTS2D line), so each header MUST be followed by a second line or the
    next header is swallowed.
    """

    sparse = workdir / "sparse" / "0"
    sparse.mkdir(parents=True, exist_ok=True)

    fx = _focal(dataset.fovx, dataset.width)
    fy = _focal(dataset.fovy, dataset.height)
    cx, cy = dataset.width / 2.0, dataset.height / 2.0
    (sparse / "cameras.txt").write_text(
        "# Camera list with one line of data per camera:\n"
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
        "1 PINHOLE %d %d %.10f %.10f %.10f %.10f\n"
        % (dataset.width, dataset.height, fx, fy, cx, cy)
    )

    lines = [
        "# Image list with two lines of data per image:\n",
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n",
        "#   POINTS2D[] as (X, Y, POINT3D_ID)\n",
    ]
    for index, name in enumerate(names):
        w2c = np.linalg.inv(np.asarray(dataset.poses_c2w_cv[index], dtype=np.float64))
        qw, qx, qy, qz = _rotation_to_quat_wxyz(w2c[:3, :3])
        tx, ty, tz = w2c[:3, 3]
        lines.append(
            "%d %.10f %.10f %.10f %.10f %.10f %.10f %.10f 1 %s\n"
            % (index + 1, qw, qx, qy, qz, tx, ty, tz, name)
        )
        lines.append("\n")  # the POINTS2D line the reader always consumes
    (sparse / "images.txt").write_text("".join(lines))

    # read_model_poses never parses the point cloud, but detect_model_format
    # refuses to recognize the directory as a text model unless points3D.txt is
    # present -- without it the read silently yields no poses and the dataset's
    # use_colmap_poses assertion fires instead.
    (sparse / "points3D.txt").write_text(
        "# 3D point list with one line of data per point:\n"
        "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
    )
    return sparse


def _run_flags(params: Dict[str, Any]) -> List[str]:
    """i3dgs command-line flags implied by the backend options.

    ``extra_args`` is appended by the caller AFTER these, so any flag here can
    be overridden (argparse keeps the last occurrence).

    Two couplings are deliberate:

    - GT poses are frozen with ``--lr_poses 0``. The Gaussian stage otherwise
      refines keyframe poses (``keyframe.py`` only registers ``rW2C``/``tW2C``
      as parameters when ``lr_poses > 0``), which would walk the given poses
      away from GT. ``--deterministic_poses`` also zeroes the LR but pays for
      torch's deterministic algorithms, so it is not used for this.
    - GT poses keep global BA off. ``global_ba()`` runs a real bundle
      adjustment over the keyframes and invalidates every cached ``Rt``, so it
      re-estimates the poses we just supplied — and it is the step that OOMs a
      32 GiB card at high keyframe counts. It exists to repair pose-free
      drift, which GT poses do not have.
    """

    flags: List[str] = []
    if params["use_gt_poses"]:
        flags += ["--use_colmap_poses", "--lr_poses", "0", "--num_global_ba_rounds", "0"]
    if params["finetune"]:
        # The tuned offline pass: it took
        # completeness 18/13/4 % -> 41/34/21 % and pruned floaters 2.2M -> 0.42M.
        flags += ["--num_iterations", "100", "--save_at_finetune_epoch", "50"]
        if not params["use_gt_poses"]:
            # Part of that same validated recipe, and only meaningful pose-free:
            # global BA is what corrects the drift the online pass accumulates,
            # and without it the held-out renders smear. It grows with the
            # keyframe count and has OOMed 32 GiB at ~1100 keyframes, so a very
            # dense stream may need it turned back off via extra_args.
            flags += ["--num_global_ba_rounds", "1"]
    return flags


def _write_inputs(
    dataset: ReconstructionDataset, workdir: Path, write_masks: bool
) -> List[str]:
    """Materialize the standardized frames as an i3dgs source directory.

    i3dgs reads ``<source>/images`` sorted by name and (optionally)
    ``<source>/masks`` as ``<stem>.png``. Frame ``i`` becomes
    ``images/000i.png`` so the stem maps back to the dataset index for Sim(3)
    pairing. Poses are written separately (see :func:`_write_colmap_poses`);
    without them i3dgs runs fully pose-free.

    Returns the written basenames in dataset order — the COLMAP model has to
    name the same files, and the suffix depends on what was symlinked.
    """

    from PIL import Image

    images_dir = workdir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    # Prefer symlinking the on-disk source frames (no decode/re-encode, no RAM):
    # the dataset's images may be a lazy sequence precisely so a high-rate stream
    # is never materialized. Fall back to writing the in-memory arrays.
    paths = getattr(dataset, "image_paths", None)
    names: List[str] = []
    for index in range(len(dataset.images)):
        if paths is not None:
            # ``training_dataset`` may retain an episode-relative image path.
            # The i3dgs source directory is a TemporaryDirectory elsewhere,
            # so a relative symlink would resolve against that directory and
            # become dangling before OpenCV sees it.  Pin every target to the
            # caller's current filesystem location instead.
            src = os.fspath(Path(paths[index]).resolve())
            suffix = os.path.splitext(src)[1] or ".png"
            name = "%06d%s" % (index, suffix)
            os.symlink(src, images_dir / name)
        else:
            array = (np.clip(np.asarray(dataset.images[index]), 0.0, 1.0) * 255.0).astype(np.uint8)
            name = _frame_name(index)
            Image.fromarray(array).save(images_dir / name)
        names.append(name)

    if write_masks and dataset.alpha_masks is not None:
        # i3dgs keeps keypoints where the mask is > 0 and multiplies the loss by
        # it; alpha_masks is 1.0 on clean pixels, 0.0 on distractors.
        masks_dir = workdir / "masks"
        masks_dir.mkdir(parents=True, exist_ok=True)
        for index in range(len(dataset.alpha_masks)):
            mask = (np.asarray(dataset.alpha_masks[index]) > 0.5).astype(np.uint8) * 255
            Image.fromarray(mask, mode="L").save(masks_dir / _frame_name(index))
    return names


def _build_i3dgs_args(repo: str, source: Path, model_out: Path, extra_args=()):
    """Parse i3dgs defaults for a headless, pose-free run.

    i3dgs's ``get_args`` reads ``sys.argv``; we swap in a controlled command
    line so every default (learning rates, hierarchy cadence, thresholds) comes
    from the upstream parser and only the run-specific paths are overridden.
    ``extra_args`` (from the backend option of the same name) is appended so
    quality/registration knobs -- e.g. ``--num_iterations``,
    ``--num_global_ba_rounds``, ``--save_at_finetune_epoch`` -- can be swept.
    """

    from args import get_args  # i3dgs/args.py, on sys.path

    saved_argv = sys.argv
    sys.argv = [
        "train.py",
        "-s", str(source),
        "-m", str(model_out),
        "--viewer_mode", "none",
        "--test_hold", "-1",  # never hold out frames; the benchmark owns eval
    ] + [str(a) for a in extra_args]
    try:
        return get_args()
    finally:
        sys.argv = saved_argv


class _I3DGSReconstruction:
    """A fitted i3dgs scene, rendered through i3dgs's own hierarchical rasterizer."""

    def __init__(self, scene_model, sim3, dataset, metadata,
                 kf_pred_c2w=None, kf_gt_c2w=None, local_align_k=0):
        self._scene_model = scene_model
        self._scale, self._rotation, self._translation = sim3
        self._dataset = dataset
        self._metadata = metadata
        # Registered keyframe pose pairs, kept so a held-out eval camera can be
        # aligned to GT LOCALLY (using its nearest keyframes) instead of by the
        # single global Sim(3) -- separating i3dgs's local reconstruction quality
        # from its global pose drift. local_align_k=0 keeps the global alignment.
        self._kf_pred_c2w = kf_pred_c2w
        self._kf_gt_c2w = kf_gt_c2w
        self._kf_gt_centers = None if kf_gt_c2w is None else kf_gt_c2w[:, :3, 3]
        self._local_align_k = int(local_align_k)

    @property
    def metadata(self) -> Dict[str, Any]:
        return dict(self._metadata)

    def _sim3_for(self, c2w_cv: np.ndarray):
        """Alignment (scale, R, t) to use for one eval camera.

        Global by default; with ``local_align_k`` > 0, a local Sim(3) fit from
        the k registered keyframes nearest this camera (by GT center), which
        forgives accumulated global drift.
        """

        if self._local_align_k <= 0 or self._kf_gt_centers is None:
            return self._scale, self._rotation, self._translation
        k = min(self._local_align_k, len(self._kf_gt_centers))
        if k < 3:
            return self._scale, self._rotation, self._translation
        center = np.asarray(c2w_cv, dtype=np.float64)[:3, 3]
        order = np.argsort(np.linalg.norm(self._kf_gt_centers - center, axis=1))[:k]
        scale, rotation, translation, _ = robust_pose_sim3(
            self._kf_pred_c2w[order], self._kf_gt_c2w[order]
        )
        return scale, rotation, translation

    def _to_native_extrinsic(self, c2w_cv: np.ndarray, sim3) -> np.ndarray:
        """Map a GT-world camera (OpenCV c2w) into i3dgs's native gauge."""

        scale, rotation, translation = sim3
        pose = np.asarray(c2w_cv, dtype=np.float64)
        native = np.eye(4)
        native[:3, :3] = rotation.T @ pose[:3, :3]
        native[:3, 3] = rotation.T @ (pose[:3, 3] - translation) / scale
        return native

    def render(
        self,
        c2w_cv: np.ndarray,
        camera: Optional[ReconstructionCamera] = None,
    ) -> ReconstructionRender:
        import torch

        camera = camera or ReconstructionCamera.from_dataset(self._dataset)
        sim3 = self._sim3_for(c2w_cv)
        native_c2w = self._to_native_extrinsic(c2w_cv, sim3)
        rt_native = np.linalg.inv(native_c2w)  # world -> camera (OpenCV)
        # i3dgs's rasterizer takes the transposed extrinsic (GLM column-major);
        # SceneModel.render reconstructs the camera center as
        # -(vm[:3, :3] @ vm[3, :3]), which is exactly the c2w translation.
        view_matrix = torch.from_numpy(np.ascontiguousarray(rt_native.T)).float().cuda()
        with torch.no_grad():
            render_pkg = self._scene_model.render(
                int(camera.width),
                int(camera.height),
                view_matrix,
                1.0,
                bg=torch.zeros(3, device="cuda"),
                fov_x=float(camera.fovx),
                fov_y=float(camera.fovy),
            )
        rgb = render_pkg["render"].clamp(0, 1).permute(1, 2, 0).contiguous().cpu().numpy()

        depth = None
        invdepth = render_pkg.get("invdepth")
        if invdepth is not None:
            inv = invdepth.detach()[0].float().cpu().numpy()
            depth = np.zeros_like(inv, dtype=np.float32)
            valid = inv > 1e-6
            # i3dgs depth lives in the native gauge; the Sim(3) scale restores meters.
            depth[valid] = (1.0 / inv[valid]) * float(sim3[0])
        return ReconstructionRender(rgb=rgb.astype(np.float32), depth=depth)

    def gaussian_splats(self) -> GaussianSplats:
        import torch

        sm = self._scene_model
        with torch.no_grad():
            centers = sm.xyz.detach().float().cpu().numpy()
            # SceneModel getters already return post-activation values: ``scaling``
            # is exp'd (linear), ``rotation`` is a normalized wxyz quaternion, and
            # ``opacity`` is sigmoid-activated in [0, 1] (do NOT sigmoid again).
            scales = sm.scaling.detach().float().cpu().numpy()
            quats = sm.rotation.detach().float().cpu().numpy()
            opacities = sm.opacity.detach().reshape(-1).float().cpu().numpy()
            f_dc = sm.f_dc.detach().reshape(len(centers), 3).float().cpu().numpy()

        # Drop degenerate Gaussians whose parameters blew up to NaN/Inf (seen at
        # high keyframe counts): they never render and would crash the downstream
        # geometry cKDTree ("data must be finite").
        finite = (
            np.isfinite(centers).all(axis=1)
            & np.isfinite(scales).all(axis=1)
            & np.isfinite(quats).all(axis=1)
            & np.isfinite(opacities)
            & np.isfinite(f_dc).all(axis=1)
        )
        if not finite.all():
            centers, scales = centers[finite], scales[finite]
            quats, opacities, f_dc = quats[finite], opacities[finite], f_dc[finite]

        norm = np.linalg.norm(quats, axis=-1, keepdims=True)
        quats = quats / np.clip(norm, 1e-8, None)
        world_quat = _rotation_to_quat_wxyz(self._rotation)
        quats_world = _quat_multiply_wxyz(np.broadcast_to(world_quat, quats.shape), quats)

        centers_world = centers @ (self._scale * self._rotation).T + self._translation
        return GaussianSplats(
            centers=centers_world.astype(np.float32),
            scales=(scales * self._scale).astype(np.float32),
            quats_wxyz=quats_world.astype(np.float32),
            opacities=opacities.astype(np.float32),
            colors=np.clip(f_dc * _SH_C0 + 0.5, 0.0, 1.0).astype(np.float32),
        )


@dataclass
class I3DGSBackend:
    """Online pose-free i3dgs reconstruction; Sim(3)-aligned to the benchmark frame."""

    repo_root: str = str(Path.home() / "Projects" / "i3dgs")
    name: str = "i3dgs"
    # i3dgs re-reads frames from disk itself, so retrain.py hands it a lazy,
    # path-backed dataset instead of materializing every frame in RAM.
    consumes_frame_paths: ClassVar[bool] = True

    def _estimated_pairs(
        self, scene_model, dataset: ReconstructionDataset
    ) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        """Match each registered keyframe's estimated pose to its GT pose.

        Returns ``(pred_c2w, gt_c2w, dataset_indices)`` over frames i3dgs
        actually registered (some inputs may be dropped by its shelf logic).
        """

        import torch

        pred_c2w, gt_c2w, indices = [], [], []
        with torch.no_grad():
            for keyframe in scene_model.keyframes:
                name = keyframe.info.get("name")
                if name is None:
                    continue
                try:
                    index = int(Path(name).stem)
                except ValueError:
                    continue
                if not 0 <= index < len(dataset.poses_c2w_cv):
                    continue
                rt = keyframe.get_Rt().detach().float().cpu().numpy()  # world -> cam
                pred_c2w.append(np.linalg.inv(rt))
                gt_c2w.append(np.asarray(dataset.poses_c2w_cv[index], dtype=np.float64))
                indices.append(index)
        if len(pred_c2w) < 3:
            raise RuntimeError(
                "i3dgs registered only %d keyframes; too few to align to GT. "
                "i3dgs is online and needs dense input (bootstrap wants 8 frames "
                "pairwise sharing >=400 matches) -- feed the 1 Hz observation "
                "stream, not sparse wide-baseline captures." % len(pred_c2w)
            )
        return np.stack(pred_c2w), np.stack(gt_c2w), indices

    def reconstruct(
        self,
        dataset: ReconstructionDataset,
        *,
        iterations: int,
        seed: int,
        options: Dict[str, Any],
    ) -> _I3DGSReconstruction:
        defaults = {
            "use_input_masks": False,
            "extra_args": [],
            "local_align_k": 0,
            # Pose-free is the default: estimating poses is the realistic
            # deployment path (a SLAM solution beats dead-reckoned IMU), and
            # supplying GT poses does not actually pin them anyway -- see
            # _run_flags. The tuned offline finetune stays on.
            "use_gt_poses": False,
            "finetune": True,
        }
        unknown = sorted(set(options) - set(defaults))
        if unknown:
            raise ValueError("unknown backend options: %s" % ", ".join(unknown))
        params = {**defaults, **options}
        params["use_gt_poses"] = bool(params["use_gt_poses"])
        params["finetune"] = bool(params["finetune"])
        # Option-implied flags first, caller's extra_args last so they win.
        extra_args = _run_flags(params) + list(params["extra_args"])

        repo = str(Path(self.repo_root).expanduser())
        if not Path(repo).is_dir():
            raise FileNotFoundError(
                "i3dgs repo not found at %s (run scripts/envs/setup_i3dgs.sh)" % repo
            )
        if repo not in sys.path:
            sys.path.insert(0, repo)

        # Both must run before i3dgs is imported: the CUDA_PATH fix before cupy
        # is first imported, the xformers block before the DINOv2 backbones load.
        _ensure_cupy_cuda_runtime()
        _disable_xformers_flash_attention()

        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        with tempfile.TemporaryDirectory(prefix="i3dgs_src_") as tmp:
            workdir = Path(tmp)
            source = workdir  # i3dgs reads <source>/images
            names = _write_inputs(dataset, workdir, bool(params["use_input_masks"]))
            if params["use_gt_poses"]:
                _write_colmap_poses(dataset, workdir, names)
            model_out = workdir / "model"

            # i3dgs's train.py entrypoint owns the full online loop; drive it
            # directly (no viewer, no fine-tuning) and keep the fitted model.
            from train import ReconstructionTask

            args = _build_i3dgs_args(repo, source, model_out, extra_args)
            if params["use_input_masks"] and dataset.alpha_masks is not None:
                args.masks_dir = "masks"

            task = ReconstructionTask(args)
            # i3dgs JIT-compiles CUDA from repo-relative paths (e.g.
            # "poses/ransac.cu") and loads submodule weights relatively, so it
            # must run with cwd at the repo root, as its own train.py assumes.
            # source/model_out are absolute (mkdtemp), so the chdir is safe.
            prev_cwd = os.getcwd()
            os.chdir(repo)
            try:
                task.initialize_modules()
                task.run_reconstruction()
            finally:
                os.chdir(prev_cwd)
            scene_model = task.scene_model

        pred_c2w, gt_c2w, indices = self._estimated_pairs(scene_model, dataset)
        scale, rotation, translation, inliers = robust_pose_sim3(pred_c2w, gt_c2w)
        aligned = pred_c2w[:, :3, 3] @ (scale * rotation).T + translation
        residuals = np.linalg.norm(aligned - gt_c2w[:, :3, 3], axis=1)
        residual = float(np.sqrt((residuals**2).mean()))
        inlier_rmse = float(np.sqrt((residuals[inliers] ** 2).mean()))

        # With frozen GT poses the only difference between i3dgs's gauge and
        # the benchmark's is ImageDataset.align_colmap_poses' analytic normalization (first
        # pose to identity, translations scaled by 0.1/mean baseline), which a
        # Sim(3) represents exactly — so the fit residual should be numerical
        # noise. Anything larger means the poses did not actually stick (e.g.
        # upstream started refining them again), which would silently turn this
        # back into a pose-free run.
        if params["use_gt_poses"] and residual > _GT_POSE_ALIGN_TOL_M:
            # print, not warnings.warn: i3dgs installs a warnings filter that
            # swallowed this the first time it fired, which is how a 0.23 m
            # residual went unreported.
            print(
                "[i3dgs] NOTE supplied GT poses did not stay fixed: Sim(3) "
                "residual %.4f m (> %.4f m). local_ba() and close_loop() are "
                "not gated by --use_colmap_poses, so the poses are an "
                "initialization, not a constraint."
                % (residual, _GT_POSE_ALIGN_TOL_M),
                flush=True,
            )

        metadata = {
            "backend": self.name,
            "renderer": "i3dgs diff-gaussian-rasterization (hierarchical LOD cut)",
            "implementation": "i3dgs online pose-free (graphdeco-inria/i3dgs)",
            "feed_forward": False,
            "pose_free": not params["use_gt_poses"],
            "gt_poses_supplied": params["use_gt_poses"],
            # GT poses are handed to i3dgs as a COLMAP model and frozen, but
            # its own tracking gate still decides which frames register: the
            # incremental PnP runs and can reject a frame BEFORE the supplied
            # pose is substituted, so a rotationally undersampled stream still
            # loses keyframes.
            "gt_poses_frozen": params["use_gt_poses"],
            "finetune": params["finetune"],
            "iterations_ignored": iterations,
            "input_masks_used": bool(params["use_input_masks"]),
            "input_depth_used": False,
            "depth_source": "i3dgs monocular inverse-depth, Sim(3)-rescaled",
            "frames_registered": len(indices),
            "frames_total": len(dataset.images),
            "alignment": "trimmed full-pose Sim(3) (Wahba rotations + center scale/shift)",
            "alignment_rmse_m": round(residual, 4),
            "alignment_inlier_rmse_m": round(inlier_rmse, 4),
            "alignment_inliers": int(inliers.sum()),
            "alignment_scale": round(float(scale), 5),
            "local_align_k": int(params["local_align_k"]),
            "sh_export": "SH0 colors only (viewer); appearance rendered natively",
        }
        return _I3DGSReconstruction(
            scene_model, (scale, rotation, translation), dataset, metadata,
            kf_pred_c2w=pred_c2w, kf_gt_c2w=gt_c2w,
            local_align_k=int(params["local_align_k"]),
        )
