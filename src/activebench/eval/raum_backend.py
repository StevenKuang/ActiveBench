"""RGB+IMU native estimator adapter with an isolated solver and evaluator-only SE(3).

Run the evaluator in bencheval; reconstruct.py runs in the existing raum-native
environment. Only RGB, intrinsics, timestamps and IMU enter that process.
Native output and logs are retained under the named reconstruction run.
"""

from dataclasses import dataclass, replace
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import ClassVar, Optional

import numpy as np
import yaml

from activebench.eval.reconstruction import GaussianSplats, ReconstructionCamera
from activebench.runtime import conda_python, external_repo


def select_bracketed_training_frames(dataset):
    """Declare the v2 sensor-latency tail instead of inventing future IMU.

    Only the explicitly delayed recipe permits this selection. A gap larger
    than its two-grid-step causal tail still fails. The original source indices
    are retained for evaluator-only trajectory alignment after reconstruction.
    """
    metadata = dataset.imu_metadata or {}
    if metadata.get("config", {}).get("synthesis") != "causal_delayed_centered_v2":
        return dataset, None
    if any(value is not None for value in (dataset.poses_c2w_cv, dataset.depths,
            dataset.depth_paths, dataset.alpha_masks, dataset.aabb)):
        raise ValueError("native estimator accepts RGB+IMU only; withhold GT poses, depth, masks and bounds")
    if dataset.timestamps is None or dataset.imu_path is None:
        raise ValueError("delayed causal frame selection requires timestamped RGB and IMU")
    rows = np.loadtxt(dataset.imu_path, delimiter=",", ndmin=2)
    if (rows.shape[1] != 7 or len(rows) < 3 or not np.isfinite(rows).all()
            or np.any(np.diff(rows[:, 0]) <= 0)):
        raise ValueError("delayed causal frame selection requires valid ordered IMU rows")
    frequency = float(metadata["config"]["frequency"])
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("invalid delayed IMU frequency")
    times = np.asarray(dataset.timestamps, dtype=np.float64)
    if times[0] < rows[0, 0] or times[-1] - rows[-1, 0] > 2 / frequency + 1e-8:
        raise ValueError("RGB coverage gap exceeds the declared delayed causal IMU tail")
    indices = np.flatnonzero(times <= rows[-1, 0]).tolist()
    dropped = np.flatnonzero(times > rows[-1, 0]).tolist()
    report = {"policy": "causal_delayed_centered_v2_saved_IMU_bracketed_RGB",
              "source_frame_count": len(times), "retained_source_indices": indices,
              "source_imu_interval_s": [float(rows[0, 0]), float(rows[-1, 0])],
              "sample_latency_s": 1 / frequency,
              "omitted": [{"source_index": i, "time_s": float(times[i]),
                           "image_path": str(dataset.image_paths[i]) if dataset.image_paths is not None else None,
                           "reason": "not bracketed by saved causal IMU; no post-deadline tail synthesis"}
                          for i in dropped]}
    if not dropped:
        return dataset, report
    from activebench.eval.dataset import LazyFrames
    return replace(dataset,
        images=LazyFrames(indices, dataset.images.__getitem__),
        image_paths=[dataset.image_paths[i] for i in indices] if dataset.image_paths is not None else None,
        timestamps=times[indices]), report


def _dense_rgb_times(dataset):
    times = np.asarray(dataset.timestamps, dtype=np.float64)
    if (times.ndim != 1 or len(times) < 12 or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0) or np.max(np.diff(times)) > 0.25 + 1e-8
            or len(dataset.images) != len(times)):
        raise ValueError("native estimator needs >=12 dense RGB frames (maximum gap 0.25 s); record at 10 Hz")
    return times


def select_training_frames(dataset, rgb_support_policy="none"):
    """Apply the explicitly named common input recipe without changing raw data."""
    if rgb_support_policy == "none":
        return select_bracketed_training_frames(dataset)
    if rgb_support_policy != "exclude_exact_zero_v1":
        raise ValueError("unknown RGB support policy")
    if any(value is not None for value in (dataset.poses_c2w_cv, dataset.depths,
            dataset.depth_paths, dataset.alpha_masks, dataset.aabb)):
        raise ValueError("native estimator accepts RGB+IMU only; withhold GT poses, depth, masks and bounds")
    started = time.perf_counter()
    times = _dense_rgb_times(dataset)  # Validate cadence before creating any gaps.
    if dataset.image_paths is None or len(dataset.image_paths) != len(times):
        raise ValueError("exact-zero selection requires original persisted RGB paths")
    _, tail = select_bracketed_training_frames(dataset)
    reasons = {row["source_index"]: [row["reason"]] for row in tail["omitted"]} if tail else {}
    tail_indices = set(reasons)
    zero_indices, image_hashes = set(), {}
    from PIL import Image
    for index, path in enumerate(dataset.image_paths):
        encoded = Path(path).read_bytes()
        image_hashes[index] = hashlib.sha256(encoded).hexdigest()
        with Image.open(io.BytesIO(encoded)) as image:
            pixels = np.asarray(image.convert("RGB"))
        if pixels.shape != (dataset.height, dataset.width, 3):
            raise ValueError("RGB dimensions differ from declared calibration")
        if not np.any(pixels):
            zero_indices.add(index)
            reasons.setdefault(index, []).append("exact_zero_uint8_RGB")
    indices = [i for i in range(len(times)) if i not in reasons]
    eligible = [dict(source_index=i, time_s=float(times[i]), image_path=str(dataset.image_paths[i]),
                     image_sha256=image_hashes[i]) for i in indices]
    report = dict(policy="common_offline_rgb_selection_v2", rgb_support_policy=rgb_support_policy,
        source_frame_count=len(times), source_timestamps_s=times.tolist(),
        retained_source_indices=indices, supported_frame_count=len(indices),
        original_max_rgb_gap_s=float(np.max(np.diff(times))),
        selected_max_rgb_gap_s=float(np.max(np.diff(times[indices]))) if len(indices)>1 else None,
        source_imu_interval_s=tail["source_imu_interval_s"] if tail else None,
        partition_counts=dict(retained=len(indices), exact_zero_bracketed=len(zero_indices-tail_indices),
                              causal_tail=len(tail_indices)),
        raw_exact_zero_count=len(zero_indices), exact_zero_tail_overlap_count=len(zero_indices & tail_indices),
        eligible_input_list=eligible,
        eligible_input_list_sha256=hashlib.sha256(json.dumps(eligible, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        omitted=[dict(source_index=i, time_s=float(times[i]), image_path=str(dataset.image_paths[i]),
                      image_sha256=image_hashes[i], reasons=reasons[i]) for i in sorted(reasons)],
        selection_wall_s=time.perf_counter()-started,
        imu_selection="all original rows and bytes retained", gt_used_for_selection=False)
    report["selection_status"] = "ready" if len(indices) >= 12 else "insufficient_supported_input"
    if len(indices) < 12:
        return None, report  # Preserve the complete exclusion receipt before failure.
    from activebench.eval.dataset import LazyFrames
    selected = replace(dataset, images=LazyFrames(indices, dataset.images.__getitem__),
        image_paths=[dataset.image_paths[i] for i in indices], timestamps=times[indices])
    return selected, report


def _validate_selected_rgb_times(dataset, frame_selection):
    """A large retained gap is legal only with a complete recorded exclusion map."""
    if not frame_selection or frame_selection.get("policy") != "common_offline_rgb_selection_v2":
        return _dense_rgb_times(dataset)
    report = frame_selection
    source = np.asarray(report["source_timestamps_s"], dtype=np.float64)
    indices = report["retained_source_indices"]
    if (source.ndim != 1 or len(source) < 12 or len(source) != report["source_frame_count"]
            or not np.isfinite(source).all() or np.any(np.diff(source) <= 0)
            or np.max(np.diff(source)) > .25 + 1e-8
            or indices != sorted(set(indices))
            or any(not isinstance(i, int) or i < 0 or i >= len(source) for i in indices)):
        raise ValueError("invalid original dense RGB selection inventory")
    omitted = report["omitted"]
    omitted_ids = [row["source_index"] for row in omitted]
    allowed = {"exact_zero_uint8_RGB", "not bracketed by saved causal IMU; no post-deadline tail synthesis"}
    if (len(set(omitted_ids)) != len(omitted_ids)
            or set(omitted_ids) != set(range(len(source)))-set(indices)
            or any(not row["reasons"] or not set(row["reasons"]) <= allowed for row in omitted)):
        raise ValueError("RGB selection has an unexplained gap")
    times = np.asarray(dataset.timestamps, dtype=np.float64)
    if len(times) < 12:
        raise ValueError("native estimator needs >=12 supported RGB frames after declared exclusions")
    if len(dataset.images) != len(times) or not np.array_equal(times, source[indices]):
        raise ValueError("selected RGB timestamps do not match original source indices")
    return times


def write_raum_inputs(dataset, directory, *, frame_selection=None):
    """Materialize the sensor-only boundary, failing before launching CUDA."""
    if any(value is not None for value in (
            dataset.poses_c2w_cv, dataset.depths, dataset.depth_paths,
            dataset.alpha_masks, dataset.aabb)):
        raise ValueError("native estimator accepts RGB+IMU only; withhold GT poses, depth, masks and bounds")
    if dataset.timestamps is None or dataset.imu_path is None or not dataset.imu_metadata:
        raise ValueError("native estimator needs timestamped RGB and recorded IMU")
    times = _validate_selected_rgb_times(dataset, frame_selection)
    meta = dataset.imu_metadata
    if (meta.get("time_unit") != "seconds" or meta.get("gyro_unit") != "rad/s"
            or meta.get("accel_unit") != "m/s^2"
            or meta.get("sensor_frame") != "camera_opencv"
            or not np.allclose(meta.get("T_camera_body"), np.eye(4))):
        raise ValueError("native estimator input requires seconds/SI and a colocated camera-CV IMU")
    imus = np.loadtxt(dataset.imu_path, delimiter=",", ndmin=2)
    if (imus.shape[1] != 7 or len(imus) < 3 or not np.isfinite(imus).all()
            or np.any(np.diff(imus[:, 0]) <= 0)):
        raise ValueError("IMU must have seven finite columns and strictly increasing times")
    if imus[0, 0] > times[0] + 1e-9 or imus[-1, 0] < times[-1] - 1e-9:
        raise ValueError("IMU must cover every RGB timestamp")
    frequency = float(meta["config"]["frequency"])
    if frequency <= 0 or np.max(np.diff(imus[:, 0])) > 1.5 / frequency:
        raise ValueError("IMU samples have gaps or disagree with configured frequency")
    directory = Path(directory)
    images = directory / "images"
    images.mkdir(parents=True, exist_ok=False)
    for index, stamp in enumerate(times):
        source = Path(dataset.image_paths[index]).resolve() if dataset.image_paths is not None else None
        target = images / ("%.9f%s" % (stamp, source.suffix if source else ".png"))
        if source is not None:
            if not source.is_file():
                raise FileNotFoundError(source)
            target.symlink_to(source)
        else:
            from PIL import Image
            Image.fromarray((np.clip(dataset.images[index], 0, 1) * 255).astype(np.uint8)).save(target)
    shutil.copyfile(dataset.imu_path, directory / "imu.csv")
    camera = ReconstructionCamera.from_dataset(dataset)
    np.savetxt(directory / "calib.txt", [[camera.fx, camera.fy, camera.cx, camera.cy]], fmt="%.12g")
    return imus


def align_metric_trajectory(estimated, reference):
    """Fix the first-camera gauge; never fit a scale or warp a trajectory."""
    estimated, reference = np.asarray(estimated), np.asarray(reference)
    if (estimated.shape != reference.shape or estimated.ndim != 3
            or estimated.shape[1:] != (4, 4) or len(estimated) == 0
            or not np.isfinite(estimated).all() or not np.isfinite(reference).all()):
        raise ValueError("alignment needs matching finite camera trajectories")
    transform = reference[0] @ np.linalg.inv(estimated[0])
    aligned = transform[None] @ estimated
    errors = np.linalg.norm(aligned[:, :3, 3] - reference[:, :3, 3], axis=1)
    return transform, {
        "method": "SE3_first_camera", "scale": 1.0, "evaluation_only": True,
        "translation_rmse_m": float(np.sqrt(np.mean(errors ** 2))),
        "translation_max_m": float(errors.max()), "num_poses": len(errors),
        "transform_native_to_world": transform.tolist(),
    }


class RaumNativeReconstruction:
    scores_from_export = True

    def __init__(self, native_dir, timestamps, metadata):
        from scipy.spatial.transform import Rotation

        self.native_dir = Path(native_dir)
        trajectory = np.loadtxt(self.native_dir / "trajectory.txt", ndmin=2)
        if (trajectory.shape != (len(timestamps), 8) or not np.isfinite(trajectory).all()
                or not np.allclose(trajectory[:, 0], timestamps, atol=1e-8, rtol=0)):
            raise ValueError("Estimator trajectory must match every input timestamp")
        self.poses = np.tile(np.eye(4), (len(trajectory), 1, 1))
        self.poses[:, :3, :3] = Rotation.from_quat(trajectory[:, 4:8]).as_matrix()
        self.poses[:, :3, 3] = trajectory[:, 1:4]
        with np.load(self.native_dir / "gaussians.npz") as data:
            self.arrays = {key: data[key].copy() for key in data.files}
        if int(self.arrays.get("sh_degree", 0)) != 0:
            raise ValueError("native estimator currently exports SH0; higher bands require SH rotation on alignment")
        if (not len(self.arrays["centers"])
                or not all(np.isfinite(value).all() for value in self.arrays.values())
                or np.any(self.arrays["scales"] <= 0)):
            raise ValueError("Estimator Gaussian export is empty or non-finite")
        self._metadata = metadata
        self._aligned = False
        self._renderer = None

    @property
    def metadata(self):
        return self._metadata

    @property
    def resource_usage(self):
        status = self._metadata["solver_status"]
        return {
            "peak_cuda_scope": "isolated_raum_worker",
            "peak_cuda_allocated_bytes": int(status["cuda_peak_allocated_gib"] * 1024 ** 3),
            "peak_cuda_reserved_bytes": int(status["cuda_peak_reserved_gib"] * 1024 ** 3),
            "solver_wall_time_s": status["elapsed_s"],
        }

    def align_for_evaluation(self, reference):
        from scipy.spatial.transform import Rotation

        if self._aligned:
            raise RuntimeError("Estimator reconstruction already aligned")
        selection = self._metadata.get("causal_frame_selection")
        if selection is not None:
            if len(reference) != selection["source_frame_count"]:
                raise ValueError("evaluator references must match the original RGB source inventory")
            reference = np.asarray(reference)[selection["retained_source_indices"]]
        transform, report = align_metric_trajectory(self.poses, reference)
        rotation = transform[:3, :3]
        self.arrays["centers"] = (self.arrays["centers"] @ rotation.T + transform[:3, 3]).astype(np.float32)
        quats = self.arrays["quats_wxyz"]
        quats = (Rotation.from_matrix(rotation) * Rotation.from_quat(quats[:, [1, 2, 3, 0]])).as_quat()
        self.arrays["quats_wxyz"] = quats[:, [3, 0, 1, 2]].astype(np.float32)
        self._metadata["alignment"] = report
        self.aligned_path = self.native_dir.parent / "aligned_gaussians.npz"
        np.savez_compressed(self.aligned_path, **self.arrays)
        (self.native_dir.parent / "alignment.json").write_text(json.dumps(report, indent=2) + "\n")
        self._aligned = True

    def gaussian_splats(self):
        if not self._aligned:
            raise RuntimeError("Align the Estimator map in the evaluator before scoring/export")
        return GaussianSplats(**self.arrays)

    def render(self, c2w_cv, camera=None):
        if not self._aligned:
            raise RuntimeError("Align the Estimator map in the evaluator before rendering")
        if self._renderer is None:
            from activebench.eval.retrain import NpzGaussianReconstruction
            self._renderer = NpzGaussianReconstruction(self.aligned_path)
        return self._renderer.render(c2w_cv, camera=camera)


@dataclass
class RaumNativeBackend:
    work_dir: Optional[Path] = None
    name: str = "raum-native"
    consumes_frame_paths: ClassVar[bool] = True
    requires_imu: ClassVar[bool] = True

    def reconstruct(self, dataset, *, iterations, seed, options):
        defaults = {
            "repo": os.environ.get("RAUM_NATIVE_REPO", external_repo("raum-native")),
            "python": conda_python("raum-native"), "config": "config/rpng_dynamic.yaml",
            "baseline": False, "buffer": 512, "timeout_s": 3600,
            "rgb_support_policy": "none",
            "native_manifest": None, "native_manifest_sha256": None,
        }
        unknown = sorted(set(options) - set(defaults))
        if unknown:
            raise ValueError("unknown backend options: " + ", ".join(unknown))
        params = {**defaults, **options}
        native_manifest = params['native_manifest']
        if native_manifest is None:
            if params['native_manifest_sha256'] is not None:
                raise ValueError('native_manifest_sha256 requires native_manifest')
        else:
            native_manifest = Path(native_manifest).expanduser().resolve(strict=True)
            if hashlib.sha256(native_manifest.read_bytes()).hexdigest() != params['native_manifest_sha256']:
                raise ValueError('native_manifest requires its exact frozen native_manifest_sha256')
        if params["rgb_support_policy"] not in ("none", "exclude_exact_zero_v1"):
            raise ValueError("unknown RGB support policy")
        if iterations < 0 or seed < 0 or seed >= 2 ** 32 or int(params["buffer"]) < 48:
            raise ValueError("require iterations >=0, uint32 seed and buffer >=48")
        if not np.isfinite(params["timeout_s"]) or params["timeout_s"] <= 0:
            raise ValueError("timeout_s must be finite and positive")
        if self.work_dir is None:
            raise ValueError("native estimator requires a persistent work_dir for sensor inputs and logs")
        repo = Path(params["repo"]).expanduser().resolve()
        python = Path(params["python"]).expanduser().absolute()
        base_config = (repo / params["config"]).resolve()
        for path in (repo / "reconstruct.py", python, base_config):
            if not path.is_file():
                raise FileNotFoundError(path)
        self.work_dir = Path(self.work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=self.work_dir))
        session, native = attempt / "input", attempt / "native"
        dataset, frame_selection = select_training_frames(dataset, params["rgb_support_policy"])
        if frame_selection is not None:
            (attempt / "causal_frame_selection.json").write_text(json.dumps(frame_selection, indent=2) + "\n")
        if dataset is None:
            raise ValueError("native estimator needs >=12 supported RGB frames after declared exclusions; inspect %s" % attempt)
        write_raum_inputs(dataset, session, frame_selection=frame_selection)
        noise = dataset.imu_metadata["config"]
        # Zero-noise synthesis still needs nonsingular solver covariances.
        imu_cfg = {key: max(float(noise[key]), 1e-8) for key in (
            "accelerometer_noise_density", "gyroscope_noise_density",
            "accelerometer_random_walk", "gyroscope_random_walk")}
        imu_cfg.update(frequency=noise["frequency"], imu_scale=1.0, imu_time_offset=0.0,
                       rgb_file_in_nanoseconds=False, imu_in_nanoseconds=False,
                       Tcb_np=np.eye(4).tolist(), init_bg=[0., 0., 0.], init_ba=[0., 0., 0.],
                       init_g=[0., 0., -9.81])
        cfg = {"inherit_from": str(base_config), "IMU": imu_cfg}
        config_path = attempt / "config.yaml"
        config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        cmd = [str(python), str(repo / "reconstruct.py"), "--session", str(session),
               "--config", str(config_path), "--output", str(native),
               "--final-iterations", str(iterations), "--seed", str(seed),
               "--buffer", str(params["buffer"]), "--skip-render-eval"]
        if params["baseline"]:
            cmd.append("--baseline")
        if native_manifest is not None:
            cmd = [str(python), str(Path(__file__).with_name('raum_worker.py').resolve()),
                '--native-manifest', str(native_manifest),
                '--manifest-sha256', params['native_manifest_sha256'], '--repo', str(repo),
                '--provenance', str(attempt/'native-runtime-provenance.json'), '--', *cmd[1:]]
        revision = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                  capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"],
                               capture_output=True, text=True, check=True).stdout.strip()
        from activebench.configuration import file_digest
        provenance = {"command": cmd, "repo_commit": revision, "repo_dirty": bool(dirty),
                      "entrypoint_sha256": file_digest(repo / "reconstruct.py"),
                      "input_imu": dataset.imu_metadata, "config": cfg,
                      "rgb_support_policy": params["rgb_support_policy"],
                      "causal_frame_selection": frame_selection}
        if native_manifest is not None:
            provenance['native_selection'] = dict(manifest=str(native_manifest),
                manifest_sha256=params['native_manifest_sha256'],
                runtime_provenance=str(attempt/'native-runtime-provenance.json'))
        (attempt / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        env.pop("PYTHONPATH", None)
        log_path = attempt / "solver.log"
        with log_path.open("w") as log:
            try:
                result = subprocess.run(cmd, cwd=repo, env=env, stdout=log,
                                        stderr=subprocess.STDOUT, timeout=params["timeout_s"])
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("native estimator timed out; inspect %s" % log_path) from exc
        if result.returncode:
            raise RuntimeError("native estimator failed (exit %d); inspect %s" % (result.returncode, log_path))
        status = json.loads((native / "status.json").read_text())
        if (status.get("status") != "completed" or not status.get("imu_initialized")
                or not status.get("solver_calls", {}).get("inertial_ba_steps")
                or not status.get("finite_states") or not status.get("finite_gaussians")):
            raise RuntimeError("native estimator did not produce a validated RGB+IMU map; inspect %s" % native)
        if not (native / "gaussians.npz").exists():
            raise RuntimeError("Update raum-native/reconstruct.py to include the generic Gaussian NPZ export")
        metadata = {"backend": self.name, "input_modalities": ["rgb", "imu"],
                    "gt_depth_input": False, "gt_pose_input": False, "gt_mask_input": False,
                    "imu_source": dataset.imu_metadata["source"], "final_iterations": iterations,
                    "seed": seed, "native_output": str(native), "solver_status": status,
                    "repo_commit": revision, "repo_dirty": bool(dirty),
                    "rgb_support_policy": params["rgb_support_policy"],
                    "causal_frame_selection": frame_selection,
                    "renderer": "gsplat from native estimator SH0 export; no exposure correction",
                    "timing": "offline reconstruction; not charged to acquisition clock"}
        if native_manifest is not None:
            metadata['native_selection'] = dict(provenance['native_selection'])
        with np.load(native / "states.npz") as states:
            metadata["processing_resolution_hw"] = states["image_size"].tolist()
        metadata["input_resolution_wh"] = [dataset.width, dataset.height]
        return RaumNativeReconstruction(native, dataset.timestamps, metadata)
