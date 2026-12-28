"""Tier-1 metric: observation coverage of GT surfaces, binned by orientation.

A GT surface point counts as *observed* by a captured frame when it projects
into the image, passes a planar-depth visibility test against the frame's
stored depth map (which includes distractors, so distractor occlusion
correctly suppresses observations), lies within range, and is seen at a
non-grazing incidence angle. Results are stratified by surface-normal
elevation:

- ``up``:   n_y >  bin_cos   (floors, table tops)
- ``down``: n_y < -bin_cos   (ceilings, undersides of tables/shelves)
- ``side``: everything else  (walls, furniture sides)

Down-facing coverage is the discriminator for 5-DoF viewpoint control: a
ground-robot-like policy scores near zero on it regardless of visited area.
"""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from activebench.eval.dataset import training_transforms_path
from activebench.eval.surface_samples import SurfaceSamples, validate_reference
from activebench.eval.geometry import project_points_cv
from activebench.common.camera import CameraIntrinsics

_GL_CV_FLIP = np.diag([1.0, -1.0, -1.0, 1.0])


@dataclass
class CoverageParams:
    max_range: float = 6.0
    min_range: float = 0.2
    depth_tol_abs: float = 0.03
    depth_tol_rel: float = 0.02
    min_cos_incidence: float = 0.1
    well_observed_cos: float = 0.5
    bin_cos: float = 0.7


@dataclass
class FrameObservation:
    """One captured frame: benchmark-convention (OpenGL) c2w + planar depth."""

    c2w_gl: np.ndarray
    depth: np.ndarray


def coverage_from_frames(
    frames: Iterable[FrameObservation],
    points: np.ndarray,
    normals: np.ndarray,
    intrinsics: CameraIntrinsics,
    params: CoverageParams = CoverageParams(),
) -> Dict[str, Any]:
    """Compute best observation incidence per GT point over all frames."""

    points, normals = np.asarray(points), np.asarray(normals)
    validate_reference(points, normals)
    n_points = points.shape[0]
    best_cos = np.zeros(n_points, dtype=np.float64)
    observed = np.zeros(n_points, dtype=bool)

    num_frames = 0
    for frame in frames:
        num_frames += 1
        c2w_cv = np.asarray(frame.c2w_gl, dtype=np.float64) @ _GL_CV_FLIP
        u, v, z = project_points_cv(points, c2w_cv, intrinsics)
        h, w = frame.depth.shape
        valid = (
            (z > params.min_range)
            & (z < params.max_range)
            & (u >= 0)
            & (u < w)
            & (v >= 0)
            & (v < h)
        )
        idx = np.flatnonzero(valid)
        if idx.size == 0:
            continue
        depth_at = frame.depth[v[idx], u[idx]].astype(np.float64)
        tol = np.maximum(params.depth_tol_abs, params.depth_tol_rel * z[idx])
        visible = (depth_at > 0.0) & (np.abs(depth_at - z[idx]) < tol)
        idx = idx[visible]
        if idx.size == 0:
            continue
        to_cam = c2w_cv[:3, 3] - points[idx]
        to_cam /= np.maximum(np.linalg.norm(to_cam, axis=1, keepdims=True), 1e-12)
        cos_inc = (normals[idx] * to_cam).sum(axis=1)
        seen = cos_inc > params.min_cos_incidence
        idx = idx[seen]
        observed[idx] = True
        best_cos[idx] = np.maximum(best_cos[idx], cos_inc[seen])
    return _coverage_result(points, normals, observed, best_cos, num_frames, params)


def _coverage_result(points, normals, observed, best_cos, num_frames, params):
    n_y = normals[:, 1]
    bins = {
        "up": n_y > params.bin_cos,
        "down": n_y < -params.bin_cos,
        "side": np.abs(n_y) <= params.bin_cos,
    }
    result: Dict[str, Any] = {
        "schema_version": 2, "policy": "reference_surface_observation_coverage",
        "params": asdict(params), "num_frames": num_frames, "bins": {},
        "reference": reference_provenance(points),
        "visibility": {"depth": "recorded_episode_planar_depth_including_dynamic_occluders",
                       "dynamic_occlusion": "depth_inconsistent_reference_points_are_not_observed",
                       "aggregation": "union_over_frames_each_reference_point_counted_once"},
    }
    for name, mask in bins.items():
        count = int(mask.sum())
        obs = observed & mask
        well = obs & (best_cos > params.well_observed_cos)
        result["bins"][name] = {
            "num_points": count,
            "num_observed": int(obs.sum()),
            "observed_frac": float(obs.sum() / count) if count else 0.0,
            "well_observed_frac": float(well.sum() / count) if count else 0.0,
            "mean_best_cos_observed": float(best_cos[obs].mean()) if obs.any() else 0.0,
        }
    total = points.shape[0]
    result["overall"] = {
        "num_points": total,
        "num_observed": int(observed.sum()),
        "observed_frac": float(observed.sum() / total) if total else 0.0,
        "well_observed_frac": float(((best_cos > params.well_observed_cos)).sum() / total)
        if total
        else 0.0,
    }
    return result


def coverage_from_frames_gpu(
    frames: Iterable[FrameObservation],
    points: np.ndarray,
    normals: np.ndarray,
    intrinsics: CameraIntrinsics,
    params: CoverageParams = CoverageParams(),
    device: str = "cuda",
    prefetch: int = 8,
) -> Dict[str, Any]:
    """coverage_from_frames on a CUDA device, same float64 arithmetic and result.

    Projection, round-half-even pixel rounding, range/bounds/depth/incidence tests and the
    best-incidence union follow coverage_from_frames step by step in float64; depth frames are
    read on a background thread (``prefetch`` ahead) while the device works.
    """
    import queue
    import threading

    import torch

    points, normals = np.asarray(points), np.asarray(normals)
    validate_reference(points, normals)
    dev = torch.device(device)
    p = torch.as_tensor(points, device=dev).to(torch.float64)
    nrm = torch.as_tensor(normals, device=dev).to(torch.float64)
    best_cos = torch.zeros(len(p), dtype=torch.float64, device=dev)
    observed = torch.zeros(len(p), dtype=torch.bool, device=dev)
    flip = torch.as_tensor(_GL_CV_FLIP, dtype=torch.float64, device=dev)
    pending: "queue.Queue" = queue.Queue(maxsize=max(1, prefetch))
    failure = []

    def reader():
        try:
            for frame in frames:
                pending.put((np.asarray(frame.c2w_gl, dtype=np.float64), frame.depth))
        except BaseException as error:  # surfaced on the consumer side
            failure.append(error)
        finally:
            pending.put(None)

    threading.Thread(target=reader, daemon=True).start()
    num_frames = 0
    while True:
        item = pending.get()
        if item is None:
            break
        num_frames += 1
        c2w_np, depth_np = item
        c2w_cv = torch.as_tensor(c2w_np, device=dev) @ flip
        w2c = torch.as_tensor(np.linalg.inv(c2w_np @ _GL_CV_FLIP), device=dev)  # numpy inverse, as the CPU path
        cam = p @ w2c[:3, :3].T + w2c[:3, 3]
        z = cam[:, 2]
        u = torch.round(cam[:, 0] / z * intrinsics.fx + intrinsics.cx)
        v = torch.round(cam[:, 1] / z * intrinsics.fy + intrinsics.cy)
        h, w = depth_np.shape
        valid = (z > params.min_range) & (z < params.max_range) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        idx = torch.nonzero(valid).flatten()
        if idx.numel() == 0:
            continue
        depth = torch.as_tensor(np.ascontiguousarray(depth_np), device=dev)
        depth_at = depth[v[idx].long(), u[idx].long()].to(torch.float64)
        zi = z[idx]
        tol = torch.clamp(params.depth_tol_rel * zi, min=params.depth_tol_abs)
        visible = (depth_at > 0.0) & ((depth_at - zi).abs() < tol)
        idx = idx[visible]
        if idx.numel() == 0:
            continue
        to_cam = c2w_cv[:3, 3] - p[idx]
        to_cam = to_cam / torch.clamp(torch.linalg.norm(to_cam, dim=1, keepdim=True), min=1e-12)
        cos_inc = (nrm[idx] * to_cam).sum(dim=1)
        seen = cos_inc > params.min_cos_incidence
        idx = idx[seen]
        observed[idx] = True
        best_cos[idx] = torch.maximum(best_cos[idx], cos_inc[seen])
    if failure:
        raise failure[0]
    return _coverage_result(points, normals, observed.cpu().numpy(), best_cos.cpu().numpy(), num_frames, params)


def load_episode_frames(episode_dir: Path) -> tuple:
    """Load frame poses/depths and intrinsics from an episode directory."""

    episode_dir = Path(episode_dir)
    payload = json.loads(training_transforms_path(episode_dir).read_text())
    intrinsics = CameraIntrinsics(
        width=int(payload["w"]),
        height=int(payload["h"]),
        fx=float(payload["fl_x"]),
        fy=float(payload["fl_y"]),
        cx=float(payload["cx"]),
        cy=float(payload["cy"]),
    )
    frames = []
    for entry in payload["frames"]:
        depth_path = entry.get("depth_path")
        if depth_path is None:
            raise ValueError("episode frames lack depth maps; coverage needs them")
        frames.append(
            FrameObservation(
                c2w_gl=np.asarray(entry["transform_matrix"], dtype=np.float64),
                depth=np.load(episode_dir / depth_path),
            )
        )
    return frames, intrinsics


def evaluate_episode_dir(
    episode_dir: Path,
    points: np.ndarray,
    normals: np.ndarray,
    params: CoverageParams = CoverageParams(),
    output_name: Optional[str] = "coverage.json",
    *,
    reference_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    frames, intrinsics = load_episode_frames(episode_dir)
    result = coverage_from_frames(frames, points, normals, intrinsics, params)
    result["episode_dir"] = str(episode_dir)
    result["reference"] = reference_provenance(points, reference_metadata)
    transforms = training_transforms_path(Path(episode_dir))
    if transforms.is_file():
        result["frame_source"] = dict(transforms_path=str(transforms),
            transforms_sha256=hashlib.sha256(transforms.read_bytes()).hexdigest(), num_frames=result["num_frames"])
    if output_name:
        (Path(episode_dir) / output_name).write_text(json.dumps(result, indent=2))
    return result


def reference_provenance(points: np.ndarray, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Describe a frozen point denominator without inferring physical ground truth."""
    metadata = dict(metadata or {})
    reference_path = metadata.get("reference_path")
    reference_hash = None
    config = metadata.get("config", {})
    if reference_path is not None:
        path = Path(reference_path)
        samples = SurfaceSamples.load(path)
        if samples.points.shape != np.asarray(points).shape or not np.array_equal(samples.points, points):
            raise ValueError("reference file points do not match coverage denominator")
        reference_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        config = samples.config
    reference_type = metadata.get("type", "unknown")
    if reference_type not in {"mesh_rendered_surface", "gs_rendered_surrogate", "unknown"}:
        raise ValueError("unsupported reference surface type")
    # Only explicit asset formats classify a reference; a generic PLY is ambiguous.
    scene_path = str(metadata.get("scene_path", "")).lower()
    if reference_type == "unknown":
        if scene_path.endswith(".gs.ply"):
            reference_type = "gs_rendered_surrogate"
        elif scene_path.endswith((".glb", ".gltf", ".obj")):
            reference_type = "mesh_rendered_surface"
    return {
        "type": reference_type, "sha256": reference_hash,
        "reference_path": str(reference_path) if reference_path is not None else None,
        "num_points": int(len(points)), "config": config,
        "denominator": "frozen_reference_points",
        "sampling_measure": "voxel_deduplicated_depth_ray_samples_not_surface_area",
        "sampling_domain": "clean_reference_sampling_views_not_all_physical_surfaces",
        "coordinate_convention": "benchmark_world_y_up_meters_normals_toward_reference_camera",
        "depth_source": "clean_simulator_planar_depth",
        "depth_operator": metadata.get("depth_operator", "unspecified_by_renderer"),
        "limitations": ["observation_coverage_not_reconstruction_completion",
                        "finite_reference_views_do_not_establish_complete_physical_ground_truth",
                        "GS_depth_induced_surface_is_a_rendered_surrogate"],
    }
