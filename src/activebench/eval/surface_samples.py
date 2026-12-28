"""Ground-truth surface sampling: points + normals in benchmark coordinates.

Rather than trusting scene mesh files (whose axes may differ from what
Habitat renders — glTF up-axis conventions bit us before), surfaces are
sampled from Habitat itself: clean (distractor-free) depth renders from a
seeded grid of viewpoints are unprojected to world points with
depth-gradient normals, then deduplicated on a voxel grid. The resulting
set covers exactly the renderable surface, in exactly the benchmark's
coordinates, and includes down-facing surfaces (ceilings, furniture
undersides) because the sampling views look steeply up and down.
"""

import ast
import json

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from activebench.convention import pose_to_c2w_cv
from activebench.eval.geometry import normals_from_depth_cv, unproject_depth_cv
from activebench.sim import DynamicSceneSim
from activebench.common.camera import CameraPose


@dataclass
class SurfaceSampleConfig:
    grid_spacing: float = 2.0
    margin: float = 0.4
    num_heights: int = 2
    yaw_bins: int = 4
    pitches_deg: Tuple[float, ...] = (-65.0, -20.0, 20.0, 65.0)
    min_depth: float = 0.5
    max_depth: float = 8.0
    points_per_frame: int = 4000
    voxel_size: float = 0.04
    min_view_cos: float = 0.2
    seed: int = 0


@dataclass
class SurfaceSamples:
    points: np.ndarray  # (N, 3) float32, world
    normals: np.ndarray  # (N, 3) float32, unit, oriented toward observing camera
    config: Dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_reference(self.points, self.normals)
        if not isinstance(self.config, dict):
            raise ValueError("surface sample config must be a dictionary")

    def save(self, path: Path) -> None:
        validate_reference(self.points, self.normals)
        np.savez_compressed(
            path, points=self.points, normals=self.normals, config=json.dumps(self.config, allow_nan=False)
        )

    @classmethod
    def load(cls, path: Path) -> "SurfaceSamples":
        with np.load(path, allow_pickle=False) as data:
            config = {}
            if "config" in data:
                raw = str(data["config"].item())
                try:
                    config = json.loads(raw)
                except json.JSONDecodeError:
                    try:
                        config = ast.literal_eval(raw)
                    except (ValueError, SyntaxError) as exc:
                        raise ValueError("invalid surface sample config") from exc
            return cls(points=data["points"], normals=data["normals"], config=config)


def validate_reference(points: np.ndarray, normals: np.ndarray) -> None:
    """Reject references for which a coverage fraction has no valid meaning."""
    points, normals = np.asarray(points), np.asarray(normals)
    if points.ndim != 2 or points.shape[1:] != (3,) or points.shape != normals.shape:
        raise ValueError("reference points and normals must have matching (N, 3) shapes")
    if not len(points) or not np.isfinite(points).all() or not np.isfinite(normals).all():
        raise ValueError("reference points and normals must be nonempty and finite")
    if not np.allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-3):
        raise ValueError("reference normals must be unit vectors")


def _sampling_poses(sim: DynamicSceneSim, cfg: SurfaceSampleConfig) -> List[CameraPose]:
    bbox = sim.scene_aabb()
    lo = bbox[0] + cfg.margin
    hi = bbox[1] - cfg.margin
    xs = np.arange(lo[0], hi[0] + 1e-6, cfg.grid_spacing)
    zs = np.arange(lo[2], hi[2] + 1e-6, cfg.grid_spacing)
    ys = np.linspace(lo[1] + 0.2 * (hi[1] - lo[1]), hi[1] - 0.1 * (hi[1] - lo[1]), cfg.num_heights)
    yaws = np.linspace(-np.pi, np.pi, cfg.yaw_bins, endpoint=False)
    poses = []
    for x in xs:
        for z in zs:
            for y in ys:
                for yaw in yaws:
                    for pitch_deg in cfg.pitches_deg:
                        poses.append(
                            CameraPose.from_xyz_yaw_pitch(
                                [float(x), float(y), float(z)],
                                yaw=float(yaw),
                                pitch=float(np.deg2rad(pitch_deg)),
                            )
                        )
    return poses


def _voxel_dedupe(points: np.ndarray, voxel: float) -> np.ndarray:
    """Return indices keeping the first point in each voxel cell."""

    keys = np.floor(points / voxel).astype(np.int64)
    # Lexicographic unique over rows; stable to keep deterministic ordering.
    _, first = np.unique(keys, axis=0, return_index=True)
    return np.sort(first)


def build_surface_samples(
    sim: DynamicSceneSim, cfg: SurfaceSampleConfig = SurfaceSampleConfig()
) -> SurfaceSamples:
    rng = np.random.default_rng(cfg.seed)
    intr = sim.intrinsics
    all_points: List[np.ndarray] = []
    all_normals: List[np.ndarray] = []
    poses = _sampling_poses(sim, cfg)
    for pose in poses:
        depth = sim.render_clean(pose)["depth"].astype(np.float64)
        normals_cam, valid = normals_from_depth_cv(depth, intr)
        valid &= (depth > cfg.min_depth) & (depth < cfg.max_depth)
        points_cam = unproject_depth_cv(depth, intr)
        # Reject grazing observations: unreliable depth-gradient normals.
        ray = points_cam / np.maximum(np.linalg.norm(points_cam, axis=-1, keepdims=True), 1e-12)
        view_cos = -(normals_cam * ray).sum(-1)
        valid &= view_cos > cfg.min_view_cos

        idx = np.flatnonzero(valid.reshape(-1))
        if idx.size == 0:
            continue
        if idx.size > cfg.points_per_frame:
            idx = rng.choice(idx, size=cfg.points_per_frame, replace=False)
        c2w = pose_to_c2w_cv(pose)
        p = points_cam.reshape(-1, 3)[idx] @ c2w[:3, :3].T + c2w[:3, 3]
        n = normals_cam.reshape(-1, 3)[idx] @ c2w[:3, :3].T
        all_points.append(p)
        all_normals.append(n)

    if not all_points:
        raise ValueError("clean reference surface sampling produced no valid points")
    points = np.concatenate(all_points, axis=0)
    normals = np.concatenate(all_normals, axis=0)
    keep = _voxel_dedupe(points, cfg.voxel_size)
    return SurfaceSamples(
        points=points[keep].astype(np.float32),
        normals=normals[keep].astype(np.float32),
        config={**asdict(cfg), "num_sampling_views": len(poses)},
    )


# --- Reference v2: flyable viewpoints and evaluator-consistent points (docs/BENCHMARK.md, "Coverage") ---

@dataclass(frozen=True)
class FlyableViewpointConfig:
    """Sampling cameras where the vehicle body can be, not over the scene bounding box.

    The bounding box of a 3DGS scene holds every Gaussian (exterior shell, roof, under-floor
    layers, floaters), so box-grid cameras sample surfaces no vehicle can see. v2 places cameras
    on a lattice anchored at the episode start, inside the start-connected free space of the
    scene's frozen collision proxy where a sphere of ``clearance_m`` fits, and keeps only points
    that another sampling view observes under the coverage evaluator's own visibility test.
    """
    spacing_m: float = 1.0
    heights_above_start_m: Tuple[float, ...] = (0.0, 1.0)
    clearance_m: float = 0.155
    yaw_bins: int = 4
    pitches_deg: Tuple[float, ...] = (-65.0, -20.0, 20.0, 65.0)
    min_consistent_views: int = 1


def flyable_viewpoints(states, origin, voxel_size, start_xyz, cfg: FlyableViewpointConfig) -> np.ndarray:
    """Lattice positions in the start-connected, body-feasible FREE space of a voxel proxy."""
    from scipy import ndimage
    origin, voxel = np.asarray(origin, float), float(voxel_size)
    free = np.asarray(states) == 1
    step = max(1, int(round(0.05 / voxel)))
    if step > 1:  # a coarse cell is free only if every fine cell in it is free
        shape = tuple(n // step for n in free.shape)
        free = free[:shape[0] * step, :shape[1] * step, :shape[2] * step].reshape(
            shape[0], step, shape[1], step, shape[2], step).all(axis=(1, 3, 5))
        voxel *= step
    # Outside the proxy is unknown, i.e. blocked: pad with non-free cells.
    padded = np.pad(free, 1, constant_values=False)
    # Body centred in a cell clears every non-free cell box when the centre distance minus the
    # cell half-diagonal exceeds the clearance.
    clearance = (ndimage.distance_transform_edt(padded)[1:-1, 1:-1, 1:-1] - np.sqrt(3) / 2) * voxel
    feasible = clearance > cfg.clearance_m
    labels, _ = ndimage.label(feasible, structure=np.ones((3, 3, 3)))
    start = np.asarray(start_xyz, float)
    cells = np.argwhere(labels > 0)
    if not len(cells):
        raise ValueError('collision proxy has no body-feasible free space')
    centres = origin + (cells + .5) * voxel
    nearest = np.argmin(np.linalg.norm(centres - start, axis=1))
    if np.linalg.norm(centres[nearest] - start) > .5:
        raise ValueError('episode start is not within 0.5 m of body-feasible free space')
    component = labels[tuple(cells[nearest])]
    upper = origin + np.asarray(free.shape) * voxel
    axes = [start[a] + cfg.spacing_m * np.arange(np.ceil((origin[a] - start[a]) / cfg.spacing_m),
                                                  np.floor((upper[a] - start[a]) / cfg.spacing_m) + 1) for a in (0, 2)]
    xs, zs = np.meshgrid(axes[0], axes[1], indexing='ij')
    positions = []
    for height in cfg.heights_above_start_m:
        lattice = np.stack([xs.ravel(), np.full(xs.size, start[1] + height), zs.ravel()], axis=1)
        index = np.floor((lattice - origin) / voxel).astype(int)
        inside = np.all((index >= 0) & (index < np.asarray(free.shape)), axis=1)
        keep = np.zeros(len(lattice), bool)
        keep[inside] = labels[tuple(index[inside].T)] == component
        positions.append(lattice[keep])
    return np.concatenate(positions)


def flyable_poses(positions: np.ndarray, cfg: FlyableViewpointConfig) -> List[CameraPose]:
    yaws = np.linspace(-np.pi, np.pi, cfg.yaw_bins, endpoint=False)
    return [CameraPose.from_xyz_yaw_pitch([float(v) for v in p], yaw=float(yaw), pitch=float(np.deg2rad(pitch)))
            for p in positions for yaw in yaws for pitch in cfg.pitches_deg]


def build_flyable_surface_samples(sim: DynamicSceneSim, poses: List[CameraPose],
                                  cfg: SurfaceSampleConfig = SurfaceSampleConfig(),
                                  viewpoints: FlyableViewpointConfig = FlyableViewpointConfig(),
                                  device: str = 'cuda') -> SurfaceSamples:
    """v1 point extraction from the given (flyable) views, then the multi-view consistency filter.

    Pass 1 renders every view and extracts candidates exactly as build_surface_samples does
    (depth range, depth-gradient normals, grazing rejection, per-frame subsample, 4 cm voxel
    dedupe), remembering each candidate's source camera position. Pass 2 re-renders every view
    and counts, for each candidate, the views at OTHER camera positions that observe it under the
    coverage evaluator's test (activebench.eval.coverage: CoverageParams range, depth agreement,
    incidence); views sharing the source position only turn the camera and do not count.
    Candidates with fewer than ``viewpoints.min_consistent_views`` such views are dropped.
    """
    import torch
    from activebench.eval.coverage import CoverageParams
    rng = np.random.default_rng(cfg.seed)
    intr = sim.intrinsics
    _, position_of = np.unique(np.round([pose.position for pose in poses], 6), axis=0, return_inverse=True)
    position_of = np.asarray(position_of).reshape(-1)
    points, normals, sources = [], [], []
    for view, pose in enumerate(poses):
        depth = sim.render_clean(pose)["depth"].astype(np.float64)
        normals_cam, valid = normals_from_depth_cv(depth, intr)
        valid &= (depth > cfg.min_depth) & (depth < cfg.max_depth)
        points_cam = unproject_depth_cv(depth, intr)
        ray = points_cam / np.maximum(np.linalg.norm(points_cam, axis=-1, keepdims=True), 1e-12)
        valid &= -(normals_cam * ray).sum(-1) > cfg.min_view_cos
        idx = np.flatnonzero(valid.reshape(-1))
        if idx.size == 0:
            continue
        if idx.size > cfg.points_per_frame:
            idx = rng.choice(idx, size=cfg.points_per_frame, replace=False)
        c2w = pose_to_c2w_cv(pose)
        points.append(points_cam.reshape(-1, 3)[idx] @ c2w[:3, :3].T + c2w[:3, 3])
        normals.append(normals_cam.reshape(-1, 3)[idx] @ c2w[:3, :3].T)
        sources.append(np.full(len(idx), position_of[view], np.int32))
    if not points:
        raise ValueError("flyable surface sampling produced no valid points")
    points, normals, sources = np.concatenate(points), np.concatenate(normals), np.concatenate(sources)
    keep = _voxel_dedupe(points, cfg.voxel_size)
    points, normals, sources = points[keep], normals[keep], sources[keep]
    params = CoverageParams()
    p = torch.as_tensor(points, dtype=torch.float64, device=device)
    n = torch.as_tensor(normals, dtype=torch.float64, device=device)
    source = torch.as_tensor(sources, device=device)
    support = torch.zeros(len(points), dtype=torch.int32, device=device)
    for view, pose in enumerate(poses):
        depth = torch.as_tensor(sim.render_clean(pose)["depth"].astype(np.float64), device=device)
        c2w = torch.as_tensor(pose_to_c2w_cv(pose), dtype=torch.float64, device=device)
        w2c = torch.linalg.inv(c2w)
        cam = p @ w2c[:3, :3].T + w2c[:3, 3]
        z = cam[:, 2]
        u = torch.round(cam[:, 0] / z * intr.fx + intr.cx)
        v = torch.round(cam[:, 1] / z * intr.fy + intr.cy)
        h, w = depth.shape
        ok = (z > params.min_range) & (z < params.max_range) & (u >= 0) & (u < w) & (v >= 0) & (v < h) & (source != int(position_of[view]))
        idx = torch.nonzero(ok).squeeze(1)
        at = depth[v[idx].long(), u[idx].long()]
        good = (at > 0) & ((at - z[idx]).abs() < torch.clamp(params.depth_tol_rel * z[idx], min=params.depth_tol_abs))
        idx = idx[good]
        to_cam = c2w[:3, 3] - p[idx]
        to_cam = to_cam / torch.clamp(torch.linalg.norm(to_cam, dim=1, keepdim=True), min=1e-12)
        idx = idx[(n[idx] * to_cam).sum(1) > params.min_cos_incidence]
        support[idx] += 1
    support = support.cpu().numpy()
    consistent = support >= viewpoints.min_consistent_views
    return SurfaceSamples(
        points=points[consistent].astype(np.float32),
        normals=normals[consistent].astype(np.float32),
        config={**asdict(cfg), **{'viewpoints_' + k: v for k, v in asdict(viewpoints).items()},
                "reference_version": "flyable_consistent_v2", "num_sampling_views": len(poses),
                "num_sampling_positions": int(position_of.max() + 1),
                "candidates": int(len(points)), "consistent": int(consistent.sum())},
    )


def build_flyable_reference(config: Dict, cfg: SurfaceSampleConfig = SurfaceSampleConfig(),
                            viewpoints: FlyableViewpointConfig = FlyableViewpointConfig(),
                            device: str = 'cuda') -> Tuple[SurfaceSamples, Dict]:
    """The v2 coverage reference of one episode configuration (docs/BENCHMARK.md, "Coverage").

    The episode's hash-verified collision proxy and start pose place the viewpoints; clean renders
    (no distractors, no humans) use the episode camera. Returns the samples and a receipt of the
    inputs. Campaign reference preparation calls this once per scene (all conditions share the
    scene, start and proxy).
    """
    from activebench.collision import FrozenVoxelCollider
    from activebench.episode import EpisodeSpec
    from activebench.sim import DynamicSceneConfig
    collision = config['episode']['collision_config']
    collider = FrozenVoxelCollider.load(collision['proxy_path'], collision['proxy_sha256'])
    start = [float(v) for v in config['start_pose'][:3]]
    positions = flyable_viewpoints(collider.states, collider.origin, collider.voxel_size, start, viewpoints)
    poses = flyable_poses(positions, viewpoints)
    spec = EpisodeSpec.from_dict(config)
    sim = DynamicSceneSim(DynamicSceneConfig(habitat=spec.scene.habitat, distractors=[], humans=[],
                                             trajectory_seed=spec.scene.trajectory_seed))
    try:
        intrinsics = sim.intrinsics
        samples = build_flyable_surface_samples(sim, poses, cfg, viewpoints, device=device)
    finally:
        sim.close()
    receipt = dict(reference_version='flyable_consistent_v2', scene_path=config['habitat']['scene_path'],
                   proxy=collision['proxy_path'], proxy_sha256=collision['proxy_sha256'], start=start,
                   camera=dict(width=intrinsics.width, height=intrinsics.height, fx=intrinsics.fx, fy=intrinsics.fy,
                               cx=intrinsics.cx, cy=intrinsics.cy),
                   viewpoint_config=asdict(viewpoints), sampling_config=asdict(cfg),
                   viewpoints=int(len(positions)), views=len(poses), points=int(len(samples.points)))
    return samples, receipt
