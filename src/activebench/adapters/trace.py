"""TRACE (Zheng et al., arXiv 2608.02304): ergodic horizon planning over a 2DGS + voxel map.

Wraps the released code (spikelab-jhu/trace-active-reconstruction, checked out at ``repo_root``) as a full policy.
It runs in the ``trace`` environment, which has the same dependency set as ``activegs``.

The released loop (``mapping/mapper.py`` ``IncrementalMapper._run_horizon``) is, per horizon:
1. ``planner.plan``.
2. Walk every pose of the planned path in the simulator, updating the voxel map per frame.
3. Add the frames closest to the planner's K+1 waypoints to the Gaussian map.
4. Train ``batch_train_steps``, then ``post_processing``.
5. Stop early when ``planner.should_terminate()``.

This adapter keeps that loop and replaces the simulator only:
- The planned path is executed as one ActiveBench trajectory.
- The frames recorded while it is flown (the episode's passive stream, 10 Hz) and the endpoint frame form the
  horizon's frame list.
- The start frame begins the first horizon, as ``path[0]`` is the start pose there.

Deviations:
- **Executed pose.** The released planner sets its own ``pose`` to the planned endpoint, because its simulator
  teleports. Before each plan the adapter sets it to the measured endpoint pose (the declared GT pose input). A
  refused or truncated motion therefore starts the next horizon where the drone is.
- **Depth.** Depth is the platform's GT depth with the released coding: -1 outside ``depth_range``, -2 for
  missing surface. The released simulator's multiplicative depth noise is not added, as for ActiveGS.
- **Clock.** Planning, mapping and flight share the platform's actual-time 300 s clock. The released modelled
  flight time is not used.

No platform feedback (``action_feedback``, refusal reasons, stop locations) is read.
"""

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from activebench.api import AgentAction, MethodInfo, Observation
from activebench.convention import c2w_cv_to_pose, pose_to_c2w_cv, world_bounds_to_zup, WORLD_YUP_TO_ZUP

PROTOCOL = "published_horizon_loop_v1"


def closest_frames_to_waypoints(frame_xyz, waypoint_xyz):
    """The released waypoint-aligned frame choice (mapper.py:224-249): nearest frame per waypoint, order kept."""
    frame_xyz = np.asarray(frame_xyz, dtype=np.float64).reshape(-1, 3)
    waypoint_xyz = np.asarray(waypoint_xyz, dtype=np.float64).reshape(-1, 3)
    distances = np.linalg.norm(waypoint_xyz[:, None, :] - frame_xyz[None, :, :], axis=-1)
    chosen, seen = [], set()
    for index in distances.argmin(axis=1).tolist():
        if index not in seen:
            seen.add(index)
            chosen.append(index)
    return chosen


@dataclass
class TraceAgent:
    scene_bbox: Any
    repo_root: str = field(default_factory=lambda: os.environ.get(
        "TRACE_REPO", str(Path.home() / "Projects/trace-active-reconstruction")))
    planner_config: str = "trace_default"
    planner_overrides: Dict[str, Any] = field(default_factory=dict)
    mapper_overrides: Dict[str, Any] = field(default_factory=dict)
    output_dir: Optional[str] = None
    depth_range: tuple = (0.0, 5.0)  # released config/simulator/habitat.yaml sensor.depth_range
    device: str = "cuda"

    def info(self) -> MethodInfo:
        return MethodInfo(name="trace", needs_depth=True, conda_env="trace", protocol=PROTOCOL,
                          native_reconstruction="gaussians", required_priors=["workspace_bounds"],
                          required_services=[])

    def export_reconstruction(self, directory):
        from activebench.native import save_gaussians
        if not self._initialized:
            raise ValueError('native map has not been initialized in this episode')
        model = self.gaussian_map
        return save_gaussians(directory, centers=model.get_means, scales=model.get_scales,
            rotations=model.get_rotations, opacities=model.get_opacities,
            colors=model.get_harmonics[:, 0, :], transform=WORLD_YUP_TO_ZUP.T,
            metadata={"method": "trace", "num_training_views": len(model.training_data),
                      "model": "released_online_2dgs_map", "adapter_protocol": PROTOCOL,
                      "horizons": self._horizons, "frames_mapped": self._frames_mapped,
                      "frames_skipped_singular": self._frames_skipped})

    def reset(self, seed: int, task: Optional[str] = None) -> None:
        import random
        import torch

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self._initialized = False
        self._pending: List[Dict[str, Any]] = []
        self._horizons = 0
        self._frames_mapped = 0
        self._frames_skipped = 0

    # -- setup ------------------------------------------------------------------

    def _initialize(self, observation: Observation) -> None:
        import torch
        from omegaconf import OmegaConf

        repo = Path(self.repo_root).expanduser().resolve()
        sys.path.insert(0, str(repo))
        from mapping.gaussian_map import GaussianMap
        from mapping.voxel_map import VoxelMap
        from planning import get_planner

        if observation.pose is None or observation.intrinsics is None:
            raise ValueError("TRACE requires external pose and camera calibration")
        bbox = world_bounds_to_zup(self.scene_bbox)
        intr = observation.intrinsics
        h, w = intr.height, intr.width
        self._device = torch.device(self.device)
        # Released convention (simulator/utils.py compute_camera_intrinsic, normalize=True).
        self._intrinsic = torch.tensor([[intr.fx / w, 0, intr.cx / w], [0, intr.fy / h, intr.cy / h], [0, 0, 1]],
                                       dtype=torch.float32)
        mapper = OmegaConf.merge(OmegaConf.load(repo / "config/mapper/incremental.yaml"), self.mapper_overrides)
        planner = OmegaConf.merge(OmegaConf.load(repo / ("config/planner/%s.yaml" % self.planner_config)),
                                  self.planner_overrides)
        planner.init_pose = (WORLD_YUP_TO_ZUP @ pose_to_c2w_cv(observation.pose)).tolist()
        if self.output_dir is not None:
            destination = Path(self.output_dir)
            destination.mkdir(parents=True, exist_ok=True)
            OmegaConf.save(OmegaConf.create({"mapper": mapper, "planner": planner,
                                             "scene_bbox_zup": bbox.tolist(), "world_axes": "z_up",
                                             "adapter_protocol": PROTOCOL,
                                             "observation_schedule": "horizon_stream_frames_and_endpoint",
                                             "depth_noise": "none (platform GT depth)"}),
                           destination / "effective_config.yaml")
        self.gaussian_map = GaussianMap(mapper.gaussian_map, self._device)
        self.voxel_map = VoxelMap(mapper.voxel_map, bbox, self._device)
        self.planner = get_planner(OmegaConf.create({"planner": planner}), self._device)
        self._initialized = True

    def _dataframe(self, rgb, depth, pose):
        import torch

        depth = np.asarray(depth, dtype=np.float32).copy()
        valid = np.isfinite(depth) & (depth > 0)
        lo, hi = self.depth_range
        depth[~((depth > lo) & (depth < hi))] = -1.0
        depth[~valid] = -2.0
        return {
            "extrinsic": torch.from_numpy((WORLD_YUP_TO_ZUP @ pose_to_c2w_cv(pose)).astype(np.float32)),
            "intrinsic": self._intrinsic,
            "rgb": torch.from_numpy(np.asarray(rgb)[..., :3].astype(np.float32) / 255).permute(2, 0, 1),
            "depth": torch.from_numpy(depth).unsqueeze(0),
            "depth_range": torch.tensor(self.depth_range),
        }

    # -- the released horizon loop ------------------------------------------------

    def _map_horizon(self, frames) -> None:
        """mapper.py:176-284: per-frame voxel update, then the waypoint-aligned Gaussian batch and training."""
        import torch

        pending = []
        for frame in frames:
            dataframe = {key: value.to(self._device) for key, value in frame.items()}
            try:
                with torch.no_grad():
                    self.voxel_map.update(dataframe, verbose=False)
                pending.append(dataframe)
            except torch._C._LinAlgError:
                self._frames_skipped += 1
        self._frames_mapped += len(pending)
        waypoints = getattr(self.planner, "last_waypoint_poses", None)
        samples = getattr(self.planner, "gaussian_samples_per_horizon", 10)
        if waypoints is not None and pending:
            chosen = closest_frames_to_waypoints([f["extrinsic"][:3, 3].cpu().numpy() for f in pending],
                                                 waypoints[:, :3, 3].cpu().numpy())
            gaussian_frames = [pending[i] for i in chosen]
        elif samples > 0 and len(pending) > samples:
            gaussian_frames = [pending[i] for i in np.linspace(0, len(pending) - 1, samples).astype(int)]
        else:
            gaussian_frames = pending
        if gaussian_frames:
            self.gaussian_map.add_gaussians_batch(gaussian_frames)
        steps = getattr(self.planner, "batch_train_steps", 50)
        if steps > 0:
            self.gaussian_map.train(steps=steps, do_post_processing=False)
        self.gaussian_map.post_processing(num_new_frames=len(gaussian_frames))
        self._horizons += 1

    def act(self, observation: Observation) -> AgentAction:
        import torch

        if any(item is None for item in (observation.rgb, observation.depth, observation.pose, observation.intrinsics)):
            raise ValueError("TRACE requires external pose, RGB-D and intrinsics")
        if not self._initialized:
            self._initialize(observation)
            # path[0] of the first horizon is the start pose: its frame opens the first horizon.
            self._pending = [self._dataframe(observation.rgb, observation.depth, observation.pose)]
        else:
            frames = self._pending
            for frame in observation.stream_frames:
                depth = frame.load_depth()
                if depth is None or frame.pose is None:
                    raise ValueError("TRACE stream ingestion requires depth and pose")
                frames.append(self._dataframe(frame.load_rgb(), depth, frame.pose))
            frames.append(self._dataframe(observation.rgb, observation.depth, observation.pose))
            self._pending = []
            self._map_horizon(frames)
            if getattr(self.planner, "should_terminate", lambda: False)():
                return AgentAction.done()
            # The released simulator teleports to the planned endpoint; here the next horizon starts from the
            # measured endpoint (GT pose input), not the planned one.
            self.planner.pose = torch.from_numpy(
                (WORLD_YUP_TO_ZUP @ pose_to_c2w_cv(observation.pose)).astype(np.float32))
        with torch.no_grad():
            path = self.planner.plan((self.gaussian_map, self.voxel_map), None, None)
        return AgentAction.trajectory([c2w_cv_to_pose(WORLD_YUP_TO_ZUP.T @ p.cpu().numpy()) for p in path],
                                      capture_mode="last")
