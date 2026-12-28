"""MAGICIAN adapter v3: the released planner with a start-anchored lattice and executed-pose camera updates.

The method is unchanged:
- the beam search transcribed from ``compute_magician_trajectory``;
- the zero-radius step-1 segment check through the declared ``static_mesh_segment`` service;
- predicted-occupancy checks deeper in the beam;
- the failure on an empty best trajectory, as in the released code;
- priors, depth handling and export.

This subclass of the pinned v2 adapter (``adapters/magician.py``, kept for historical reproduction) fixes two I/O
defects of v2.

1. **Lattice authoring.** The released settings start at an authored lattice node (``start_positions``). v2 snapped
   the off-lattice episode start to the nearest node of a bbox-authored lattice. On MP3D that node lay inside
   furniture, and the platform flew start-to-node segments that MAGICIAN never checked. v3 keeps v2's pose counts
   and spacing but shifts the camera lattice origin, by less than half a step per axis, so that one node is exactly
   the episode start. The scene grids keep the benchmark bounds.

2. **Execution state.** In the released loop, ``camera.update_camera(next_idx)`` followed by ``capture_image`` is
   the simulator executing a step. v2 applied ``update_camera`` with the commanded node when it issued the command.
   After a refused or truncated motion, MAGICIAN's camera therefore described a pose that was never reached:
   ``cam_idx``, the pose history used for novelty, the visited flags, and the FoV camera used for SCONE view states
   and carving. v3 applies the update when the endpoint observation arrives. It calls ``update_camera`` with the
   lattice node nearest to the measured pose, then writes the measured pose into the camera state and its history
   entry, as v2 already did for the first frame. Only the GT pose input is used: never refusal receipts, reasons or
   platform timing.
"""

from dataclasses import dataclass, replace
import os
from typing import Optional

import numpy as np

from activebench.api import AgentAction, MethodInfo, Observation
from activebench.adapters.magician import MagicianAgent, magician_to_pose, pose_to_magician

PROTOCOL = "released_beam_mesh_v3"


def lattice_counts(bbox_m, world_scale, pose_spacing):
    """v2's authoring rule: scene bounds in MAGICIAN units, grid cells and pose counts per axis."""
    lo = np.asarray(bbox_m[0], dtype=np.float64) * world_scale
    hi = np.asarray(bbox_m[1], dtype=np.float64) * world_scale
    extent = hi - lo
    grid = [max(2, int(np.ceil(e / 9.0))) for e in extent]
    pose_dims = [max(2, int(round(e / pose_spacing))) for e in extent]
    return lo, hi, grid, pose_dims


def anchored_camera_bounds(lo, hi, pose_dims, anchor):
    """Shift the camera lattice so that a node centre equals ``anchor``; counts and spacing are unchanged.

    MAGICIAN places node i of an axis at ``x_min + (i + 1/2) * (x_max - x_min) / n``. The node is chosen in the
    lattice cell that contains the anchor, so the shift is at most half a step whenever the anchor lies inside the
    scene bounds, and every node centre stays within them.
    """
    lo, hi, anchor = (np.asarray(v, dtype=np.float64) for v in (lo, hi, anchor))
    dims = np.asarray(pose_dims, dtype=np.int64)
    step = (hi - lo) / dims
    index = np.clip(np.floor((anchor - lo) / step).astype(np.int64), 0, dims - 1)
    cam_lo = anchor - (index + 0.5) * step
    return cam_lo, cam_lo + dims * step, index


def lattice_cost(table, x, elev, azim):
    """The released nearest-pose cost of v2 (position + 0.05 x elevation + 0.05 x wrapped azimuth), vectorized."""
    azim_diff = np.abs(table[:, 4] - azim)
    azim_diff = np.minimum(azim_diff, 360.0 - azim_diff)
    return (np.linalg.norm(table[:, :3] - np.asarray(x, dtype=np.float64)[None], axis=1)
            + 0.05 * np.abs(table[:, 3] - elev) + 0.05 * azim_diff)


@dataclass
class MagicianAdapterV3(MagicianAgent):
    """Released MAGICIAN planner as a benchmark ActiveAgent (adapter v3)."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self._reset_adapter_state()

    def _reset_adapter_state(self) -> None:
        self._anchor = None
        self._pose_keys = None
        self._pose_table = None
        self._pending_idx = None
        self._execution = dict(commands=0, endpoint_updates=0, reached_commanded_node=0, other_node=0)

    def info(self) -> MethodInfo:
        return replace(super().info(), protocol=PROTOCOL)

    def reset(self, seed: int, task: Optional[str] = None) -> None:
        super().reset(seed, task)
        self._reset_adapter_state()

    def export_reconstruction(self, directory):
        from activebench.native import save_points
        if not self._initialized:
            raise ValueError('native map has not been initialized in this episode')
        return save_points(directory, self._full_pc / self.world_scale,
            {"method": "magician", "model": "native_accumulated_surface", "appearance_available": False,
             "adapter_protocol": PROTOCOL, "lattice_anchor_magician_units": list(map(float, self._anchor)),
             "execution": dict(self._execution)})

    # -- lattice ----------------------------------------------------------------

    def _init_stack(self, observation: Observation) -> None:
        self._anchor = np.asarray(observation.pose.position, dtype=np.float64) * self.world_scale
        super()._init_stack(observation)

    def _author_settings(self, device):
        from macarons.utility.macarons_utils import Settings

        lo, hi, grid, pose_dims = lattice_counts(self._bbox_m, self.world_scale, self.pose_spacing)
        cam_lo, cam_hi, _ = anchored_camera_bounds(lo, hi, pose_dims, self._anchor)
        settings_dict = {
            "scene": {
                "x_min": lo.tolist(),
                "x_max": hi.tolist(),
                "visibility_ratio": 1.0,
                "grid_l": grid[0],
                "grid_w": grid[1],
                "grid_h": grid[2],
                "cell_capacity": 1000,
                "cell_resolution": 0.05,
            },
            "camera": {
                "x_min": cam_lo.tolist(),
                "x_max": cam_hi.tolist(),
                "pose_l": pose_dims[0],
                "pose_w": pose_dims[1],
                "pose_h": pose_dims[2],
                "pose_n_theta": self.pose_n_elev,
                "pose_n_azim": self.pose_n_azim,
                "start_positions": [[0, 0, 0, self.pose_n_elev // 2, 0]],
                "contrast_factor": 1.0,
            },
        }
        # Settings applies scene_scale_factor; the adapter's is pre-applied.
        return Settings(settings_dict, device, scene_scale_factor=1.0)

    def _nearest_pose_idx(self, camera, pose):
        if self._pose_table is None:
            keys = list(camera.pose_space.keys())
            self._pose_keys = keys
            self._pose_table = np.stack([camera.pose_space[key].detach().cpu().numpy().astype(np.float64)
                                         for key in keys])
        x, elev, azim = pose_to_magician(pose, self.world_scale)
        best = int(np.argmin(lattice_cost(self._pose_table, x, elev, azim)))
        return camera.get_idx_from_key(self._pose_keys[best])

    # -- one cycle ----------------------------------------------------------------

    def _apply_executed_pose(self, observation: Observation) -> None:
        """The simulator step of the released loop, with the executed result measured by the GT pose input."""
        if self._pending_idx is None:
            return
        camera = self._camera
        reached = self._nearest_pose_idx(camera, observation.pose)
        camera.update_camera(reached, interpolation_step=1)
        x, elev, azim = pose_to_magician(observation.pose, self.world_scale)
        self._set_camera_state(camera, x, elev, azim)
        commanded = [int(v) for v in self._pending_idx.tolist()]
        actual = [int(v) for v in reached.tolist()]
        self._execution["endpoint_updates"] += 1
        if actual == commanded:
            self._execution["reached_commanded_node"] += 1
        else:
            self._execution["other_node"] += 1
            print("[magician-v3] endpoint is lattice node %s, commanded %s" % (actual, commanded))
        self._pending_idx = None

    def act(self, observation: Observation) -> AgentAction:
        import torch

        self._check_intrinsics(observation)
        if not self._initialized:
            self._init_stack(observation)
        else:
            self._apply_executed_pose(observation)
        cwd = os.getcwd()
        os.chdir(self.repo_root)
        try:
            with torch.no_grad():
                self._write_frame(observation)
                next_idx = self._plan_step()
        finally:
            os.chdir(cwd)
        if next_idx is None:
            return AgentAction.done()
        target, _ = self._camera.get_pose_from_idx(next_idx)
        target = target.detach().cpu().numpy().astype(np.float64)
        self._pending_idx = next_idx
        self._execution["commands"] += 1
        return AgentAction.move_to(magician_to_pose(target[:3], float(target[3]), float(target[4]),
                                                    self.world_scale))
