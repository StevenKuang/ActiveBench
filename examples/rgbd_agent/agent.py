"""A posed RGB-D point cloud and a two-waypoint planner."""
from pathlib import Path

import numpy as np

from activebench.api import AgentAction, MethodInfo, Observation
from activebench.common.camera import CameraPose
from activebench.convention import pose_to_c2w_cv


def integrate(observation, camera_to_world, path):
    """Write one colored point block per decision. Replace with your own mapper."""
    k = observation.intrinsics
    v, u = np.mgrid[0:k.height:16, 0:k.width:16]
    z = observation.depth[v, u]
    valid = np.isfinite(z) & (z > 0) & (z < 8)
    u, v, z = u[valid], v[valid], z[valid]
    xyz = np.column_stack(((u - k.cx) * z / k.fx, (v - k.cy) * z / k.fy, z))
    world = xyz @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]
    np.savez(path, xyz=world.astype(np.float32), rgb=observation.rgb[v, u], time=observation.time)


def plan(observation, camera_to_world, bounds, step_m):
    """Advance when a central patch is clear. Otherwise turn in place."""
    pose = observation.pose
    depth = observation.depth
    h, w = depth.shape
    patch = depth[h // 3:2 * h // 3, w // 3:2 * w // 3]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    forward = camera_to_world[:3, 2]  # OpenCV camera +Z, expressed in world coordinates
    target = pose.position + step_m * forward
    inside = np.all(target >= bounds[0]) and np.all(target <= bounds[1])
    if not inside or valid.size < .8 * patch.size or np.percentile(valid, 10) < step_m + .5:
        return AgentAction.move_rel([0, 0, 0], dyaw=.4)

    waypoints = [CameraPose.from_xyz_yaw_pitch(pose.position + f * step_m * forward,
                                               yaw=pose.yaw, pitch=pose.pitch)
                 for f in (.5, 1.)]
    return AgentAction.trajectory(waypoints, frame="world", capture_mode="last")


class RGBDAgent:
    def __init__(self, options):
        self.bounds = np.asarray(options["scene_bbox"])
        self.cloud = Path(options["output_dir"]) / "points"
        self.step_m = float(options.get("step_m", .2))
        if not 0 < self.step_m <= .5:
            raise ValueError("step_m must be in (0, 0.5]")

    def info(self):
        return MethodInfo("rgbd_agent", needs_rgb=True, needs_depth=True,
                          needs_intrinsics=True, pose_access="gt",
                          required_priors=["workspace_bounds"])

    def reset(self, seed, task=None):
        self.cloud.mkdir(parents=True, exist_ok=True)

    def act(self, observation: Observation):
        transform = pose_to_c2w_cv(observation.pose)
        integrate(observation, transform, self.cloud / f"{observation.step:05d}.npz")
        return plan(observation, transform, self.bounds, self.step_m)


def build(options):
    return RGBDAgent(options)


# This constructor request must agree with required_priors in info().
build.activebench_factory_inputs = {"schema": "activebench_factory_inputs_v1", "requires": ["scene_bbox"]}
