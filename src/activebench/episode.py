"""Episode specification and the 4D clock: agent motion model and time accounting.

The default ``sync_wall`` clock charges measured policy-call wall time as
stationary scene time, then executes the returned action. ``motion_only`` is
the explicit historical protocol in which planning is free. The opt-in
``realtime_wall_v1`` protocol uses a separate continuously advancing runtime.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

from activebench.distractors import DistractorSpec
from activebench.humans import HumanSpec
from activebench.sim import DynamicSceneConfig
from activebench.common.camera import CameraPose
from activebench.common.habitat_env import HabitatEnvConfig
from activebench.imu import SyntheticImuConfig

# prefix_cutoff_v1: cut at contact while executing; reject_whole_action_v1: preflight the whole nominal command;
# lookahead_stop_v1: every 0.05 s, stop the vehicle when its committed trajectory makes contact within the stopping
# distance at the current speed v, d = v T0 + v^2 / (2 a) (T0 collision_reaction_s, a collision_brake_decel_m_s2;
# at most collision_lookahead_s ahead), and stopping postpones it.
COLLISION_RESPONSES = ("prefix_cutoff_v1", "reject_whole_action_v1", "lookahead_stop_v1")


def _wrap_angle(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def _pitch_range(motion_cfg):
    keys = ("pitch_min_deg", "pitch_max_deg")
    present = [key in motion_cfg for key in keys]
    if any(present) and not all(present):
        raise ValueError("motion pitch range requires both pitch_min_deg and pitch_max_deg")
    return tuple(np.deg2rad(float(motion_cfg[key])) for key in keys) if all(present) else None


# Collision response of new campaign exports and campaign launches: the whole proposed action is
# checked before it starts and refused if it would collide; the method replans. It is defined for the constant-rate
# executor only, so a document that declares motion.dynamics keeps lookahead_stop_v1. EpisodeSpec's own default
# (prefix_cutoff_v1) stays for historical configs.
CAMPAIGN_COLLISION_RESPONSE = "reject_whole_action_v1"


def campaign_collision_response(motion=None) -> str:
    """The campaign default for an episode's motion block: lookahead_stop_v1 with declared dynamics, else
    CAMPAIGN_COLLISION_RESPONSE."""
    declares_dynamics = isinstance(motion, dict) and motion.get("dynamics") is not None
    return "lookahead_stop_v1" if declares_dynamics else CAMPAIGN_COLLISION_RESPONSE


@dataclass
class AgentMotionModel:
    """Constant-rate motion model that converts pose changes into sim time."""

    speed: float = 0.5  # m/s
    yaw_rate: float = np.deg2rad(60.0)  # rad/s
    pitch_rate: float = np.deg2rad(60.0)  # rad/s
    # Declared vehicle body radius (m); None when the episode declares no body.
    body_radius: Optional[float] = None
    # Declared camera pitch range (min, max) in rad, positive looking up; None
    # when undeclared. Methods receive it as an embodiment limit.
    pitch_range: Optional[tuple] = None
    # warn_only (historical episodes): a commanded pitch outside the range is executed and reported.
    # saturate_v1: every commanded absolute pitch target is clipped to the range before execution, for every
    # method (realtime_runner, absolute_target_pitch_saturation_v1); translation, yaw and timing are unchanged.
    pitch_enforcement: str = "warn_only"

    def __post_init__(self) -> None:
        for name in ("speed", "yaw_rate", "pitch_rate"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.body_radius is not None and (not np.isfinite(self.body_radius) or self.body_radius <= 0.0):
            raise ValueError("body_radius must be finite and positive")
        if self.pitch_range is not None:
            low, high = (float(x) for x in self.pitch_range)
            if not (np.isfinite([low, high]).all() and -np.pi / 2 <= low < high <= np.pi / 2):
                raise ValueError("pitch_range must satisfy -90 deg <= min < max <= 90 deg")
            self.pitch_range = (low, high)
        if self.pitch_enforcement not in ("warn_only", "saturate_v1"):
            raise ValueError("pitch_enforcement must be warn_only or saturate_v1")
        if self.pitch_enforcement == "saturate_v1" and self.pitch_range is None:
            raise ValueError("saturate_v1 requires a declared pitch range")

    def travel_time(self, start: CameraPose, end: CameraPose) -> float:
        """Time to move between poses; translation and rotation overlap."""

        distance = float(np.linalg.norm(end.position - start.position))
        return self.travel_time_along(distance, start, end)

    def travel_time_along(self, path_length: float, start: CameraPose, end: CameraPose) -> float:
        """Time to traverse a routed path of ``path_length`` between poses."""

        if not np.isfinite(path_length) or path_length < 0.0:
            raise ValueError("path_length must be finite and non-negative")
        if not np.isfinite(start.as_list() + end.as_list()).all():
            raise ValueError("motion endpoints must be finite")
        dyaw = abs(_wrap_angle(end.yaw - start.yaw))
        dpitch = abs(end.pitch - start.pitch)
        return max(path_length / self.speed, dyaw / self.yaw_rate, dpitch / self.pitch_rate)


def interpolate_pose(start: CameraPose, end: CameraPose, alpha: float) -> CameraPose:
    """Linear position interpolation with shortest-arc yaw."""

    alpha = float(np.clip(alpha, 0.0, 1.0))
    position = (1.0 - alpha) * start.position + alpha * end.position
    yaw = start.yaw + alpha * _wrap_angle(end.yaw - start.yaw)
    pitch = start.pitch + alpha * (end.pitch - start.pitch)
    return CameraPose.from_xyz_yaw_pitch(position, yaw=_wrap_angle(yaw), pitch=pitch)


@dataclass
class EpisodeSpec:
    """Everything that determines one benchmark episode besides the agent."""

    scene: DynamicSceneConfig
    seed: int = 0
    task: Optional[str] = None
    start_pose: Optional[List[float]] = None  # [x, y, z, yaw, pitch]; None = scene default
    motion: AgentMotionModel = field(default_factory=AgentMotionModel)
    max_captures: int = 20
    max_sim_time: float = 600.0  # seconds of scene time
    capture_cost: float = 0.5  # seconds charged per capture (shutter/hover)
    capture_interval: Optional[float] = None  # legacy: en-route frames share the agent budget
    reconstruction_interval: Optional[float] = None  # independent trajectory samples for evaluation
    # Protocol v3: deliver the reconstruction stream to the agent too, so its
    # planning inputs match what Tier-2 evaluation retrains on.
    stream_observations: bool = False
    # "none" is free flight charged for straight lines. "navmesh" uses
    # navmesh_horizontal_endpoints_v2: floor routing with horizontal endpoint
    # snap tolerance 1e-4m, charged for routed 3D length. Camera height remains
    # unconstrained; this is not full 3D swept-volume collision checking.
    collision: str = "none"
    provide_depth: bool = True  # ignored for methods whose manifest declines depth
    input_mode: str = "minimal"  # "minimal" | "all_gt" (pose, K, RGB, D)
    # Optional benchmark-owned macro grammar. Unlike an agent-level reward or
    # safety limit, this is applied to every UAV-macro method through the
    # runner-owned candidate table so comparisons remain action-budget fair.
    uav_min_translation_m: float = 0.0
    clock_mode: str = "sync_wall"
    # Opt-in actual-wall runtime settings, separate from historical clocks.
    realtime: Optional[Dict[str, Any]] = None
    # Protocol safeguard for implicit zero-motion actions when capture_cost=0.
    # This is an explicit benchmark parameter, not a measured physical period.
    minimum_action_time_s: float = 0.05
    # Optional offline reconstruction sensor; never delivered as evaluator poses.
    imu: Optional[SyntheticImuConfig] = None
    collision_config: Optional[Dict[str, Any]] = None
    collision_response: str = "prefix_cutoff_v1"
    # lookahead_stop_v1 only: the longest window (s) the platform checks the committed trajectory ahead every 0.05 s.
    collision_lookahead_s: float = 1.0
    # lookahead_stop_v1 only: the stop's braking deceleration along the committed trajectory (m/s^2).
    collision_brake_decel_m_s2: float = 2.5
    # lookahead_stop_v1 only: the reaction time T0 (s) of the stopping-distance window T0 + v / (2 a).
    collision_reaction_s: float = 0.3
    # Declared embodiment dynamics (YAML motion.dynamics, activebench.motion_dynamics.MotionDynamics); None keeps the
    # historical constant-rate kinematics. Kept off AgentMotionModel, whose AST the method port copies exactly.
    motion_dynamics: Optional[Any] = None

    def __post_init__(self) -> None:
        if self.input_mode not in ("minimal", "all_gt"):
            raise ValueError("input_mode must be 'minimal' or 'all_gt'")
        if self.clock_mode not in ("sync_wall", "motion_only", "realtime_wall_v1"):
            raise ValueError("clock_mode must be 'sync_wall', 'motion_only' or 'realtime_wall_v1'")
        if self.clock_mode == "realtime_wall_v1":
            from activebench.realtime_protocol import RealtimeConfig
            if self.realtime is not None and not isinstance(self.realtime, dict):
                raise ValueError("realtime settings must be an object")
            RealtimeConfig.from_dict(self.realtime or {})
        elif self.realtime is not None:
            raise ValueError("realtime settings require clock_mode='realtime_wall_v1'")
        for name in ("max_sim_time", "minimum_action_time_s"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if not isinstance(self.max_captures, (int, np.integer)) or self.max_captures <= 0:
            raise ValueError("max_captures must be a positive integer")
        if not np.isfinite(self.capture_cost) or self.capture_cost < 0.0:
            raise ValueError("capture_cost must be finite and non-negative")
        for name in ("capture_interval", "reconstruction_interval"):
            value = getattr(self, name)
            if value is not None and (not np.isfinite(value) or value <= 0.0):
                raise ValueError(f"{name} must be finite and positive")
        if self.collision_response not in COLLISION_RESPONSES:
            raise ValueError("invalid collision_response")
        if self.collision_response in ("reject_whole_action_v1", "lookahead_stop_v1") and (self.collision != "swept3d_v1" or self.clock_mode != "realtime_wall_v1"):
            raise ValueError(self.collision_response + " requires swept3d_v1 and realtime_wall_v1")
        if (isinstance(self.collision_lookahead_s, bool) or not isinstance(self.collision_lookahead_s, (int, float))
                or not 0. < float(self.collision_lookahead_s) <= 5.):
            raise ValueError("collision_lookahead_s must be in (0, 5] s")
        if self.collision_response != "lookahead_stop_v1" and float(self.collision_lookahead_s) != 1.:
            raise ValueError("collision_lookahead_s applies to lookahead_stop_v1 only")
        if (isinstance(self.collision_brake_decel_m_s2, bool) or not isinstance(self.collision_brake_decel_m_s2, (int, float))
                or not .5 <= float(self.collision_brake_decel_m_s2) <= 20.):
            raise ValueError("collision_brake_decel_m_s2 must be in [0.5, 20] m/s^2")
        if (isinstance(self.collision_reaction_s, bool) or not isinstance(self.collision_reaction_s, (int, float))
                or not .05 <= float(self.collision_reaction_s) <= float(self.collision_lookahead_s)):
            raise ValueError("collision_reaction_s must be in [0.05 s (the check period), collision_lookahead_s]")
        if self.collision_response != "lookahead_stop_v1" and float(self.collision_reaction_s) != .3:
            raise ValueError("collision_reaction_s applies to lookahead_stop_v1 only")
        if self.collision not in ("none", "navmesh", "swept3d_v1"):
            raise ValueError("collision must be 'none', 'navmesh' or 'swept3d_v1'")
        if self.collision == 'swept3d_v1':
            import copy
            import re
            if self.clock_mode != 'realtime_wall_v1':
                raise ValueError('swept3d_v1 requires realtime_wall_v1')
            config = self.collision_config
            required = {'proxy_path', 'proxy_sha256', 'body_radius_m', 'contact_margin_m'}
            if not isinstance(config, dict) or set(config) != required:
                raise ValueError('collision_config requires exactly proxy_path, proxy_sha256, body_radius_m, contact_margin_m')
            if not isinstance(config['proxy_path'], str) or not Path(config['proxy_path']).is_absolute():
                raise ValueError('collision proxy_path must be absolute')
            if not isinstance(config['proxy_sha256'], str) or not re.fullmatch(r'[0-9a-f]{64}', config['proxy_sha256']):
                raise ValueError('collision proxy_sha256 must be 64 lowercase hexadecimal digits')
            for key, positive in [('body_radius_m', True), ('contact_margin_m', False)]:
                value = config[key]
                if (type(value) not in (int, float) or not np.isfinite(value) or
                        (value <= 0 if positive else value < 0)):
                    raise ValueError('collision ' + key + ' has invalid dimensions')
            self.collision_config = copy.deepcopy(config)
        elif self.collision_config is not None:
            raise ValueError('collision_config requires swept3d_v1')
        if self.imu is not None and self.capture_interval is not None:
            raise ValueError("IMU recording requires reconstruction_interval, not legacy capture_interval")
        if self.imu is not None and self.reconstruction_interval is None:
            raise ValueError("IMU recording requires reconstruction_interval")
        if self.capture_interval is not None and self.reconstruction_interval is not None:
            raise ValueError("capture_interval and reconstruction_interval are mutually exclusive")
        if self.reconstruction_interval is not None:
            if self.reconstruction_interval <= 0.0:
                raise ValueError("reconstruction_interval must be positive")
            if self.capture_cost != 0.0 and self.clock_mode == "motion_only":
                raise ValueError(
                    "legacy motion_only uniform-time reconstruction requires capture_cost=0"
                )
        if self.motion.pitch_enforcement == "saturate_v1":
            if self.clock_mode != "realtime_wall_v1":
                raise ValueError("saturate_v1 requires realtime_wall_v1")
            dynamics = self.motion_dynamics
            model = dynamics.get("model") if isinstance(dynamics, dict) else getattr(dynamics, "model", None)
            if dynamics is not None and model != "jerk_limited_bspline_v4":
                raise ValueError("saturate_v1 with motion.dynamics needs jerk_limited_bspline_v4 (its hard pitch bounds)")
        if self.stream_observations and self.reconstruction_interval is None:
            raise ValueError(
                "stream_observations delivers the reconstruction stream, so "
                "reconstruction_interval must be set"
            )
        if not np.isfinite(self.uav_min_translation_m) or self.uav_min_translation_m < 0.0:
            raise ValueError("uav_min_translation_m must be finite and non-negative")
        if self.motion_dynamics is not None:
            self._check_motion_dynamics()

    def _check_motion_dynamics(self) -> None:
        from activebench.motion_dynamics import MotionDynamics
        if isinstance(self.motion_dynamics, dict):
            self.motion_dynamics = MotionDynamics.from_dict(self.motion_dynamics)
        dynamics = self.motion_dynamics
        if not isinstance(dynamics, MotionDynamics):
            raise ValueError("motion_dynamics must be a MotionDynamics declaration")
        if self.clock_mode != "realtime_wall_v1":
            raise ValueError("motion.dynamics requires realtime_wall_v1")
        if self.collision == "navmesh":
            raise ValueError("motion.dynamics does not support navmesh routes (corners inside a leg)")
        if self.collision_response == "reject_whole_action_v1":
            raise ValueError("motion.dynamics does not support reject_whole_action_v1 (nominal-schedule preflight)")
        if self.collision_response == "lookahead_stop_v1":
            from activebench.collision_motion import LOOKAHEAD_CHECK_PERIOD_S
            if float(self.collision_brake_decel_m_s2) != dynamics.A:
                raise ValueError("collision_brake_decel_m_s2 must equal motion.dynamics max_acceleration_m_s2")
            if float(self.collision_reaction_s) < dynamics.tau + LOOKAHEAD_CHECK_PERIOD_S - 1e-12:
                raise ValueError("collision_reaction_s must be at least motion.dynamics control_delay_s + 0.05 s")

    @classmethod
    def from_yaml(cls, path: Path) -> "EpisodeSpec":
        from activebench.configuration import load_yaml
        payload = load_yaml(path)
        return cls.from_dict(payload)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "EpisodeSpec":
        # Portable configs write ${ACTIVEBENCH_ROOT}/... style paths; expand them
        # here too (not only in load_yaml) so every caller that validates or runs
        # an in-memory payload sees the same absolute paths. Unresolved
        # variables raise. The payload itself is not modified.
        from activebench.configuration import expand_values
        payload = expand_values(payload)
        habitat = HabitatEnvConfig(**payload["habitat"])
        distractors = [DistractorSpec.from_dict(d) for d in payload.get("distractors", [])]
        scene = DynamicSceneConfig(
            habitat=habitat,
            distractors=distractors,
            trajectory_seed=int(payload.get("trajectory_seed", payload.get("seed", 0))),
            humans=[HumanSpec.from_dict(h) for h in payload.get("humans", [])],
        )
        motion_cfg = payload.get("motion", {})
        motion = AgentMotionModel(
            speed=float(motion_cfg.get("speed", 0.5)),
            yaw_rate=np.deg2rad(float(motion_cfg.get("yaw_rate_deg", 60.0))),
            pitch_rate=np.deg2rad(float(motion_cfg.get("pitch_rate_deg", 60.0))),
            body_radius=None if motion_cfg.get("body_radius_m") is None else float(motion_cfg["body_radius_m"]),
            pitch_range=_pitch_range(motion_cfg),
            pitch_enforcement=str(motion_cfg.get("pitch_enforcement", "warn_only")),
        )
        dynamics = motion_cfg.get("dynamics")
        if dynamics is not None:
            from activebench.motion_dynamics import MotionDynamics
            dynamics = MotionDynamics.from_dict(dynamics)
        episode = payload.get("episode", {})
        # Old configs carry an "eval" block for the removed per-episode eval
        # sets; it is deliberately ignored (shared eval sets replaced them).
        return cls(
            scene=scene,
            seed=int(payload.get("seed", 0)),
            task=payload.get("task"),
            start_pose=payload.get("start_pose"),
            motion=motion,
            max_captures=int(episode.get("max_captures", 20)),
            max_sim_time=float(episode.get("max_sim_time", 600.0)),
            capture_cost=float(episode.get("capture_cost", 0.5)),
            capture_interval=episode.get("capture_interval"),
            reconstruction_interval=episode.get("reconstruction_interval"),
            stream_observations=bool(episode.get("stream_observations", False)),
            collision=str(episode.get("collision", "none")),
            collision_config=episode.get("collision_config"),
            collision_response=episode.get("collision_response", "prefix_cutoff_v1"),
            collision_lookahead_s=episode.get("collision_lookahead_s", 1.0),
            collision_brake_decel_m_s2=episode.get("collision_brake_decel_m_s2",
                                                   2.5 if dynamics is None else dynamics.A),
            collision_reaction_s=episode.get("collision_reaction_s", 0.3),
            provide_depth=bool(episode.get("provide_depth", True)),
            input_mode=str(episode.get("input_mode", "minimal")),
            uav_min_translation_m=float(episode.get("uav_min_translation_m", 0.0)),
            clock_mode=str(episode.get("clock_mode", "sync_wall")),
            realtime=episode.get("realtime"),
            minimum_action_time_s=float(episode.get("minimum_action_time_s", 0.05)),
            imu=SyntheticImuConfig(**payload["imu"]) if payload.get("imu") is not None else None,
            motion_dynamics=dynamics,
        )

    def resolved_start_pose(self, default: CameraPose) -> CameraPose:
        pose = default
        if self.start_pose is not None:
            values = list(self.start_pose)
            pose = CameraPose.from_xyz_yaw_pitch(values[:3], yaw=float(values[3]), pitch=float(values[4]))
        if self.motion.pitch_enforcement == "saturate_v1":
            low, high = self.motion.pitch_range
            if not np.isfinite(pose.pitch) or not low - 1e-9 <= pose.pitch <= high + 1e-9:
                raise ValueError("initial pitch is outside the enforced pitch range")
        return pose
