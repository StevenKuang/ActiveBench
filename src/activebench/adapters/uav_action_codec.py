"""Versioned UAV action-chunk decoder for the ActiveBench virtual camera rig.

The Pi0.5 model emits an *incremental* action chunk.  ActiveBench's
``AgentAction.trajectory(..., frame="camera")`` instead expects every waypoint
to be expressed relative to the pose at which the decision was made.  This
module bridges those two meanings without importing OpenPI or loading a model.

The v0.1 codec deliberately targets the benchmark's virtual camera rig, not a
physical aircraft.  Translation uses the decision camera's OpenCV axes
(``right, down, forward``), while yaw and pitch rotate that camera.  A future
flight adapter must allocate these commands between an airframe and its
independent gimbal using calibrated extrinsics and controller limits.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from activebench.api import AgentAction, MethodInfo, Observation
from activebench.common.camera import CameraPose
from activebench.convention import pose_to_c2w_cv


UAV_ACTION_DIM = 6
"""Physical post-normalization action layout: dx, dy, dz, dyaw, dpitch, stop."""


@dataclass(frozen=True)
class UavActionCodecConfig:
    """Limits and execution semantics for one versioned UAV action codec.

    The defaults match ActiveBench's standard kinematic rates (0.5 m/s and
    60 deg/s) at a nominal 2 Hz policy-control rate.  The runner still charges
    time from its motion model; ``control_period_s`` is a contract check for
    the policy/data interface rather than a second clock.
    """

    control_period_s: float = 0.5
    max_translation_m: float = 0.25
    max_yaw_rad: float = float(np.deg2rad(30.0))
    max_pitch_rad: float = float(np.deg2rad(30.0))
    execute_prefix_steps: int = 4
    stop_threshold: float = 0.5

    def __post_init__(self) -> None:
        if self.control_period_s <= 0.0:
            raise ValueError("control_period_s must be positive")
        if self.max_translation_m <= 0.0:
            raise ValueError("max_translation_m must be positive")
        if self.max_yaw_rad <= 0.0 or self.max_pitch_rad <= 0.0:
            raise ValueError("angular limits must be positive")
        if self.execute_prefix_steps <= 0:
            raise ValueError("execute_prefix_steps must be positive")
        if not 0.0 <= self.stop_threshold <= 1.0:
            raise ValueError("stop_threshold must be in [0, 1]")

    def nominal_rates(self) -> Dict[str, float]:
        """Return the motion rates implied by one bounded policy step."""

        return {
            "translation_mps": self.max_translation_m / self.control_period_s,
            "yaw_radps": self.max_yaw_rad / self.control_period_s,
            "pitch_radps": self.max_pitch_rad / self.control_period_s,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": "uav-camera-rig-v0.1",
            "control_period_s": self.control_period_s,
            "max_translation_m": self.max_translation_m,
            "max_yaw_rad": self.max_yaw_rad,
            "max_pitch_rad": self.max_pitch_rad,
            "execute_prefix_steps": self.execute_prefix_steps,
            "stop_threshold": self.stop_threshold,
        }


@dataclass
class DecodedUavAction:
    """Codec result retained for execution logging and later policy debugging."""

    action: AgentAction
    applied_deltas: np.ndarray
    stop_requested: bool
    clipped: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action.to_dict(),
            "applied_deltas": self.applied_deltas.tolist(),
            "stop_requested": self.stop_requested,
            "clipped": self.clipped,
        }


class UavActionChunkCodec:
    """Decode physical incremental UAV chunks into an ActiveBench action.

    Input must be an ``[H, 6]`` numeric array after the model's own action
    normalizer has converted it to metres/radians.  A stop value at or above
    ``stop_threshold`` ends the prefix *before* that row; a stop in the first
    row produces ``AgentAction.done()``.  Chunks are otherwise truncated to
    ``execute_prefix_steps`` before replanning.
    """

    def __init__(self, config: Optional[UavActionCodecConfig] = None) -> None:
        self.config = config or UavActionCodecConfig()

    def decode(self, chunk: Union[Sequence[Sequence[float]], np.ndarray]) -> DecodedUavAction:
        values = np.asarray(chunk, dtype=np.float64)
        if values.ndim != 2 or values.shape[1:] != (UAV_ACTION_DIM,):
            raise ValueError(
                "UAV action chunk must have shape [H, 6] for "
                "(dx, dy, dz, dyaw, dpitch, stop)"
            )
        if values.shape[0] == 0:
            raise ValueError("UAV action chunk must contain at least one step")
        if not np.isfinite(values).all():
            raise ValueError("UAV action chunk must contain only finite values")

        prefix = values[: self.config.execute_prefix_steps]
        stop_indices = np.flatnonzero(prefix[:, 5] >= self.config.stop_threshold)
        stop_requested = bool(stop_indices.size)
        execute_count = int(stop_indices[0]) if stop_requested else len(prefix)
        raw_deltas = prefix[:execute_count, :5]
        applied, clipped = self._clip_deltas(raw_deltas)

        if not len(applied):
            return DecodedUavAction(
                action=AgentAction.done(),
                applied_deltas=applied,
                stop_requested=stop_requested,
                clipped=clipped,
            )

        # ``resolve_action_frame`` resolves every waypoint against the single
        # decision pose, therefore convert temporal increments to cumulative
        # relative targets before constructing the trajectory.
        cumulative = np.cumsum(applied, axis=0)
        waypoints = [
            CameraPose.from_xyz_yaw_pitch(row[:3], yaw=float(row[3]), pitch=float(row[4]))
            for row in cumulative
        ]
        return DecodedUavAction(
            action=AgentAction.trajectory(waypoints, capture_mode="last", frame="camera"),
            applied_deltas=applied,
            stop_requested=stop_requested,
            clipped=clipped,
        )

    def _clip_deltas(self, deltas: np.ndarray) -> Tuple[np.ndarray, bool]:
        applied = np.asarray(deltas, dtype=np.float64).copy()
        if not len(applied):
            return applied, False

        translation_norms = np.linalg.norm(applied[:, :3], axis=1)
        scales = np.ones_like(translation_norms)
        too_large = translation_norms > self.config.max_translation_m
        scales[too_large] = self.config.max_translation_m / translation_norms[too_large]
        applied[:, :3] *= scales[:, None]

        before_angles = applied[:, 3:5].copy()
        applied[:, 3] = np.clip(applied[:, 3], -self.config.max_yaw_rad, self.config.max_yaw_rad)
        applied[:, 4] = np.clip(applied[:, 4], -self.config.max_pitch_rad, self.config.max_pitch_rad)
        clipped = bool(too_large.any() or not np.array_equal(before_angles, applied[:, 3:5]))
        return applied, clipped


def _wrapped_angle(delta: float) -> float:
    """Return the shortest signed angle difference in ``[-pi, pi)``."""

    return float((delta + np.pi) % (2.0 * np.pi) - np.pi)


def world_trajectory_to_uav_chunk(
    decision_pose: CameraPose,
    waypoints: Sequence[CameraPose],
    config: Optional[UavActionCodecConfig] = None,
) -> np.ndarray:
    """Compress a world-frame path into one bounded UAV action-chunk prefix.

    R3CON plans a dense world-frame path (about 5 cm / 0.1 rad samples), while
    the UAV action contract is a short sequence of bounded incremental camera
    commands.  This helper accumulates the dense path until one command limit
    is reached, emits that bounded increment, and then replans after at most
    ``execute_prefix_steps`` commands.  Positions are expressed in the
    *decision* camera's OpenCV axes, precisely the convention consumed by
    :class:`UavActionChunkCodec`.

    It intentionally does not invent a stop action: a planner path with no
    observable displacement yields an empty chunk and the caller chooses the
    appropriate terminal/recovery behavior.
    """

    config = config or UavActionCodecConfig()
    if not waypoints:
        return np.zeros((0, UAV_ACTION_DIM), dtype=np.float64)

    initial_rotation = pose_to_c2w_cv(decision_pose)[:3, :3]
    initial_position = np.asarray(decision_pose.position, dtype=np.float64)
    targets: List[np.ndarray] = []
    previous_world_yaw = float(decision_pose.yaw)
    accumulated_yaw = 0.0
    for waypoint in waypoints:
        accumulated_yaw += _wrapped_angle(float(waypoint.yaw) - previous_world_yaw)
        previous_world_yaw = float(waypoint.yaw)
        relative_position = initial_rotation.T @ (
            np.asarray(waypoint.position, dtype=np.float64) - initial_position
        )
        targets.append(
            np.array(
                [
                    relative_position[0],
                    relative_position[1],
                    relative_position[2],
                    accumulated_yaw,
                    float(waypoint.pitch) - float(decision_pose.pitch),
                ],
                dtype=np.float64,
            )
        )

    commands: List[np.ndarray] = []
    emitted_target = np.zeros(5, dtype=np.float64)
    epsilon = 1e-9

    def _exceeds_limit(delta: np.ndarray) -> bool:
        return bool(
            np.linalg.norm(delta[:3]) > config.max_translation_m + epsilon
            or abs(delta[3]) > config.max_yaw_rad + epsilon
            or abs(delta[4]) > config.max_pitch_rad + epsilon
        )

    for target in targets:
        while len(commands) < config.execute_prefix_steps:
            delta = target - emitted_target
            if not _exceeds_limit(delta):
                break
            fractions = [1.0]
            translation_norm = float(np.linalg.norm(delta[:3]))
            if translation_norm > config.max_translation_m:
                fractions.append(config.max_translation_m / translation_norm)
            if abs(delta[3]) > config.max_yaw_rad:
                fractions.append(config.max_yaw_rad / abs(delta[3]))
            if abs(delta[4]) > config.max_pitch_rad:
                fractions.append(config.max_pitch_rad / abs(delta[4]))
            command = delta * min(fractions)
            commands.append(command)
            emitted_target += command
        if len(commands) >= config.execute_prefix_steps:
            break

    if len(commands) < config.execute_prefix_steps:
        residual = targets[-1] - emitted_target
        if np.linalg.norm(residual[:3]) > epsilon or np.max(np.abs(residual[3:])) > epsilon:
            # The residual is strictly within all limits because the loop
            # above emitted every preceding full-size segment.
            commands.append(residual)

    if not commands:
        return np.zeros((0, UAV_ACTION_DIM), dtype=np.float64)
    chunk = np.zeros((len(commands), UAV_ACTION_DIM), dtype=np.float64)
    chunk[:, :5] = np.asarray(commands, dtype=np.float64)
    return chunk


@dataclass(frozen=True)
class UavMacroCandidate:
    """One named, camera-frame action-chunk offered by the benchmark runner."""

    name: str
    chunk: np.ndarray

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "chunk": self.chunk.tolist()}


def calibrated_uav_macro_candidates(
    config: Optional[UavActionCodecConfig] = None,
) -> Tuple[UavMacroCandidate, ...]:
    """Return the initial benchmark-owned, symmetric planar macro set.

    These eight chunks share exact bounds and horizon. The two in-place sweeps
    retain the MAGICIAN-inspired acquisition primitive; four planar directions
    avoid a forward-only dead end at a wall; and two joint forward-plus-sweep
    actions test coupled motion/viewpoint changes. Vertical and pitch macros
    are deliberately deferred until this minimal causal probe is calibrated.
    """

    config = config or UavActionCodecConfig()
    step_count = config.execute_prefix_steps

    def chunk(translation_x: float, translation_z: float, yaw: float) -> np.ndarray:
        values = np.zeros((step_count, UAV_ACTION_DIM), dtype=np.float64)
        values[:, 0] = translation_x
        values[:, 2] = translation_z
        values[:, 3] = yaw
        return values

    return (
        UavMacroCandidate("sweep_left", chunk(0.0, 0.0, config.max_yaw_rad)),
        UavMacroCandidate("sweep_right", chunk(0.0, 0.0, -config.max_yaw_rad)),
        UavMacroCandidate("forward", chunk(0.0, config.max_translation_m, 0.0)),
        UavMacroCandidate("backward", chunk(0.0, -config.max_translation_m, 0.0)),
        UavMacroCandidate("strafe_left", chunk(-config.max_translation_m, 0.0, 0.0)),
        UavMacroCandidate("strafe_right", chunk(config.max_translation_m, 0.0, 0.0)),
        UavMacroCandidate(
            "forward_sweep_left", chunk(0.0, config.max_translation_m, config.max_yaw_rad)
        ),
        UavMacroCandidate(
            "forward_sweep_right", chunk(0.0, config.max_translation_m, -config.max_yaw_rad)
        ),
    )


class FixedUavChunkAgent:
    """Model-free smoke agent that exercises the UAV action-codec boundary.

    It exists solely for the first headless integration gate: a supplied list
    of action chunks is decoded exactly as a future OpenPI worker's output
    would be.  It reads no privileged pose, depth, or evaluator truth and is
    not a reconstruction baseline.
    """

    def __init__(
        self,
        action_chunks: Sequence[Sequence[Sequence[float]]],
        codec_config: Optional[UavActionCodecConfig] = None,
        name: str = "uav-codec-smoke",
        needs_depth: bool = False,
    ) -> None:
        if not action_chunks:
            raise ValueError("uav-codec-smoke requires at least one action chunk")
        self._chunks = [np.asarray(chunk, dtype=np.float64) for chunk in action_chunks]
        self._codec = UavActionChunkCodec(codec_config)
        self._name = name
        self._needs_depth = bool(needs_depth)
        self._index = 0
        self.decoded_actions: List[DecodedUavAction] = []

    def info(self) -> MethodInfo:
        return MethodInfo(
            name=self._name,
            needs_depth=self._needs_depth,
            action_space="free",
            pose_access="none",
        )

    def reset(self, seed: int, task: Optional[str] = None) -> None:
        del seed, task
        self._index = 0
        self.decoded_actions = []

    def act(self, observation: Observation) -> AgentAction:
        del observation
        if self._index >= len(self._chunks):
            return AgentAction.done()
        decoded = self._codec.decode(self._chunks[self._index])
        self._index += 1
        self.decoded_actions.append(decoded)
        return decoded.action


class RandomUavChunkAgent:
    """Reproducible random baseline under the exact UAV chunk limits.

    It samples one of the calibration action grammars per decision: an
    orientation sweep, straight translation, or joint translation+yaw.  It
    deliberately receives neither pose nor depth; the benchmark runner stops
    it at the common time/capture budget.
    """

    def __init__(
        self,
        seed: int = 0,
        seed_offset: int = 0,
        codec_config: Optional[UavActionCodecConfig] = None,
    ) -> None:
        self._seed = int(seed)
        self._seed_offset = int(seed_offset)
        self._rng = np.random.default_rng(self._seed + self._seed_offset)
        self._codec = UavActionChunkCodec(codec_config)

    def info(self) -> MethodInfo:
        return MethodInfo(
            name="uav-chunk-random",
            needs_depth=False,
            action_space="uav_macro",
            pose_access="none",
        )

    def reset(self, seed: int, task: Optional[str] = None) -> None:
        del task
        self._rng = np.random.default_rng(int(seed) + self._seed_offset)

    def act(self, observation: Observation) -> AgentAction:
        candidates = observation.action_candidates
        if candidates:
            chunk = np.asarray(
                candidates[int(self._rng.integers(0, len(candidates)))]["chunk"],
                dtype=np.float64,
            )
        else:
            # Keeps this small baseline usable in codec-only unit tests. Real
            # candidate-matched runs always receive runner-filtered candidates.
            macro_set = calibrated_uav_macro_candidates(self._codec.config)
            candidate = macro_set[int(self._rng.integers(0, len(macro_set)))]
            chunk = candidate.chunk
        return self._codec.decode(chunk).action
