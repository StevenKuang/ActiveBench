"""Stepwise, terminal-reward environment for active-reconstruction RL.

This is deliberately a small ActiveBench-native interface, not a Gym or PPO
implementation.  It lets a trainer propose a physical UAV action chunk,
executes the already-versioned camera-rig codec, and returns zero reward until
the episode ends.  Only then may a terminal evaluator retrain and score the
reconstruction.  Thus a future GenNBV-inspired policy can reuse temporal
observation/action state and PPO without inheriting GenNBV's privileged
geometry, semantic state, or ground-truth coverage reward.

The default policy observation has no ground-truth pose.  The reward evaluator
is intentionally outside the observation path, so held-out evaluation imagery
or reconstruction truth cannot be made visible to the policy by accident.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Protocol, Sequence, runtime_checkable

import numpy as np

from activebench.adapters.uav_action_codec import (
    UavActionChunkCodec,
    UavActionCodecConfig,
)
from activebench.api import ActionKind, MethodInfo, Observation, mask_observation_pose, resolve_action_frame
from activebench.common.io import ensure_dir, save_json
from activebench.episode import EpisodeSpec
from activebench.runner import EpisodeRunner, EpisodeState
from activebench.sim import DynamicSceneSim


@dataclass(frozen=True)
class TerminalReward:
    """The only reward emitted by the initial reconstruction-RL pilot."""

    value: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class TerminalRewardEvaluator(Protocol):
    """Score a finalized episode without exposing evaluator data to a policy."""

    def evaluate(self, episode_dir: Path, manifest: Dict[str, Any]) -> TerminalReward:
        ...


class EpisodeValidityError(RuntimeError):
    """A rollout cannot be used as an RL reward-training sample."""


def validate_terminal_reward_episode(
    episode_dir: Path, manifest: Dict[str, Any]
) -> Dict[str, Any]:
    """Reject simulator-invalid streams before an expensive reward retrain.

    A current navmesh episode may finish a command with a rotation-only
    fallback, and Habitat can render an all-zero frame when a fixed action
    program leaves the valid scene.  Neither is useful policy evidence: a
    reconstruction score would teach the policy about a simulator failure,
    rather than about active reconstruction.  This guard is deliberately
    narrow: it rejects only explicit navmesh failures and all-zero RGB frames,
    not legitimate dark imagery or low-quality reconstructions.
    """

    episode_dir = Path(episode_dir)
    clock = manifest.get("clock") or {}
    if manifest.get("collision") == "navmesh" and int(clock.get("unreachable_targets", 0)):
        raise EpisodeValidityError(
            "terminal reward rejected: navmesh reported %d unreachable target(s)"
            % int(clock["unreachable_targets"])
        )
    reconstruction = manifest.get("reconstruction") or {}
    transforms_name = reconstruction.get("transforms")
    if not transforms_name:
        raise EpisodeValidityError("terminal reward rejected: missing reconstruction stream")
    import json
    from PIL import Image

    payload = json.loads((episode_dir / transforms_name).read_text())
    frames = payload.get("frames") or []
    if len(frames) < 3:
        raise EpisodeValidityError(
            "terminal reward rejected: reconstruction stream has only %d frame(s)" % len(frames)
        )
    zero_frames = []
    for index, frame in enumerate(frames):
        image_path = episode_dir / frame["file_path"]
        pixels = np.asarray(Image.open(image_path))
        if not np.any(pixels):
            zero_frames.append(index)
    if zero_frames:
        raise EpisodeValidityError(
            "terminal reward rejected: all-zero reconstruction RGB frame(s) %s"
            % zero_frames
        )
    return {
        "status": "valid",
        "num_stream_frames": len(frames),
        "unreachable_targets": int(clock.get("unreachable_targets", 0)),
    }


@dataclass
class StandardizedTerminalPSNR:
    """Terminal reward backed by the existing retrain-and-held-out-PSNR path.

    ``eval_set_dir`` must be a train-only reward split for learning.  It must
    not point to the six-view / severe-clean set retained for final reporting.
    Keeping this requirement in the constructor makes the split a visible,
    versioned part of any future training command.
    """

    surface_samples_path: Path
    eval_set_dir: Path
    retrain_config: Any

    def __post_init__(self) -> None:
        self.surface_samples_path = Path(self.surface_samples_path)
        self.eval_set_dir = Path(self.eval_set_dir)

    def evaluate(self, episode_dir: Path, manifest: Dict[str, Any]) -> TerminalReward:
        validity = validate_terminal_reward_episode(episode_dir, manifest)
        # Importing this only at terminal evaluation keeps CPU-only interface
        # tests free of the gsplat/Torch reconstruction dependencies.
        from activebench.eval.retrain import run_retrain_eval

        result = run_retrain_eval(
            Path(episode_dir),
            self.surface_samples_path,
            config=self.retrain_config,
            eval_set_dir=self.eval_set_dir,
        )
        psnr = float(result["appearance_per_stratum"]["all"]["psnr"])
        return TerminalReward(
            value=psnr,
            metadata={
                "metric": "heldout_psnr",
                "eval_set_dir": str(self.eval_set_dir),
                "retrain_run": result.get("run_name"),
                "retrain_backend": result.get("backend"),
                "episode_validity": validity,
            },
        )


@dataclass
class RLStep:
    """One stepwise transition, independent of a particular RL library."""

    observation: Observation
    reward: float
    terminated: bool
    info: Dict[str, Any] = field(default_factory=dict)


class ActiveReconstructionRLEnv:
    """Execute pose-free UAV action chunks and emit a terminal reward only.

    The caller owns policy inference and any temporal buffer.  This class owns
    the simulator clock, recorded reconstruction stream, action audit log, and
    terminal evaluation boundary.  It is intentionally compatible with a
    later Gym/SB3 wrapper without making Gym a dependency of this first gate.
    """

    def __init__(
        self,
        spec: EpisodeSpec,
        out_root: Path,
        reward_evaluator: TerminalRewardEvaluator,
        codec_config: Optional[UavActionCodecConfig] = None,
        sim: Optional[DynamicSceneSim] = None,
        name: str = "rl-terminal-psnr-pilot",
        needs_depth: bool = False,
        pose_access: str = "none",
    ) -> None:
        if spec.reconstruction_interval is None:
            raise ValueError(
                "active reconstruction RL requires reconstruction_interval so "
                "the terminal evaluator receives a recorded stream"
            )
        self.spec = spec
        self.out_root = ensure_dir(Path(out_root)).resolve()
        self.reward_evaluator = reward_evaluator
        self.codec = UavActionChunkCodec(codec_config)
        self.info = MethodInfo(
            name=name,
            needs_depth=needs_depth,
            action_space="free",
            pose_access=pose_access,
        )
        self._sim = sim
        self._owns_sim = sim is None
        self._episode_index = 0
        self._runner: Optional[EpisodeRunner] = None
        self._state: Optional[EpisodeState] = None
        self._observation: Optional[Observation] = None
        self._episode_dir: Optional[Path] = None
        self._terminated = True
        self._closed = False

    @property
    def episode_dir(self) -> Path:
        if self._episode_dir is None:
            raise RuntimeError("reset() has not been called")
        return self._episode_dir

    def reset(self) -> Observation:
        """Start a fresh episode and return the policy-visible observation."""

        if self._closed:
            raise RuntimeError("environment is closed")
        if self._sim is None:
            self._sim = DynamicSceneSim(self.spec.scene)
        episode_dir = self.out_root / ("episode_%06d" % self._episode_index)
        self._episode_index += 1
        self._runner = EpisodeRunner(self.spec, self._sim, episode_dir)
        self._episode_dir = self._runner.out_dir
        self._state = EpisodeState(
            pose=self.spec.resolved_start_pose(self._sim.start_pose())
        )
        if self.spec.collision == "navmesh":
            self._sim.set_navigation_anchor(self._state.pose.position)
        self._observation = self._runner._capture(self._state, self.info.needs_depth)
        if self.spec.reconstruction_interval is not None:
            self._runner._capture_reconstruction(
                self._state, self._state.pose, 0.0, self.info.needs_depth
            )
            # The initial stream sample duplicates the first observation and
            # matches EpisodeRunner.run's normal episode convention.
            self._state.pending_stream.clear()
            self._state.next_reconstruction_time = self.spec.reconstruction_interval
        self._terminated = False
        return self._policy_observation()

    def step(self, action_chunk: Sequence[Sequence[float]]) -> RLStep:
        """Execute one physical ``[H, 6]`` action chunk.

        Intermediate rewards are identically zero.  A stop bit, exhausted
        time/capture budget, or an already exhausted post-motion budget ends
        the episode and invokes the terminal evaluator exactly once.
        """

        if self._terminated:
            raise RuntimeError("episode is terminated; call reset() before step()")
        runner, state = self._require_active_episode()
        if not state.budget_left(self.spec):
            return self._finish("budget")

        values = np.asarray(action_chunk, dtype=np.float64)
        decoded = self.codec.decode(values)
        raw_action = decoded.action
        action = resolve_action_frame(raw_action, state.pose)
        state.action_log.append(
            {
                "step": int(self._observation.step),
                "time": float(state.time),
                "decision_pose": state.pose.as_list(),
                # Policy inference is outside this library-neutral environment;
                # trainers should report wall time around their own inference.
                "planning_wall_time_s": 0.0,
                "raw_action": raw_action.to_dict(),
                "resolved_action": action.to_dict(),
                "raw_uav_action_chunk": values.tolist(),
                "uav_codec": decoded.to_dict(),
            }
        )

        if action.kind == ActionKind.DONE:
            return self._finish("stop")

        targets = [action.target] if action.kind == ActionKind.MOVE_TO else action.waypoints
        for index, target in enumerate(targets):
            runner._move_segment(state, target, self.info.needs_depth)
            if not state.budget_left(self.spec):
                return self._finish("budget")
            if action.capture_mode == "all" or index == len(targets) - 1:
                self._observation = runner._capture(state, self.info.needs_depth)

        if decoded.stop_requested or not state.budget_left(self.spec):
            return self._finish("stop" if decoded.stop_requested else "budget")
        return RLStep(
            observation=self._policy_observation(),
            reward=0.0,
            terminated=False,
            info={"episode_dir": str(self.episode_dir)},
        )

    def close(self) -> None:
        if self._closed:
            return
        if self._owns_sim and self._sim is not None:
            self._sim.close()
        self._closed = True

    def _require_active_episode(self):
        if self._runner is None or self._state is None or self._observation is None:
            raise RuntimeError("reset() must be called before step()")
        return self._runner, self._state

    def _policy_observation(self) -> Observation:
        if self._observation is None:
            raise RuntimeError("reset() must be called before obtaining an observation")
        return (
            self._observation
            if self.info.pose_access != "none"
            else mask_observation_pose(self._observation)
        )

    def _finish(self, reason: str) -> RLStep:
        runner, state = self._require_active_episode()
        manifest = runner.finalize(state, self.info)
        terminal_reward = self.reward_evaluator.evaluate(self.episode_dir, manifest)
        manifest["rl_terminal_reward"] = {
            "value": float(terminal_reward.value),
            "metadata": terminal_reward.metadata,
            "reason": reason,
        }
        save_json(self.episode_dir / "manifest.json", manifest)
        self._terminated = True
        return RLStep(
            observation=self._policy_observation(),
            reward=float(terminal_reward.value),
            terminated=True,
            info={
                "episode_dir": str(self.episode_dir),
                "terminal_reason": reason,
                "terminal_reward": terminal_reward.metadata,
            },
        )
