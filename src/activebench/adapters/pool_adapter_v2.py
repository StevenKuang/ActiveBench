"""Candidate-pool adapter revision for the pool selectors (GAVIS, FisherRF): view directions inside the declared pitch range.

GAVIS and FisherRF are view selectors; their candidate sets are authored by ActiveBench's local pool
(``activebench.baselines.PoolNBVAgent``: positions in observed free space within 2 m, isotropic directions). The
pool clipped pitch to +/-85 deg only. The platform measures, but does not enforce, the declared pitch limits
(-90..+25 deg); methods are responsible for staying inside them.

H200 repeat 1: 17 of 75 executed GAVIS NBVs, and about 35% of FisherRF's, pitched up 25-77 deg. These are views
that the declared drone cannot take (audit 2026-11-09).

This revision takes the declared ``min_pitch_rad`` / ``max_pitch_rad`` from the embodiment handshake
(``configure_embodiment``) and samples directions isotropically, rejecting those outside that range. That is the
same distribution truncated to the envelope. The selector still scores the candidates and takes its own argmax;
nothing else changes.
"""

from dataclasses import dataclass, field, fields
from typing import List, Optional, Tuple

import numpy as np

from activebench.api import Observation
from activebench.baselines import PoolNBVAgent
from activebench.common.camera import CameraPose

PITCH_FIELDS = ("min_pitch_rad", "max_pitch_rad")


@dataclass
class PitchEnvelopePoolAgent(PoolNBVAgent):
    _pitch_range: Optional[Tuple[float, float]] = field(default=None, repr=False)

    @classmethod
    def from_pool(cls, agent: PoolNBVAgent):
        if agent.pool_mode != "local":
            raise ValueError("the pitch envelope applies to the local candidate pool")
        return cls(**{f.name: getattr(agent, f.name) for f in fields(PoolNBVAgent) if f.init and not f.name.startswith("_")})

    def info(self):
        from dataclasses import replace
        return replace(super().info(), protocol="provided_candidates_decision_frames_pitch_envelope_v1")

    def configure_embodiment(self, limits):
        """Embodiment handshake: returns the fields this agent consumes (the declared pitch range)."""
        if not all(name in limits for name in PITCH_FIELDS):
            return []
        low, high = float(limits["min_pitch_rad"]), float(limits["max_pitch_rad"])
        if not (np.isfinite(low) and np.isfinite(high) and low < high):
            raise ValueError("declared pitch range must be finite and ordered")
        self._pitch_range = (low, high)
        return list(PITCH_FIELDS)

    def _local_candidates(self, observation: Observation) -> List[CameraPose]:
        if self._pitch_range is None:
            return super()._local_candidates(observation)
        from activebench.free_space import sample_view_directions

        positions = self._tracker.candidate_positions(
            observation.pose.position, self.radius, self.sample_num, self._rng
        )
        if len(positions) == 0:
            positions = np.tile(observation.pose.position, (self.sample_num, 1))
        low, high = self._pitch_range
        yaws, pitches = [], []
        while len(yaws) < len(positions):
            yaw, pitch = sample_view_directions(len(positions), self._rng)
            keep = (pitch >= low) & (pitch <= high)
            yaws.extend(yaw[keep].tolist())
            pitches.extend(pitch[keep].tolist())
        return [
            CameraPose.from_xyz_yaw_pitch(positions[i], yaw=float(yaws[i]), pitch=float(pitches[i]))
            for i in range(len(positions))
        ]
