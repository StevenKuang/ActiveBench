"""Continuous-time XZ clearance for existing constant-3D-speed patrols.

This is an offline authoring oracle, not a runtime trajectory implementation.
All turning times from both paths partition the shared horizon. Relative XZ
motion is affine on each interval, so its minimum distance is analytic rather
than inferred from sampled frames. Body envelopes and static/start checks are
the caller's separate responsibilities.
"""
from __future__ import annotations

import copy
from collections.abc import Mapping
import math
import operator

import numpy as np


_LD = np.longdouble
_MAX_TURNING_EVENTS = 1_000_000


def _finite(value, name, *, nonnegative=False, positive=False):
    if isinstance(value, (bool, np.bool_)) or np.ndim(value) != 0:
        raise ValueError(name + ' must be a finite number')
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(name + ' must be a finite number') from exc
    if not math.isfinite(value) or (nonnegative and value < 0) or (positive and value <= 0):
        raise ValueError(name + ' is outside its finite allowed range')
    return value


class _Patrol:
    def __init__(self, trajectory):
        if not isinstance(trajectory, Mapping) or trajectory.get('type') != 'waypoint_patrol':
            raise ValueError('trajectory must be a waypoint_patrol mapping')
        try:
            points = np.asarray(trajectory['waypoints'], dtype=np.float64)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError('waypoints must contain finite XYZ points') from exc
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
            raise ValueError('waypoints must have finite shape (N>=2, 3)')
        self.mode = trajectory.get('mode', 'loop')
        if self.mode not in ('loop', 'pingpong'):
            raise ValueError('patrol mode must be loop or pingpong')
        self.speed = _LD(_finite(trajectory.get('speed', .5), 'speed', positive=True))
        self.phase = _LD(_finite(trajectory.get('phase', 0.), 'phase'))
        self.points = np.vstack([points, points[:1]]) if self.mode == 'loop' else points.copy()
        # Match native WaypointPatrol's 3D segment-length/cumulative definitions;
        # subsequent timing and analytic minimization use extended precision.
        with np.errstate(over='ignore', invalid='ignore'):
            lengths = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
            cumulative = np.concatenate([[0.], np.cumsum(lengths)])
        if not np.isfinite(cumulative).all() or cumulative[-1] <= 0:
            raise ValueError('patrol must have finite positive 3D path length')
        self.points = self.points.astype(_LD)
        self.lengths = lengths.astype(_LD)
        self.cumulative = cumulative.astype(_LD)
        self.length = self.cumulative[-1]
        self.period_distance = self.length * (1 if self.mode == 'loop' else 2)
        self.period = self.period_distance / self.speed
        if (not np.isfinite(self.period) or self.period <= 0 or
                not math.isfinite(float(self.period)) or float(self.period) <= 0):
            raise ValueError('patrol period must be positive and representable in seconds')

    def at_phase(self, phase):
        result = copy.copy(self)
        result.phase = _LD(phase)
        return result

    def positions_xz(self, times):
        times = np.asarray(times, dtype=_LD)
        phase = self.phase % self.period
        distance = ((times + phase) * self.speed) % self.period_distance
        if self.mode == 'pingpong':
            distance = np.where(distance > self.length, self.period_distance - distance, distance)
        indices = np.clip(np.searchsorted(self.cumulative, distance, side='right') - 1,
                          0, len(self.lengths) - 1)
        length = self.lengths[indices]
        alpha = np.divide(distance - self.cumulative[indices], length,
                          out=np.zeros_like(distance), where=length > 0)
        xyz = self.points[indices] + alpha[..., None] * (self.points[indices + 1] - self.points[indices])
        return xyz[..., [0, 2]]

    def turning_times(self, horizon):
        if horizon == 0:
            return np.array([], dtype=_LD)
        if self.mode == 'loop':
            offsets = np.unique(self.cumulative[:-1]) / self.speed
        else:
            offsets = np.unique(np.concatenate([self.cumulative,
                                                self.period_distance - self.cumulative])) / self.speed
            offsets = offsets[offsets < self.period]
        phase = self.phase % self.period
        if (horizon / self.period + 2) * len(offsets) > _MAX_TURNING_EVENTS:
            raise ValueError('continuous-time oracle turning-event budget exceeded')
        pieces = []
        for offset in offsets:
            first = int(np.ceil((phase - offset) / self.period))
            last = int(np.floor((horizon + phase - offset) / self.period))
            if last < first:
                continue
            values = offset - phase + np.arange(first, last + 1, dtype=_LD) * self.period
            pieces.append(values[(values > 0) & (values < horizon)])
        return np.unique(np.concatenate(pieces)) if pieces else np.array([], dtype=_LD)


def _minimum(a, b, horizon):
    ta, tb = a.turning_times(horizon), b.turning_times(horizon)
    knots = np.unique(np.concatenate([np.array([0, horizon], dtype=_LD), ta, tb]))
    pa, pb = a.positions_xz(knots), b.positions_xz(knots)
    relative = pa - pb
    if len(knots) == 1:
        index, alpha, distance = 0, _LD(0), np.hypot(*relative[0])
        time, position_a, position_b = _LD(0), pa[0], pb[0]
        interval = [0., 0.]
    else:
        delta = np.diff(relative, axis=0)
        squared = np.sum(delta * delta, axis=1)
        alpha_all = np.clip(np.divide(-np.sum(relative[:-1] * delta, axis=1), squared,
                                     out=np.zeros_like(squared), where=squared > 0), 0, 1)
        closest = relative[:-1] + alpha_all[:, None] * delta
        distances = np.hypot(closest[:, 0], closest[:, 1])
        index = int(np.argmin(distances))
        distance, alpha = distances[index], alpha_all[index]
        time = knots[index] + alpha * (knots[index + 1] - knots[index])
        position_a = pa[index] + alpha * (pa[index + 1] - pa[index])
        position_b = pb[index] + alpha * (pb[index + 1] - pb[index])
        interval = [float(knots[index]), float(knots[index + 1])]
    if not math.isfinite(float(distance)):
        raise ValueError('minimum distance is not representable in metres')
    result = dict(schema='campaign_editor_timed_clearance_v1', minimum_distance_m=float(distance),
                  time_s=float(time), position_a_xz_m=position_a.astype(float).tolist(),
                  position_b_xz_m=position_b.astype(float).tolist(), horizon_s=float(horizon),
                  interval_s=interval, interval_fraction=float(alpha),
                  analytic_intervals=max(0, len(knots) - 1),
                  turning_knots_a=len(ta), turning_knots_b=len(tb),
                  period_a_s=float(a.period), period_b_s=float(b.period),
                  timing='constant 3D arc-length speed; phase in seconds; implicit loop closure/pingpong reversal',
                  scope='Continuous XZ center distance over the entire closed time horizon; not static geometry or articulated mesh collision.')
    return distance, result


def minimum_timed_clearance(trajectory_a, trajectory_b, horizon_s):
    """Analytic minimum XZ center distance for two existing patrol recipes.

    Loop closure, both pingpong directions and negative phases are included.
    Consecutive duplicate waypoints are permitted as in native WaypointPatrol;
    entirely degenerate paths, non-finite inputs and unsupported types fail.
    """
    horizon = _LD(_finite(horizon_s, 'horizon_s', nonnegative=True))
    return _minimum(_Patrol(trajectory_a), _Patrol(trajectory_b), horizon)[1]


def choose_safe_phase(trajectory, radius, occupied, horizon_s, gap_m=.12, phase_candidates=128):
    """Choose the safest uniformly spaced phase across one complete period.

    The original phase is the grid origin; equivalent negative phases work.
    A candidate passes only if its analytic distance is strictly greater than
    both radii plus gap for *every* occupied route throughout the horizon.
    This is bounded phase search: failure does not prove no continuous phase
    could fit. The input recipes are never mutated, including on failure.
    """
    radius = _finite(radius, 'radius', nonnegative=True)
    gap = _finite(gap_m, 'gap_m', nonnegative=True)
    horizon = _LD(_finite(horizon_s, 'horizon_s', nonnegative=True))
    try:
        count = operator.index(phase_candidates)
    except TypeError as exc:
        raise ValueError('phase_candidates must be a positive integer') from exc
    if isinstance(phase_candidates, (bool, np.bool_)) or count <= 0:
        raise ValueError('phase_candidates must be a positive integer')
    base, other = _Patrol(trajectory), []
    if occupied is None or isinstance(occupied, (str, bytes, Mapping)):
        raise ValueError('occupied must be a sequence of trajectory/radius entries')
    for index, entry in enumerate(occupied):
        if not isinstance(entry, Mapping) or 'trajectory' not in entry or 'radius' not in entry:
            raise ValueError('occupied entries require trajectory and radius')
        old_radius = _finite(entry['radius'], 'occupied radius', nonnegative=True)
        if not math.isfinite(float(_LD(radius) + _LD(old_radius) + _LD(gap))):
            raise ValueError('combined body radius and gap must be representable in metres')
        other.append((_Patrol(entry['trajectory']), old_radius, str(entry.get('name', index)), index))
    records, best_margin, best_phase, best_pairs = [], None, None, []
    for index in range(count):
        # Validate the exact float phase that will be published in YAML, rather
        # than accepting a higher-precision phase and rounding it afterwards.
        phase = float((base.phase % base.period + index * base.period / count) % base.period)
        candidate = base.at_phase(phase)
        pairs, worst_margin, limiting = [], None, None
        for old, old_radius, name, old_index in other:
            distance, result = _minimum(candidate, old, horizon)
            required = _LD(radius) + _LD(old_radius) + _LD(gap)
            margin = distance - required
            row = dict(name=name, occupied_index=old_index, radius_m=old_radius,
                       required_distance_m=float(required), margin_m=float(margin),
                       valid=bool(margin > 0), clearance=result)
            pairs.append(row)
            if worst_margin is None or margin < worst_margin:
                worst_margin, limiting = margin, row
        valid = worst_margin is None or worst_margin > 0
        records.append(dict(index=index, phase_s=phase, valid=bool(valid),
            minimum_margin_m=None if worst_margin is None else float(worst_margin),
            limiting_actor=None if limiting is None else limiting['name'],
            limiting_time_s=None if limiting is None else limiting['clearance']['time_s']))
        # None represents unconstrained clearance for an empty occupied roster.
        if best_phase is None or (worst_margin is not None and
                                  (best_margin is None or worst_margin > best_margin)):
            best_margin, best_phase, best_pairs = worst_margin, phase, pairs
    success = best_margin is None or best_margin > 0
    evidence = dict(schema='campaign_editor_safe_phase_v1', success=bool(success),
                    horizon_s=float(horizon), radius_m=radius, gap_m=gap,
                    period_s=float(base.period), original_phase_s=float(base.phase),
                    phase_candidates=count, passing_candidates=sum(row['valid'] for row in records),
                    selected_phase_s=best_phase if success else None,
                    best_tested_phase_s=best_phase,
                    best_minimum_margin_m=None if best_margin is None else float(best_margin),
                    pairs=best_pairs, candidates=records, bounded_phase_search=True,
                    condition='analytic center distance strictly > radius_a + radius_b + gap',
                    scope='Synchronized continuous-time XZ body-envelope separation; caller must independently validate support, static geometry and protected start.')
    if not success:
        evidence['shortfall'] = 'no_tested_uniform_phase_has_strict_positive_clearance_margin'
        return None, evidence
    updated = copy.deepcopy(dict(trajectory))
    updated['phase'] = best_phase
    return updated, evidence
