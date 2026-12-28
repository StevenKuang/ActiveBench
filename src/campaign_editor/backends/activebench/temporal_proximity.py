"""CPU analytic integration of simultaneous analysis-envelope centre proximity.

This reports local clustering in XYZ, not intersections or camera occlusion.
Waypoint turns are instantaneous and have zero measure in a duration integral.
"""
from __future__ import annotations

import math

import numpy as np

from .swept_volume import _positive


def proximity_interval(start, end, radius):
    """Parameter interval u in [0,1] for ||start + u*(end-start)|| <= r."""
    radius = _positive(radius, 'proximity radius')
    start, end = np.asarray(start, float), np.asarray(end, float)
    if start.shape != (3,) or end.shape != (3,) or not np.isfinite([start, end]).all():
        raise ValueError('Relative centre endpoints must be finite XYZ vectors')
    velocity = end - start
    speed_squared = float(velocity @ velocity)
    if speed_squared < 1e-24:
        return (0., 1.) if start @ start <= radius * radius + 1e-12 else None
    closest = -float(start @ velocity) / speed_squared
    perpendicular = start + closest * velocity
    remaining = radius * radius - float(perpendicular @ perpendicular)
    if remaining < -1e-12:
        return None
    half_width = math.sqrt(max(0., remaining) / speed_squared)
    low, high = max(0., closest - half_width), min(1., closest + half_width)
    return (low, high) if high > low else None


def interval_union_duration(intervals):
    """Length of the union, retaining time rather than pair multiplicity."""
    if not intervals:
        return 0.
    intervals = sorted(intervals)
    first, last = intervals[0]
    total = 0.
    for low, high in intervals[1:]:
        if low <= last:
            last = max(last, high)
        else:
            total += last - first
            first, last = low, high
    return total + last - first


def _centre_offset(row, yaw):
    if row['shape'] == 'cylinder':
        return np.asarray([0., row['floor_offset_m'] + row['height_m'] / 2, 0.])
    if row['shape'] == 'box':
        centre = (np.asarray(row['local_min'], float) + np.asarray(row['local_max'], float)) / 2
        c, s = math.cos(yaw), math.sin(yaw)
        return np.asarray([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ centre
    raise ValueError('Unsupported analysis envelope shape: ' + str(row['shape']))


def level_temporal_proximity(rows, horizon_s, radii_m=(1., 2.), *, max_intervals=1_000_000):
    """Integrate pair durations on true affine centre-motion pieces.

    Roots are converted to geometry centres. For boxes, use the heading of the
    open interval on both endpoints, avoiding interpolated rotation at a turn.
    No repeated trajectory cycles are removed from this time integral.
    """
    from activebench.distractors import make_trajectory
    from .document import _turning_times
    horizon = _positive(horizon_s, 'horizon')
    radii = tuple(_positive(radius, 'proximity radius') for radius in radii_m)
    if not radii or len(set(radii)) != len(radii):
        raise ValueError('Supply distinct positive proximity radii')
    if len(rows) > 128:
        raise ValueError('Temporal proximity supports at most 128 actors')
    trajectories = []
    for row in rows:
        config = row['actor']['trajectory']
        if (config.get('type') != 'waypoint_patrol'
                or not np.isfinite(np.asarray(config.get('waypoints'), float)).all()
                or not math.isfinite(float(config.get('speed', .5)))
                or not math.isfinite(float(config.get('phase', 0.)))):
            raise ValueError('Temporal proximity requires finite waypoint_patrol trajectories')
        trajectories.append(make_trajectory(config))
        if not np.isfinite(_centre_offset(row, 0.)).all():
            raise ValueError('Analysis envelope centres must be finite')
    times = np.unique(np.concatenate(([0., horizon], *[
        _turning_times(trajectory, horizon) for trajectory in trajectories])))
    if len(times) - 1 > max_intervals:
        raise ValueError('Temporal proximity exceeds the explicit interval limit')
    pairs = [(i, j) for i in range(len(rows)) for j in range(i + 1, len(rows))]
    pair_durations = {radius: np.zeros(len(pairs)) for radius in radii}
    neighbours = {radius: [[] for _ in rows] for radius in radii}
    global_intervals = {radius: [] for radius in radii}
    for begin, end in zip(times[:-1], times[1:]):
        midpoint = float((begin + end) / 2)
        starts, ends = [], []
        for row, trajectory in zip(rows, trajectories):
            offset = _centre_offset(row, trajectory.pose_at(midpoint)[1])
            starts.append(trajectory.pose_at(float(begin))[0] + offset)
            ends.append(trajectory.pose_at(float(end))[0] + offset)
        for index, (i, j) in enumerate(pairs):
            a, b = starts[i] - starts[j], ends[i] - ends[j]
            for radius in radii:
                interval = proximity_interval(a, b, radius)
                if interval is not None:
                    low, high = (float(begin + u * (end - begin)) for u in interval)
                    pair_durations[radius][index] += high - low
                    neighbours[radius][i].append((low, high))
                    neighbours[radius][j].append((low, high))
                    global_intervals[radius].append((low, high))
    result = {}
    for radius in radii:
        pair_seconds = float(pair_durations[radius].sum())
        actor_seconds = sum(interval_union_duration(intervals) for intervals in neighbours[radius])
        result[str(radius)] = dict(radius_m=radius, pair_seconds=pair_seconds,
            mean_close_pairs=pair_seconds / horizon, actor_seconds_with_neighbour=actor_seconds,
            fraction_actor_time_with_neighbour=actor_seconds / (len(rows) * horizon) if rows else None,
            fraction_time_with_any_close_pair=interval_union_duration(global_intervals[radius]) / horizon,
            pairs=[dict(first=rows[i]['name'], second=rows[j]['name'], duration_s=float(duration),
                        fraction_time=float(duration) / horizon)
                   for (i, j), duration in zip(pairs, pair_durations[radius])])
    return dict(actor_count=len(rows), horizon_s=horizon, affine_intervals=len(times) - 1,
                radii=result, integrator='piecewise affine XYZ centres and analytic quadratic threshold intervals',
                tolerance='squared-distance 1e-12 m2; stationary squared-displacement threshold 1e-24 m2',
                scope='simultaneous envelope-centre clustering proxy; not contact, occlusion or method difficulty')


def scene_temporal_proximity(project, envelopes, radii_m=(1., 2.)):
    if envelopes.get('complete') is not True or envelopes.get('errors'):
        raise ValueError('Every actor must have qualified analysis geometry')
    return dict(schema='campaign_editor_temporal_centre_proximity_v1', scene_id=envelopes['scene_id'],
        levels={name: level_temporal_proximity(rows, project['budget_seconds'], radii_m)
                for name, rows in envelopes['levels'].items()})
