"""CPU voxel unions of continuous three-dimensional actor envelope sweeps.

Boxes follow native constant-yaw waypoint segments; upright cylinders follow
their XYZ floor/root paths. This measures geometric proxies, not solid mesh
material, camera occlusion, free-space percentage or collision certification.
"""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import math

import numpy as np
from scipy.spatial import ConvexHull

SCHEMA = 'campaign_editor_swept_envelope_volume_v1'


def _vector(value):
    array = np.asarray(value, dtype=float)
    if array.shape != (3,) or not np.isfinite(array).all():
        raise ValueError('Sweep coordinates must be finite XYZ vectors')
    return array


def _positive(value, name):
    if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) <= 0:
        raise ValueError(name + ' must be finite and positive')
    return float(value)


@dataclass
class Sweep:
    shape: str
    minimum: np.ndarray
    maximum: np.ndarray
    a: np.ndarray
    b: np.ndarray
    planes: np.ndarray | None = None
    radius: float = 0.
    height: float = 0.

    def contains(self, points, padding=0.):
        """Positive padding overbounds dilation; negative padding safely erodes."""
        points = np.asarray(points, dtype=float)
        if self.shape == 'box':
            return np.max(points @ self.planes[:, :3].T + self.planes[:, 3], axis=1) <= padding + 1e-10
        radius, height = self.radius + padding, self.height + 2 * padding
        if radius <= 0 or height <= 0:
            return np.zeros(len(points), dtype=bool)
        a, delta = self.a.copy(), self.b - self.a
        a[1] -= padding
        # A single common segment parameter must satisfy both constraints.
        if abs(delta[1]) < 1e-14:
            low = np.zeros(len(points))
            high = np.ones(len(points))
            valid = (points[:, 1] >= a[1] - 1e-10) & (points[:, 1] <= a[1] + height + 1e-10)
        else:
            first = (points[:, 1] - a[1] - height) / delta[1]
            second = (points[:, 1] - a[1]) / delta[1]
            low = np.maximum(0., np.minimum(first, second))
            high = np.minimum(1., np.maximum(first, second))
            valid = low <= high + 1e-12
        relative = points[:, [0, 2]] - a[[0, 2]]
        direction = delta[[0, 2]]
        length_squared = float(direction @ direction)
        if length_squared < 1e-24:
            distance_squared = np.sum(relative * relative, axis=1)
        else:
            t = np.minimum(np.maximum((relative @ direction) / length_squared, low), high)
            distance_squared = np.sum((relative - t[:, None] * direction) ** 2, axis=1)
        return valid & (distance_squared <= radius * radius + 1e-12)


def box_sweep(local_min, local_max, start, end, yaw):
    lower, upper, a, b = map(_vector, (local_min, local_max, start, end))
    if np.any(upper <= lower) or not math.isfinite(yaw):
        raise ValueError('Box sweep requires nondegenerate bounds and finite yaw')
    corners = np.asarray(list(itertools.product(*zip(lower, upper))))
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.asarray([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
    transformed = corners @ rotation.T
    points = np.vstack((transformed + a, transformed + b))
    hull = ConvexHull(points)
    equations = hull.equations
    equations = equations / np.linalg.norm(equations[:, :3], axis=1)[:, None]
    # Qhull triangulates planar faces: each duplicate inequality is redundant.
    _, unique = np.unique(np.round(equations, 12), axis=0, return_index=True)
    return Sweep('box', points.min(0), points.max(0), a, b, equations[np.sort(unique)])


def cylinder_sweep(start, end, radius, height, floor_offset=0.):
    a, b = map(_vector, (start, end))
    radius, height = _positive(radius, 'radius'), _positive(height, 'height')
    if not math.isfinite(floor_offset):
        raise ValueError('Cylinder floor offset must be finite')
    a, b = a + [0., floor_offset, 0.], b + [0., floor_offset, 0.]
    return Sweep('cylinder', np.minimum(a, b) - [radius, 0., radius],
                 np.maximum(a, b) + [radius, height, radius], a, b,
                 radius=radius, height=height)


def trajectory_pieces(config, horizon):
    """Return exact straight-motion pieces and instantaneous native poses."""
    from activebench.distractors import make_trajectory
    from .document import _turning_times
    horizon = _positive(horizon, 'horizon')
    if config.get('type') != 'waypoint_patrol':
        raise ValueError('Continuous volume integration currently requires editable waypoint_patrol routes')
    if (not np.isfinite(np.asarray(config.get('waypoints'), dtype=float)).all()
            or not math.isfinite(float(config.get('phase', 0.)))
            or not math.isfinite(float(config.get('speed', .5)))):
        raise ValueError('Trajectory waypoints, speed and phase must be finite')
    trajectory = make_trajectory(config)
    lengths = trajectory._lengths
    period = float(lengths.sum()) / trajectory.speed * (2 if trajectory.mode == 'pingpong' else 1)
    if horizon >= period:
        points = trajectory.waypoints
        if trajectory.mode == 'loop':
            points = np.vstack((points, points[:1]))
        else:
            points = np.vstack((points, points[-2::-1]))
        pieces = []
        for a, b in zip(points[:-1], points[1:]):
            delta = b - a
            if np.linalg.norm(delta) < 1e-14:
                continue
            yaw = float(np.arctan2(delta[0], delta[2])) if trajectory.face_motion else 0.
            pieces.append((a, b, yaw))
        # Repeated waypoints may have a native zero-segment fallback heading
        # only at the exact knot. Preserve these poses as separate solids.
        pieces.extend((trajectory.pose_at(float(t))[0], trajectory.pose_at(float(t))[0],
                       trajectory.pose_at(float(t))[1]) for t in _turning_times(trajectory, period))
    else:
        times = _turning_times(trajectory, horizon)
        pieces = [(trajectory.pose_at(float(t0))[0], trajectory.pose_at(float(t1))[0],
                   trajectory.pose_at(float((t0 + t1) / 2))[1])
                  for t0, t1 in zip(times[:-1], times[1:])]
        pieces.extend((trajectory.pose_at(float(t))[0], trajectory.pose_at(float(t))[0],
                       trajectory.pose_at(float(t))[1]) for t in times)
    result, seen = [], set()
    for a, b, yaw in pieces:
        key = tuple(np.round(np.r_[a, b, math.cos(yaw), math.sin(yaw)], 11))
        if key not in seen:
            seen.add(key)
            result.append((a, b, yaw))
    return result


def actor_sweeps(row, horizon):
    pieces = trajectory_pieces(row['actor']['trajectory'], horizon)
    if row['shape'] == 'box':
        return [box_sweep(row['local_min'], row['local_max'], a, b, yaw) for a, b, yaw in pieces]
    if row['shape'] == 'cylinder':
        return [cylinder_sweep(a, b, row['radius_m'], row['height_m'], row['floor_offset_m'])
                for a, b, _ in pieces]
    raise ValueError('Unsupported actor envelope shape: ' + str(row['shape']))


def _batches(sweep, cell, padding, global_low, shape, chunk_size):
    low = np.ceil((sweep.minimum - padding) / cell - .5 - 1e-9).astype(np.int64)
    high = np.floor((sweep.maximum + padding) / cell - .5 + 1e-9).astype(np.int64)
    dimensions = high - low + 1
    if np.any(dimensions <= 0):
        return
    total = math.prod(map(int, dimensions))
    yz = int(dimensions[1] * dimensions[2])
    for first in range(0, total, chunk_size):
        k = np.arange(first, min(first + chunk_size, total), dtype=np.int64)
        indices = np.column_stack((k // yz, (k // dimensions[2]) % dimensions[1], k % dimensions[2])) + low
        shifted = indices - global_low
        ids = (shifted[:, 0] * shape[1] + shifted[:, 1]) * shape[2] + shifted[:, 2]
        yield ids, (indices.astype(float) + .5) * cell


def union_volume(groups, cell_m, *, with_bounds=True, max_cells=120_000_000,
                 max_mask_bytes=512 * 1024 * 1024, chunk_size=32768):
    """Voxel unions for named groups sharing one world-aligned grid.

    Bounds are conservative for these continuous geometric proxies. They are
    sums of disjoint full voxel volumes, using the half-diagonal padding rule.
    They do not bound discrepancy between the proxy and an actual skin/mesh.
    """
    cell = _positive(cell_m, 'voxel cell size')
    all_sweeps = [s for sweeps in groups.values() for s in sweeps]
    if not all_sweeps:
        return dict(cell_m=cell, levels={name: dict(volume_m3=0., lower_m3=0., upper_m3=0.) for name in groups},
                    grid=dict(origin=[0., 0., 0.], shape=[0, 0, 0]))
    padding = cell * math.sqrt(3) / 2 if with_bounds else 0.
    minimum = np.min([s.minimum for s in all_sweeps], axis=0) - padding
    maximum = np.max([s.maximum for s in all_sweeps], axis=0) + padding
    low = np.floor(minimum / cell - .5).astype(np.int64)
    high = np.ceil(maximum / cell - .5).astype(np.int64)
    shape = high - low + 1
    cells = math.prod(map(int, shape))
    if cells > max_cells:
        raise ValueError('Swept volume grid exceeds the explicit CPU cell limit: ' + str(cells))
    modes = {'centre': 0., 'inner': -padding, 'outer': padding} if with_bounds else {'centre': 0.}
    if cells * len(groups) * len(modes) > max_mask_bytes:
        raise ValueError('Swept volume masks exceed the explicit CPU byte limit: ' +
                         str(cells * len(groups) * len(modes)))
    masks = {name: {mode: np.zeros(cells, dtype=bool) for mode in modes} for name in groups}
    # Deduplicate shared actor sweeps across levels. Source receipts retain all
    # actors; this only avoids testing the identical geometric solid repeatedly.
    unique = {}
    for name, sweeps in groups.items():
        for sweep in sweeps:
            signature = (sweep.shape, tuple(np.round(sweep.a, 11)), tuple(np.round(sweep.b, 11)),
                         sweep.radius, sweep.height,
                         tuple(np.round(sweep.planes.ravel(), 11)) if sweep.planes is not None else ())
            if signature not in unique:
                unique[signature] = (sweep, set())
            unique[signature][1].add(name)
    candidates = 0
    for sweep, owners in unique.values():
        for ids, points in _batches(sweep, cell, padding, low, shape, chunk_size):
            candidates += len(ids)
            if sweep.shape == 'box':
                distances = np.max(points @ sweep.planes[:, :3].T + sweep.planes[:, 3], axis=1)
                hits = {mode: distances <= delta + 1e-10 for mode, delta in modes.items()}
            else:
                hits = {mode: sweep.contains(points, delta) for mode, delta in modes.items()}
            for name in owners:
                for mode, hit in hits.items():
                    masks[name][mode][ids[hit]] = True
    volume = cell ** 3
    levels = {}
    for name, values in masks.items():
        levels[name] = dict(volume_m3=int(values['centre'].sum()) * volume,
                            occupied_voxel_count=int(values['centre'].sum()),
                            lower_m3=int(values['inner'].sum()) * volume if with_bounds else None,
                            upper_m3=int(values['outer'].sum()) * volume if with_bounds else None)
    nesting = {}
    for first, second in (('d0', 'd1'), ('d1', 'd2'), ('d2', 'd3')):
        if first in masks and second in masks:
            outside = int(np.count_nonzero(masks[first]['centre'] & ~masks[second]['centre']))
            nesting[first + '_in_' + second] = dict(passed=outside == 0, outside_voxels=outside)
    return dict(cell_m=cell, levels=levels, nesting=nesting,
        grid=dict(origin=[0., 0., 0.], convention='world voxel centre = (integer index + 0.5) * cell_m',
                  lower_integer_index=low.tolist(), shape=shape.tolist(), cells=cells),
        diagnostics=dict(unique_sweeps=len(unique), candidate_point_tests=candidates,
                         bound_padding_m=padding, peak_mask_bytes=cells * len(groups) * len(modes)))


def scene_swept_volume(project, envelopes, cell_m, *, with_bounds=True):
    if envelopes.get('complete') is not True or envelopes.get('errors'):
        raise ValueError('Every actor must have qualified analysis geometry before computing the complete volume')
    groups = {name: [sweep for actor in rows for sweep in actor_sweeps(actor, project['budget_seconds'])]
              for name, rows in envelopes['levels'].items()}
    result = union_volume(groups, cell_m, with_bounds=with_bounds)
    return dict(schema=SCHEMA, scene_id=envelopes['scene_id'], horizon_s=project['budget_seconds'], **result,
                geometry_scope='Continuous sweeps of model-derived rigid OBBs and full-gait upright cylinder envelopes; not solid mesh volume or visual occlusion',
                domain_scope='Complete authored swept envelopes; no scene/free-space clipping or fabricated normalization',
                actor_counts={name: len(rows) for name, rows in envelopes['levels'].items()})
