"""Deterministic clean GT-depth fusion for evaluator-only collision assets.

Unobserved space stays UNKNOWN. Navmesh is a scan-placement aid only and never
supplies occupancy. Rays conservatively mark surface-band voxels OCCUPIED;
occupied evidence always wins over later free-space observations.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from numba import njit

SCHEMA = 'activebench_frozen_voxel_collision_v1'
UNKNOWN, FREE, OCCUPIED = 0, 1, 2


@dataclass(frozen=True)
class ProxyGrid:
    origin: np.ndarray
    shape: tuple
    voxel_size: float

    @classmethod
    def from_bounds(cls, bounds, voxel_size=.05, *, padding=.25, max_cells=256_000_000):
        bounds = np.asarray(bounds, dtype=np.float64)
        if (bounds.shape != (2, 3) or not np.isfinite(bounds).all()
                or np.any(bounds[1] <= bounds[0]) or not np.isfinite(voxel_size)
                or voxel_size <= 0 or not np.isfinite(padding) or padding < 0):
            raise ValueError('grid requires finite ordered bounds, positive voxel size and nonnegative padding')
        origin = np.floor((bounds[0]-padding)/voxel_size)*voxel_size
        upper = np.ceil((bounds[1]+padding)/voxel_size)*voxel_size
        shape = tuple(int(round(value)) for value in (upper-origin)/voxel_size)
        if any(value <= 0 for value in shape) or math.prod(shape) > max_cells:
            raise ValueError('collision proxy exceeds the frozen grid cell limit')
        return cls(origin, shape, float(voxel_size))

    def empty(self):
        return np.zeros(self.shape, dtype=np.uint8)


@njit(cache=False)
def _fuse(states, origin, voxel, depth, K, pose, max_depth, band, stride):
    counts = np.zeros(6, dtype=np.int64)  # valid, invalid, range-clipped, visits, new-free, new-occupied
    for v in range(0, depth.shape[0], stride):
        for u in range(0, depth.shape[1], stride):
            z = depth[v, u]
            if not np.isfinite(z) or z <= 0:
                counts[1] += 1
                continue
            ray = np.empty(3, dtype=np.float64)
            cx, cy = (u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1]
            norm = math.sqrt(cx*cx+cy*cy+1.)
            for a in range(3):
                ray[a] = (pose[a, 0]*cx+pose[a, 1]*cy+pose[a, 2])/norm
            surface = z*norm
            counts[0] += 1
            clipped = surface > max_depth
            if clipped:
                counts[2] += 1
            stop = min(max_depth, surface+band)
            free_end = max(0., min(max_depth, surface-band))
            entry, exit = 0., stop
            inside = True
            for a in range(3):
                low, high = origin[a], origin[a]+states.shape[a]*voxel
                if abs(ray[a]) < 1e-15:
                    if pose[a, 3] < low or pose[a, 3] >= high:
                        inside = False
                else:
                    t0, t1 = (low-pose[a, 3])/ray[a], (high-pose[a, 3])/ray[a]
                    entry, exit = max(entry, min(t0, t1)), min(exit, max(t0, t1))
            if not inside or exit <= entry:
                continue
            index = np.empty(3, dtype=np.int64)
            crossing = np.empty(3, dtype=np.float64)
            increment = np.empty(3, dtype=np.float64)
            direction = np.empty(3, dtype=np.int64)
            for a in range(3):
                # Nudge only along the ray at an exact grid boundary, without
                # manufacturing a clearance region around the camera.
                coord = pose[a, 3]+ray[a]*(entry+1e-10)
                index[a] = min(states.shape[a]-1, max(0, int(math.floor((coord-origin[a])/voxel))))
                direction[a] = 1 if ray[a] > 0 else -1
                if abs(ray[a]) < 1e-15:
                    crossing[a], increment[a] = np.inf, np.inf
                else:
                    boundary = origin[a]+(index[a]+(1 if ray[a] > 0 else 0))*voxel
                    crossing[a] = (boundary-pose[a, 3])/ray[a]
                    increment[a] = voxel/abs(ray[a])
            current = entry
            while current < exit:
                end = min(crossing[0], crossing[1], crossing[2], exit)
                if end > current:
                    counts[3] += 1
                    previous = states[index[0], index[1], index[2]]
                    # Any positive ray interval touching the uncertainty band
                    # makes this voxel occupied. Never clear behind a surface.
                    occupied = surface-band <= max_depth and end >= free_end and current <= surface+band
                    if occupied:
                        if previous != OCCUPIED:
                            counts[5] += 1
                        states[index[0], index[1], index[2]] = OCCUPIED
                    elif end < free_end and previous == UNKNOWN:
                        states[index[0], index[1], index[2]] = FREE
                        counts[4] += 1
                if end >= exit:
                    break
                for a in range(3):
                    if crossing[a] <= end+1e-12:
                        index[a] += direction[a]
                        crossing[a] += increment[a]
                if (index[0] < 0 or index[0] >= states.shape[0] or index[1] < 0
                        or index[1] >= states.shape[1] or index[2] < 0 or index[2] >= states.shape[2]):
                    break
                current = end
    return counts


def fuse_depth(states, origin, voxel_size, depth, K, c2w_cv, *, max_depth=8., surface_band=.05, ray_stride=1):
    states, depth = np.asarray(states), np.asarray(depth)
    origin, K, pose = (np.asarray(value, dtype=np.float64) for value in (origin, K, c2w_cv))
    if states.dtype != np.uint8 or states.ndim != 3 or any(n <= 0 for n in states.shape) or not states.flags.c_contiguous:
        raise ValueError('states must be a nonempty contiguous uint8 xyz grid')
    if (origin.shape != (3,) or K.shape != (3, 3) or pose.shape != (4, 4)
            or depth.ndim != 2 or not np.isfinite(origin).all() or not np.isfinite(K).all()
            or not np.isfinite(pose).all() or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(K[2], [0., 0., 1.], atol=1e-12) or K[0, 1] != 0 or K[1, 0] != 0
            or not np.allclose(pose[3], [0., 0., 0., 1.], atol=1e-12)
            or not np.allclose(pose[:3, :3].T@pose[:3, :3], np.eye(3), atol=1e-9)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1., atol=1e-9)):
        raise ValueError('fusion requires calibrated pinhole K and finite rigid OpenCV c2w')
    if (not np.isfinite(voxel_size) or voxel_size <= 0 or not np.isfinite(max_depth) or max_depth <= 0
            or not np.isfinite(surface_band) or surface_band <= 0 or type(ray_stride) is not int or ray_stride < 1):
        raise ValueError('fusion distances and integer ray stride must be positive')
    counts = _fuse(states, origin, float(voxel_size), np.asarray(depth, dtype=np.float64),
                   K, pose, float(max_depth), float(surface_band), ray_stride)
    return {key: int(value) for key, value in zip(
        ('valid_rays', 'invalid_rays', 'range_clipped_rays', 'voxel_visits', 'new_free', 'new_occupied'), counts)}


def coverage(states):
    total = int(states.size)
    return dict(total_cells=total, **{name: int(np.count_nonzero(states == code))
                for name, code in [('unknown', UNKNOWN), ('free', FREE), ('occupied', OCCUPIED)]})


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def save_proxy_new(path, states, grid, *, source, proxyrecipe):
    path = Path(path)
    if states.shape != grid.shape or states.dtype != np.uint8 or np.any(states > OCCUPIED):
        raise ValueError('invalid frozen proxy states')
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation preserves both prior successes and failed assets.
    with path.open('xb') as handle:
        np.savez_compressed(handle, schema=np.asarray(SCHEMA), states=states, origin=grid.origin,
            voxel_size=np.asarray(grid.voxel_size), source=np.asarray(json.dumps(source, sort_keys=True, allow_nan=False)),
            proxyrecipe=np.asarray(json.dumps(proxyrecipe, sort_keys=True, allow_nan=False)))
    return file_sha256(path)
