"""CPU geometry and color helpers for read-only diagnostic displays."""
import numpy as np


def scalar_colors(values, known):
    """Green low / red high; unknown evidence is gray, not zero."""
    values = np.asarray(values, dtype=float)
    known = np.broadcast_to(np.asarray(known, dtype=bool), values.shape)
    valid = known & np.isfinite(values)
    colors = np.full((*values.shape, 3), .45, dtype=np.float32)
    clipped = np.clip(values[valid], 0., 1.)
    colors[valid] = np.stack((clipped, 1. - clipped, np.full_like(clipped, .15)), axis=-1)
    return colors


def frustum_lines(pose, intrinsics, image_size, distance=.25):
    """Full SE(3) OpenCV optical frustum; native image_size is [width, height]."""
    pose = np.asarray(pose, dtype=float)
    k = np.asarray(intrinsics, dtype=float)
    fx, fy, cx, cy = k if k.shape == (4,) else (k[0, 0], k[1, 1], k[0, 2], k[1, 2])
    width, height = image_size
    local = np.array([[0., 0., 0.]] + [[(u-cx)/fx*distance, (v-cy)/fy*distance, distance]
        for u, v in ((0, 0), (width-1, 0), (width-1, height-1), (0, height-1))])
    world = local @ pose[:3, :3].T + pose[:3, 3]
    return world[np.array([(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]).ravel()]
