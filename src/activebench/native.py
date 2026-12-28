"""Lossless parameter export of a method's existing map; never train here."""
from pathlib import Path
import numpy as np

from activebench.configuration import file_digest, write_json
from activebench.eval.reconstruction import GaussianSplats


def array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def save_gaussians(directory, *, centers, scales, rotations, opacities,
                   colors=None, harmonics=None, degree=0, transform=None, metadata=None):
    """Save all primitives, activated scales/opacities and raw SH in Y-up metres."""
    centers, scales, quats = map(array, (centers, scales, rotations))
    if scales.shape == (len(centers), 1):
        scales = np.repeat(scales, 3, axis=1)
    quats = quats / np.linalg.norm(quats, axis=1, keepdims=True)
    if transform is not None:
        from scipy.spatial.transform import Rotation
        transform = np.asarray(transform, dtype=float)
        if degree:
            raise ValueError("rotated higher-order SH needs a native SH conversion")
        centers = centers @ transform[:3, :3].T + transform[:3, 3]
        xyzw = (Rotation.from_matrix(transform[:3, :3]) *
                Rotation.from_quat(quats[:, [1, 2, 3, 0]])).as_quat()
        quats = xyzw[:, [3, 0, 1, 2]]
    data = dict(centers=centers.astype(np.float32), scales=scales,
                quats_wxyz=quats.astype(np.float32), opacities=array(opacities).reshape(-1))
    if harmonics is not None:
        sh = array(harmonics)[:, :(degree + 1) ** 2, :]
        data.update(sh0=sh[:, :1], sh_rest=sh[:, 1:], sh_degree=degree,
                    colors=np.clip(.5 + .28209479177387814 * sh[:, 0], 0, 1))
    else:
        rgb = array(colors)
        # Preserve raw colors even outside display range through the DC band.
        data.update(colors=np.clip(rgb, 0, 1), sh0=((rgb - .5) / .28209479177387814)[:, None],
                    sh_degree=0)
    GaussianSplats(**data)
    if not len(centers) or not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("native map is empty or non-finite")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "gaussians.npz"
    np.savez_compressed(path, **data)
    keep = data['opacities'] > .5
    np.savez_compressed(directory / "points.npz", points=data['centers'][keep], colors=data['colors'][keep])
    return _receipt(directory, path, "gaussians", len(centers), metadata)


def save_points(directory, points, metadata=None):
    points = array(points)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("native surface is empty or non-finite")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "points.npz"
    np.savez_compressed(path, points=points)
    return _receipt(directory, path, "points", len(points), metadata)


def _receipt(directory, path, kind, count, metadata):
    record = {"schema_version": 1, "kind": kind, "artifact": path.name,
              "sha256": file_digest(path), "primitives": count,
              "coordinate_frame": "benchmark_world_y_up_meters",
              "source": "method_native", "additional_training": False,
              **(metadata or {})}
    write_json(directory / "native.json", record)
    return record


def validate_native(directory):
    import json
    directory = Path(directory)
    record = json.loads((directory / "native.json").read_text())
    path = (directory / record['artifact']).resolve()
    if (record.get('source') != 'method_native' or not path.is_relative_to(directory.resolve())
            or file_digest(path) != record['sha256']):
        raise ValueError("native artifact is missing, changed or invalid; no fallback reconstruction")
    return record
