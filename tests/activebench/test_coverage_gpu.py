"""coverage_from_frames_gpu: the same result as coverage_from_frames (float64 on the device)."""
import numpy as np
import pytest

from activebench.common.camera import CameraIntrinsics
from activebench.eval.coverage import CoverageParams, FrameObservation, coverage_from_frames, coverage_from_frames_gpu

torch = pytest.importorskip('torch')
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA device')


def scene(seed):
    """Points on a box room's walls/floor/ceiling seen by cameras inside, with depth rendered by z-buffer."""
    rng = np.random.default_rng(seed)
    n = 20000
    face = rng.integers(0, 6, n)
    p = rng.uniform(-3, 3, (n, 3))
    axis, sign = face // 2, np.where(face % 2, 1., -1.)
    p[np.arange(n), axis] = 3. * sign
    normals = np.zeros((n, 3))
    normals[np.arange(n), axis] = -sign  # facing inward
    K = CameraIntrinsics(width=64, height=48, fx=40., fy=40., cx=31.5, cy=23.5)
    frames = []
    for _ in range(12):
        yaw = rng.uniform(-np.pi, np.pi)
        c2w = np.eye(4)
        c2w[:3, :3] = [[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]]
        c2w[:3, 3] = rng.uniform(-1, 1, 3)
        # Planar depth of the box from this camera (OpenGL c2w -> OpenCV rays), plus a distractor patch.
        cv = c2w @ np.diag([1., -1., -1., 1.])
        u, v = np.meshgrid(np.arange(64), np.arange(48))
        rays = np.stack([(u - K.cx) / K.fx, (v - K.cy) / K.fy, np.ones_like(u, float)], -1) @ cv[:3, :3].T
        o = cv[:3, 3]
        t = np.min(np.where(rays != 0, (np.sign(rays) * 3. - o) / np.where(rays == 0, 1, rays), np.inf), axis=-1)
        depth = (t * 1.).astype(np.float32)  # rays have unit planar z, so t is the planar depth
        depth[10:20, 30:40] = 0.8  # occluder
        depth[0:3, 0:3] = 0.  # invalid depth
        frames.append(FrameObservation(c2w, depth))
    return frames, p.astype(np.float32), normals.astype(np.float32), K


@pytest.mark.parametrize('seed', [0, 1])
def test_gpu_result_equals_cpu(seed):
    frames, points, normals, K = scene(seed)
    cpu = coverage_from_frames(frames, points, normals, K, CoverageParams())
    gpu = coverage_from_frames_gpu(frames, points, normals, K, CoverageParams(), prefetch=2)
    assert cpu['overall']['num_observed'] > 1000  # a meaningful case
    same(gpu, cpu)


def same(a, b):
    """Counts and flags exactly equal; floats to 1e-12 (the device's summation order differs by ulps)."""
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            same(a[key], b[key])
    elif isinstance(a, float):
        assert a == pytest.approx(b, rel=1e-12, abs=1e-15)
    else:
        assert a == b
