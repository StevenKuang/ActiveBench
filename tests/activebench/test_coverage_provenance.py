"""Coverage denominator integrity and depth visibility contracts."""
import hashlib
import json

import numpy as np
import pytest

from activebench.common.camera import CameraIntrinsics
from activebench.eval.coverage import FrameObservation, coverage_from_frames, reference_provenance
from activebench.eval.surface_samples import SurfaceSamples


def reference():
    return np.array([[0., 0., -2.]]), np.array([[0., 0., 1.]])


def test_occlusion_and_duplicate_frames_preserve_denominator():
    points, normals = reference()
    intr = CameraIntrinsics(width=3, height=3, fx=1., fy=1., cx=1., cy=1.)
    clear = FrameObservation(np.eye(4), np.full((3, 3), 2.))
    blocked = FrameObservation(np.eye(4), np.full((3, 3), 1.))
    assert coverage_from_frames([blocked], points, normals, intr)['overall']['observed_frac'] == 0.
    result = coverage_from_frames([clear, clear, blocked], points, normals, intr)
    assert result['overall']['num_points'] == result['overall']['num_observed'] == 1
    assert result['overall']['observed_frac'] == 1.


@pytest.mark.parametrize('points,normals', [
    (np.empty((0, 3)), np.empty((0, 3))),
    (np.zeros((2, 3)), np.ones((1, 3))),
    (np.array([[np.nan, 0., 0.]]), np.array([[0., 0., 1.]])),
    (np.zeros((1, 3)), np.zeros((1, 3))),
])
def test_invalid_reference_rejected(points, normals):
    with pytest.raises(ValueError):
        SurfaceSamples(points, normals)


def test_config_roundtrip_and_historical_safe_repr(tmp_path):
    points, normals = reference()
    cfg = {'seed': 4, 'pitches_deg': [-65., 65.]}
    path = tmp_path / 'surface.npz'
    SurfaceSamples(points, normals, cfg).save(path)
    assert SurfaceSamples.load(path).config == cfg
    np.savez(path, points=points, normals=normals, config=repr({'pitches_deg': (-65., 65.)}))
    assert SurfaceSamples.load(path).config['pitches_deg'] == (-65., 65.)
    np.savez(path, points=points, normals=normals, config="__import__('os').getcwd()")
    with pytest.raises(ValueError):
        SurfaceSamples.load(path)


def test_frozen_gs_provenance_hash_and_point_identity(tmp_path):
    points, normals = reference()
    path = tmp_path / 'surface.npz'
    SurfaceSamples(points, normals, {'seed': 2}).save(path)
    result = reference_provenance(points, {'reference_path': path, 'scene_path': 'stage.gs.ply'})
    assert result['type'] == 'gs_rendered_surrogate'
    assert result['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert result['config'] == {'seed': 2}
    assert reference_provenance(points)['type'] == 'unknown'
    json.dumps(result, allow_nan=False)
    with pytest.raises(ValueError):
        reference_provenance(points + 1, {'reference_path': path})


def test_episode_result_preserves_api_and_frozen_metadata(tmp_path, monkeypatch):
    from activebench.eval import coverage
    points, normals = reference()
    path = tmp_path / 'reference.npz'
    SurfaceSamples(points, normals, {'voxel_size': .04}).save(path)
    intr = CameraIntrinsics(width=3, height=3, fx=1., fy=1., cx=1., cy=1.)
    monkeypatch.setattr(coverage, 'load_episode_frames', lambda _: (
        [FrameObservation(np.eye(4), np.full((3, 3), 2.))], intr))
    result = coverage.evaluate_episode_dir(tmp_path, points, normals,
        reference_metadata={'reference_path': path, 'type': 'gs_rendered_surrogate'})
    stored = json.loads((tmp_path / 'coverage.json').read_text())
    assert stored == result
    assert stored['reference']['sha256']
    assert stored['policy'] == 'reference_surface_observation_coverage'
    assert stored['overall']['observed_frac'] == 1.


def test_streaming_frames_equal_list():
    points, normals = reference()
    intr = CameraIntrinsics(width=3, height=3, fx=1., fy=1., cx=1., cy=1.)
    frames = [FrameObservation(np.eye(4), np.full((3, 3), 2.))] * 3
    assert coverage_from_frames(iter(frames), points, normals, intr) == coverage_from_frames(frames, points, normals, intr)
