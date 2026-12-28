"""Evaluation-only gauge contracts; no simulator, CUDA, training or model copy."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from activebench.configuration import file_digest
from activebench.eval.reconstruction import GaussianSplats, ReconstructionRender
from activebench.eval import retrain


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def splats():
    return GaussianSplats(centers=np.array([[1., 2., 3.]]), scales=np.ones((1, 3)),
        quats_wxyz=np.array([[1., 0., 0., 0.]]), opacities=np.array([.8]),
        colors=np.ones((1, 3)), sh_rest=np.arange(9.).reshape(1, 3, 3), sh_degree=1)


def test_camera_remapping_preserves_sh_and_world_geometry():
    calls = []
    original = splats()
    model = SimpleNamespace(metadata={'renderer': 'fixture'}, num_loaded=1,
        gaussian_splats=lambda: original,
        render=lambda pose, camera=None: calls.append((pose, camera)) or ReconstructionRender(np.zeros((1, 1, 3)), None))
    transform = np.array([[0., -1., 0., 4.], [1., 0., 0., 5.], [0., 0., 1., 6.], [0., 0., 0., 1.]])
    aligned = retrain.EvaluationAlignedGaussian(model, transform)
    camera = object()
    aligned.render(transform, camera)
    np.testing.assert_allclose(calls[0][0], np.eye(4), atol=1e-12)
    assert calls[0][1] is camera
    world = aligned.gaussian_splats()
    np.testing.assert_allclose(world.centers, [[2., 6., 9.]])
    np.testing.assert_array_equal(world.sh_rest, original.sh_rest)
    np.testing.assert_array_equal(original.centers, [[1., 2., 3.]])
    assert aligned.metadata['evaluation_alignment']['scale'] == 1.


@pytest.mark.parametrize('bad', [np.diag([2., 2., 2., 1.]), np.diag([-1., 1., 1., 1.]),
    np.full((4, 4), np.nan), np.eye(3)])
def test_alignment_rejects_scale_reflection_nonfinite_and_wrong_shape(bad):
    with pytest.raises(ValueError, match='rigid SE3'):
        retrain.EvaluationAlignedGaussian(object(), bad)


def test_external_model_requires_identity_and_estimated_gauge_alignment(tmp_path):
    model = tmp_path / 'gaussians.npz'
    model.write_bytes(b'identity-only-preflight')
    metadata = dict(kind='gaussians', source='method_native', additional_training=False,
        sha256=file_digest(model), coordinate_frame='native_estimated_world_no_GT_orientation')
    with pytest.raises(ValueError, match='requires evaluator-only rigid alignment'):
        retrain.run_retrain_eval(tmp_path, tmp_path / 'unused.npz',
            config=retrain.RetrainConfig(backend='native'), native_model_path=model,
            native_model_metadata=metadata)
    metadata['sha256'] = '0' * 64
    with pytest.raises(ValueError, match='missing, changed or invalid'):
        retrain.run_retrain_eval(tmp_path, tmp_path / 'unused.npz',
            config=retrain.RetrainConfig(backend='native'), native_model_path=model,
            native_model_metadata=metadata, model_to_world=np.eye(4))


def test_shared_surface_column_opacity_loads_without_rewriting(tmp_path, monkeypatch):
    import torch
    from activebench.eval import gsplat_backend
    monkeypatch.setattr(gsplat_backend, 'ensure_gsplat_build_env', lambda: None)
    monkeypatch.setattr(torch.Tensor, 'cuda', lambda self: self)
    path = tmp_path / 'gaussians.npz'
    np.savez(path, centers=np.ones((1, 3)), scales=np.ones((1, 3)),
        quats_wxyz=np.array([[1., 0., 0., 0.]]), opacities=np.array([[.8]]), colors=np.ones((1, 3)))
    before = path.read_bytes()
    model = retrain.NpzGaussianReconstruction(path)
    assert model._opacities.shape == (1,)
    assert model.gaussian_splats().opacities.shape == (1,)
    assert path.read_bytes() == before


def test_external_native_eval_reuses_pipeline_and_original_model(tmp_path, monkeypatch):
    from PIL import Image
    episode = tmp_path / 'episode'
    episode.mkdir()
    write(episode / 'manifest.json', dict(method=dict(name='raum')))
    model = episode / 'original-terminal.npz'
    model.write_bytes(b'unchanged-existing-native')
    metadata = dict(kind='gaussians', source='method_native', additional_training=False,
        sha256=file_digest(model), coordinate_frame='native_estimated_world_no_GT_orientation', method='raum')
    frame = dict(file_path='rgb.png', depth_path='depth.npy',
        transform_matrix=np.diag([1., -1., -1., 1.]).tolist())
    write(episode / 'transforms.json', dict(w=8, h=6, fl_x=7., fl_y=7., frames=[frame]))
    write(episode / 'transforms_eval.json', dict(w=8, h=6, fl_x=7., fl_y=7., frames=[frame]))
    Image.fromarray(np.full((6, 8, 3), 128, np.uint8)).save(episode / 'rgb.png')
    np.save(episode / 'depth.npy', np.ones((6, 8)))
    surface = tmp_path / 'surface.npz'
    np.savez(surface, points=np.array([[5., 2., 3.]]), normals=np.array([[0., 1., 0.]]))
    calls = []
    class Saved:
        def __init__(self, path, **kwargs):
            assert path == model
            self.num_loaded = 1
            self.metadata = dict(renderer='fixture', primitive_model='gaussian_3d_v1')
        def render(self, pose, camera=None):
            calls.append(pose.copy())
            return ReconstructionRender(np.full((6, 8, 3), .5), np.ones((6, 8)))
        def gaussian_splats(self):
            return splats()
    monkeypatch.setattr(retrain, 'NpzGaussianReconstruction', Saved)
    monkeypatch.setattr(retrain, '_load_lpips_model', lambda *a: None)
    monkeypatch.setattr(retrain, '_torch_ssim', lambda *a: .5)
    transform = np.eye(4)
    transform[0, 3] = 4.
    result = retrain.run_retrain_eval(episode, surface, config=retrain.RetrainConfig(
        backend='native', run_name='native-final-evaluation', train_iterations=1234, save_renders=True),
        native_model_path=model, native_model_metadata=metadata, model_to_world=transform)
    assert result['config']['train_iterations'] == 0
    assert result['scored_artifact']['path'] == str(model)
    assert result['geometry']['accuracy']['mean'] == 0.
    assert calls[0][0, 3] == -4.
    assert not list((episode / 'reconstructions').rglob('gaussians.npz'))
    assert model.read_bytes() == b'unchanged-existing-native'
    assert result['config']['backend_metadata']['evaluation_alignment']['evaluation_only'] is True
