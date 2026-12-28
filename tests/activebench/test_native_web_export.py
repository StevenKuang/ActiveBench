"""Native/common Spark discovery and world-frame PLY without duplicate NPZ."""
import json
from pathlib import Path

import numpy as np
import pytest

from activebench.configuration import file_digest
from activebench import web_export
from activebench.web_live import LiveBundleCache


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def native_campaign(tmp_path, monkeypatch):
    episode = tmp_path / 'campaign/cells/room__d0__s0__raum/episode'
    offline = tmp_path / 'campaign/offline/room__d0__s0/raum'
    model = episode / 'method/native_client/online_gaussians/gaussians.npz'
    model.parent.mkdir(parents=True)
    np.savez(model, centers=np.array([[1., 2., 3.]], np.float32), scales=np.array([[.1, .2, .3]], np.float32),
        quats_wxyz=np.array([[1., 0., 0., 0.]], np.float32), opacities=np.array([[.8]], np.float32),
        colors=np.array([[.2, .4, .6]], np.float32))
    common = offline / 'reconstructions/common-gsplat/gaussians.npz'
    common.parent.mkdir(parents=True)
    common.write_bytes(b'common')
    write(episode.parent / 'benchmark-run.json', dict(alias='raum', config=dict(seed=0,
        campaign=dict(scene='room', difficulty='d0'))))
    write(episode.parent / 'status.json', dict(acquisition='completed', qualification='qualified',
        comparable=True, offline_reconstruction='completed', offline_comparable=True, offline_output=str(offline),
        native_final_reconstruction=dict(status='exported', directory=str(model.parent), artifact=model.name)))
    transform = [[0., -1., 0., 4.], [1., 0., 0., 5.], [0., 0., 1., 6.], [0., 0., 0., 1.]]
    evaluation = episode / 'reconstructions/native-final-evaluation/eval.json'
    write(evaluation, dict(config=dict(backend='native', backend_metadata=dict(
        coordinate_frame='native_estimated_world_no_GT_orientation', evaluation_alignment=dict(
            evaluation_only=True, scale=1., transform_model_to_world=transform))),
        scored_artifact=dict(path=str(model), sha256=file_digest(model), source='method_native'),
        appearance_per_stratum=dict(all=dict(psnr=21.25))))
    # Export needs only this fixture summary; model conversion is real.
    from activebench import replay
    monkeypatch.setattr(replay, 'EpisodeReplay', lambda path, *, sources=None: type('Replay', (), {'summary': lambda *a: 'fixture'})())
    return episode, model, common, evaluation, transform


def test_native_common_discovery_has_no_duplicate_npz(native_campaign):
    episode, model, common, _, _ = native_campaign
    assert web_export.discover_reconstructions(episode) == {'common-gsplat': common, 'native-final-evaluation': model}
    assert not (episode / 'reconstructions/native-final-evaluation/gaussians.npz').exists()


def test_aligned_ply_preserves_canonical_model_and_visualizer_contract(native_campaign, tmp_path):
    episode, model, _, _, transform = native_campaign
    before = model.read_bytes()
    result = web_export.export_reconstruction(episode, tmp_path / 'web', 'data', 'native-final-evaluation')
    ply = (tmp_path / 'web' / result['ply']).read_bytes()
    offset = ply.index(b'end_header\n') + len(b'end_header\n')
    values = np.frombuffer(ply[offset:], np.float32).reshape(1, -1)
    np.testing.assert_allclose(values[0, :3], [2., 6., 9.])
    np.testing.assert_allclose(np.abs(values[0, 13:17]), [2**-.5, 0., 0., 2**-.5], atol=1e-6)
    assert result['native_final']['model_to_world'] == transform
    assert result['native_final']['alignment_baked_into_viewer_asset'] is True
    assert 'Native final PSNR: 21.250' in result['summary']
    assert model.read_bytes() == before
    assert not list((tmp_path / 'web').rglob('*.npz'))


@pytest.mark.parametrize('change', ['failed_acquisition', 'unverified', 'wrong_path', 'missing_alignment'])
def test_native_discovery_does_not_promote_invalid_results(native_campaign, change):
    episode, model, common, evaluation, _ = native_campaign
    if change in ('failed_acquisition', 'unverified'):
        path = episode.parent / 'status.json'
        status = json.loads(path.read_text())
        if change == 'failed_acquisition':
            status['acquisition'] = 'failed'
        else:
            status['native_final_reconstruction']['status'] = 'unavailable'
        write(path, status)
        assert 'native-final-evaluation' not in web_export.discover_reconstructions(episode)
    else:
        result = json.loads(evaluation.read_text())
        if change == 'wrong_path':
            result['scored_artifact']['path'] = str(common)
        else:
            del result['config']['backend_metadata']['evaluation_alignment']
        write(evaluation, result)
        with pytest.raises(ValueError):
            web_export.discover_reconstructions(episode)


def test_export_rejects_model_mutated_after_evaluation(native_campaign, tmp_path):
    episode, model, _, _, _ = native_campaign
    model.write_bytes(model.read_bytes() + b'changed')
    with pytest.raises(ValueError, match='changed after evaluation'):
        web_export.export_reconstruction(episode, tmp_path / 'web', 'data', 'native-final-evaluation')


def test_live_cache_key_tracks_alignment_receipt(native_campaign, tmp_path):
    episode, _, _, evaluation, _ = native_campaign
    cache = LiveBundleCache([], tmp_path / 'cache')
    first = cache._reconstruction_key(episode, 'native-final-evaluation')
    result = json.loads(evaluation.read_text())
    result['config']['backend_metadata']['evaluation_alignment']['transform_model_to_world'][0][3] += 1.
    write(evaluation, result)
    assert cache._reconstruction_key(episode, 'native-final-evaluation') != first


def test_aligned_export_never_silently_discards_high_order_sh(tmp_path):
    model = tmp_path / 'gaussians.npz'
    np.savez(model, sh_degree=1)
    with pytest.raises(ValueError, match='requires SH0'):
        web_export._aligned_native_ply(model, tmp_path / 'viewer.ply', np.eye(4), 1)
    assert not (tmp_path / 'viewer.ply').exists()
