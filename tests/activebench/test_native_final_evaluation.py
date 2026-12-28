"""Evaluation-only gauge contracts; no simulator, CUDA, training or model copy."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from activebench.configuration import file_digest
from activebench.eval.reconstruction import GaussianSplats, ReconstructionRender
from activebench.eval import retrain


@pytest.fixture
def helper():
    from activebench.eval import native_final
    return native_final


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


@pytest.fixture
def saved_raum(tmp_path):
    episode = tmp_path / 'episode'
    native = episode / 'method/online_gaussians'
    native.mkdir(parents=True)
    raw = episode / 'method/joint_state/surfaces/00000002.npz'
    raw.parent.mkdir(parents=True)
    # Export inventory deliberately ordered later-camera first. Anchor choice
    # must be chronological and must not assume the first exposure was retained.
    poses = np.array([[-1., 0., 0., 0., 0., 0., 1.], [0., 0., 0., 0., 0., 0., 1.]], np.float32)
    arrays = dict(centers=np.ones((1, 3), np.float32), scales=np.ones((1, 3), np.float32),
        rotations=np.array([[1., 0., 0., 0.]], np.float32), opacities=np.array([[.8]], np.float32),
        colors=np.ones((1, 3), np.float32), source_poses_w2c=poses, birth_source_indices=np.array([3]))
    np.savez(raw, **arrays)
    model = native / 'gaussians.npz'
    np.savez_compressed(model, **arrays, quats_wxyz=arrays['rotations'])
    refs = dict(source_ids=['stream:000009', 'stream:000003'], source_indices=[9, 3], source_times_s=[.9, .3])
    descriptor = dict(path=str(raw), sha256=file_digest(raw), metadata=refs)
    manifest = episode / 'method/joint_state/manifests/00000002.json'
    write(manifest, dict(gaussian_surface=descriptor, estimator_world_gauge='native_estimated_world_no_GT_orientation',
        estimator_instance_id='episode:native:123', estimator_gauge_generation=2))
    publication = dict(manifest_path=str(manifest), manifest_sha256=file_digest(manifest), revision=2)
    source = dict(descriptor=descriptor, publication=publication, estimator_instance_id='episode:native:123', estimator_gauge_generation=2)
    write(native / 'export.json', dict(source=source, final_optimization=False, finite_gaussians=True))
    frames = []
    for index, stamp, x in [(9, .9, 5.), (3, .3, 4.)]:
        cv = np.eye(4)
        cv[0, 3] = x
        frames.append(dict(source_id='stream:%06d' % index, source_index=index, time=stamp,
            transform_matrix=(cv @ np.diag([1., -1., -1., 1.])).tolist()))
    write(episode / 'transforms_sensors.json', dict(evaluator_only=True, frames=frames))
    final = dict(status='exported', reused_existing_terminal_export=True, directory=str(native),
        artifact='gaussians.npz', method_receipt='export.json', gaussian_count=1)
    persistence = dict(complete=True, native_publication_authentication=dict(terminal_export=dict(
        verified=True, source_revision=2, source_manifest_sha256=publication['manifest_sha256'], gaussian_count=1)))
    return episode, final, persistence


def test_exact_source_anchor_fixed_scale_without_copy(helper, saved_raum):
    episode, final, persistence = saved_raum
    before = {p: p.read_bytes() for p in episode.rglob('*') if p.is_file()}
    model, transform, metadata = helper.raum_alignment(episode, final, persistence)
    np.testing.assert_allclose(transform[:3, 3], [4., 0., 0.])
    assert metadata['alignment']['anchor_source_index'] == 3
    assert metadata['alignment']['scale'] == 1.
    assert metadata['alignment']['translation_rmse_m'] == 0.
    assert metadata['additional_training'] is False
    assert model == Path(final['directory']) / 'gaussians.npz'
    assert {p: p.read_bytes() for p in episode.rglob('*') if p.is_file()} == before


@pytest.mark.parametrize('mutation', ['source_time', 'model', 'surface', 'manifest', 'unverified'])
def test_raum_alignment_refuses_changed_inputs(helper, saved_raum, mutation):
    episode, final, persistence = saved_raum
    if mutation == 'source_time':
        path = episode / 'transforms_sensors.json'
        payload = json.loads(path.read_text())
        payload['frames'][0]['time'] += .001
        write(path, payload)
    elif mutation == 'model':
        path = Path(final['directory']) / 'gaussians.npz'
        with np.load(path) as data:
            arrays = {k: data[k] for k in data.files}
        arrays['centers'][0, 0] += 1.
        np.savez_compressed(path, **arrays)
    elif mutation == 'surface':
        path = next(episode.glob('**/surfaces/*.npz'))
        path.write_bytes(path.read_bytes() + b'changed')
    elif mutation == 'manifest':
        path = next(episode.glob('**/manifests/*.json'))
        path.write_text(path.read_text() + '\n')
    else:
        persistence['native_publication_authentication']['terminal_export']['verified'] = False
    with pytest.raises(ValueError):
        helper.raum_alignment(episode, final, persistence)


def _as_shared_memory_handoff(episode, final):
    """Rewrite saved_raum into the shared_memory_v1 layout of a campaign run:
    the export names the live /dev/shm root, the run's end archived that root into the episode."""
    native = episode / 'method/native_client/native'
    archive = native / 'joint_state'
    archive.parent.mkdir(parents=True, exist_ok=True)
    (episode / 'method/joint_state').rename(archive)
    export = Path(final['directory']) / 'export.json'
    report = json.loads(export.read_text())
    descriptor = dict(report['source']['descriptor'], path='surfaces/00000002.npz')
    manifest = archive / 'manifests/00000002.json'
    write(manifest, dict(json.loads(manifest.read_text()), gaussian_surface=descriptor))
    report['source']['descriptor'] = descriptor
    report['source']['publication'] = dict(report['source']['publication'], manifest_sha256=file_digest(manifest),
        manifest_path='/dev/shm/raum-joint-state/7993160da09c/joint_state/manifests/00000002.json')
    write(export, report)
    write(native / 'shared-memory-archive.json', dict(policy='shared_memory_v1_manifests_components_final_surface',
        archive=str(archive), final_surface_manifest='surfaces/00000002.json'))
    return report['source']['publication']['manifest_sha256']


def _replay(monkeypatch, persistence, **change):
    """Stand-in for raum.perception.checkpoint._authenticate on the archive (the method's audited replay)."""
    pytest.importorskip('raum.perception.checkpoint')   # the method's replay; absent from the release
    from raum.perception import checkpoint
    terminal = persistence['native_publication_authentication']['terminal_export']
    calls = []
    def authenticate(root):
        calls.append(Path(root))
        replay = dict(present=True, verified=True, source_revision=terminal['source_revision'],
                      source_manifest_sha256=terminal['source_manifest_sha256'], gaussian_count=terminal['gaussian_count'])
        replay.update(change)
        return dict(content_audit_policy='shared_memory_v1', terminal_export=replay)
    monkeypatch.setattr(checkpoint, '_authenticate', authenticate)
    return calls


def test_shared_memory_handoff_resolves_into_the_archive_with_the_same_alignment(helper, saved_raum, monkeypatch):
    episode, final, persistence = saved_raum
    expected = helper.raum_alignment(episode, final, persistence)[1]
    digest = _as_shared_memory_handoff(episode, final)
    persistence['native_publication_authentication']['terminal_export']['source_manifest_sha256'] = digest
    calls = _replay(monkeypatch, persistence)
    model, transform, metadata = helper.raum_alignment(episode, final, persistence)
    np.testing.assert_array_equal(transform, expected)
    assert metadata['alignment']['anchor_source_index'] == 3
    assert calls == [episode.resolve()]  # the archive was re-authenticated by the method's own replay


@pytest.mark.parametrize('change', [dict(verified=False), dict(gaussian_count=2), dict(source_revision=1),
                                    dict(source_manifest_sha256='0' * 64)])
def test_shared_memory_handoff_refuses_a_replay_that_does_not_verify_the_same_model(helper, saved_raum,
                                                                                     monkeypatch, change):
    episode, final, persistence = saved_raum
    digest = _as_shared_memory_handoff(episode, final)
    persistence['native_publication_authentication']['terminal_export']['source_manifest_sha256'] = digest
    _replay(monkeypatch, persistence, **change)
    with pytest.raises(ValueError, match='re-authenticate'):
        helper.raum_alignment(episode, final, persistence)


@pytest.mark.parametrize('mutation', ['archived_manifest', 'archived_surface', 'archive_outside', 'no_record'])
def test_shared_memory_handoff_still_refuses_changed_or_unarchived_inputs(helper, saved_raum, mutation, tmp_path,
                                                                          monkeypatch):
    episode, final, persistence = saved_raum
    digest = _as_shared_memory_handoff(episode, final)
    persistence['native_publication_authentication']['terminal_export']['source_manifest_sha256'] = digest
    _replay(monkeypatch, persistence)
    record = episode / helper.SHARED_MEMORY_ARCHIVE
    if mutation == 'archived_manifest':
        path = next(episode.glob('**/joint_state/manifests/*.json'))
        path.write_text(path.read_text() + '\n')
    elif mutation == 'archived_surface':
        path = next(episode.glob('**/joint_state/surfaces/*.npz'))
        path.write_bytes(path.read_bytes() + b'changed')
    elif mutation == 'archive_outside':
        outside = tmp_path / 'elsewhere'
        (episode / 'method/native_client/native/joint_state').rename(outside)
        write(record, dict(json.loads(record.read_text()), archive=str(outside)))
    else:
        record.unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        helper.raum_alignment(episode, final, persistence)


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


@pytest.mark.parametrize('method,family', [pytest.param('activegs', 'activegs_surfel_2d_v1', marks=pytest.mark.archived_entry),
                                           ('gavis','gaussian_3d_v1')])
@pytest.mark.parametrize('missing_class_summary', [False, True])
def test_two_native_catalogs_share_unchanged_model_and_correct_renderer(tmp_path, monkeypatch, method, family, missing_class_summary):
    from activebench.eval import native_final
    cell = tmp_path/'cell'
    episode = cell/'episode'
    native = episode/'reconstructions'/'native'
    native.mkdir(parents=True)
    model = native/'gaussians.npz'
    model.write_bytes(b'CPU synthetic model; evaluator is stubbed')
    metadata = dict(schema_version=1, source='method_native', kind='gaussians', artifact='gaussians.npz',
        sha256=file_digest(model), additional_training=False, coordinate_frame='benchmark_world_y_up_meters',
        method=method, model='released_online_gaussian_map')
    write(native/'native.json', metadata)
    write(episode/'manifest.json', dict(method=dict(name=method)))
    write(cell/'status.json', dict(acquisition='completed', comparable=True,
        native_final_reconstruction=dict(status='exported', directory=str(native), artifact='gaussians.npz',
            native_sha256=file_digest(native/'native.json'), sha256=file_digest(model))))
    calls = []
    def score(episode_dir, samples, *, config, eval_set_dir, native_model_path, native_model_metadata, model_to_world):
        assert config.backend == 'native' and config.eval_only and config.train_iterations == 0
        assert native_model_path == model and model_to_world is None
        assert retrain._native_primitive_model(episode_dir,native_model_metadata) == family
        calls.append(config.run_name)
        path = episode_dir/'reconstructions'/config.run_name/'eval.json'
        result = dict(appearance_per_stratum={'all':dict(psnr=20.)})
        write(path,result)
        if not missing_class_summary or config.run_name != 'native-final-regional':
            write(path.parent/'eval_shared.json', dict(class_psnr={'d1':dict(severe=dict(n=1,psnr=19.),clean=dict(n=1,psnr=21.))}))
        return result
    monkeypatch.setattr(retrain,'run_retrain_eval',score)
    for name in ('cube','regional'):
        write(tmp_path/name/'transforms_eval_shared.json', dict(frames=[]))
    before = model.read_bytes()
    if missing_class_summary:
        with pytest.raises(ValueError,match='class summary is missing'):
            native_final.evaluate(cell,tmp_path/'surface.npz',tmp_path/'cube',tmp_path/'regional')
        assert model.read_bytes() == before
        return
    result = native_final.evaluate(cell,tmp_path/'surface.npz',tmp_path/'cube',tmp_path/'regional')
    assert result['complete'] and not result['additional_training'] and not result['online_credit']
    assert calls == ['native-final-evaluation','native-final-regional']
    assert set(result['evaluations']) == {'cube','regional'}
    for record in result['evaluations'].values():
        assert file_digest(Path(record['shared_path'])) == record['shared_sha256']
    assert model.read_bytes() == before
    assert len(list(episode.rglob('gaussians.npz'))) == 1
    with pytest.raises(ValueError,match='output exists'):
        native_final.evaluate(cell,tmp_path/'surface.npz',tmp_path/'cube',tmp_path/'regional')


# ---- post-deadline refinement of the RAUM terminal model: a separately labelled measurement ----

def refined_cell(tmp_path, saved_raum, **receipt_change):
    episode, final, persistence = saved_raum
    cell = episode.parent
    write(episode / 'manifest.json', dict(method=dict(name='raum')))
    write(cell / 'status.json', dict(acquisition='completed', comparable=True, terminal_persistence=persistence,
        native_final_reconstruction=dict(final, provider='raum_existing_terminal_export')))
    terminal = episode / 'method/online_gaussians/gaussians.npz'
    refined = tmp_path / 'outside-the-root' / 'refined'
    refined.mkdir(parents=True)
    with np.load(terminal) as first:
        arrays = {key: first[key] for key in first.files}
    arrays['centers'] = arrays['centers'] + .25   # trained after the acquisition
    arrays.update(receipt_change.pop('arrays', {}))
    np.savez(refined / 'gaussians.npz', **arrays)
    receipt = dict(schema='raum_post_deadline_refinement_v1', post_deadline=True, additional_training=True,
        online_credit=False, input=dict(gaussians_sha256=file_digest(terminal)),
        output=dict(sha256=file_digest(refined / 'gaussians.npz'), gaussian_count=1),
        settings=dict(steps=4000), timing=dict(train_wall_s=25.), dynamic_suppression=dict(enabled=True))
    for key, value in receipt_change.items():
        if isinstance(value, dict):
            receipt[key] = dict(receipt[key], **value)
        else:
            receipt[key] = value
    write(refined / 'refinement.json', receipt)
    for name in ('cube', 'regional'):
        write(tmp_path / name / 'transforms_eval_shared.json', dict(frames=[]))
    return cell, episode, terminal, refined


def test_refined_model_is_scored_as_a_labelled_post_deadline_measurement(tmp_path, helper, saved_raum, monkeypatch):
    cell, episode, terminal, refined = refined_cell(tmp_path, saved_raum)
    status = json.loads((cell / 'status.json').read_text())
    expected_transform = helper.raum_alignment(episode, status['native_final_reconstruction'],
                                                  status['terminal_persistence'])[1]
    calls = []

    def score(episode_dir, samples, *, config, eval_set_dir, native_model_path, native_model_metadata, model_to_world):
        assert config.backend == 'native' and config.eval_only and config.train_iterations == 0
        assert native_model_path == refined / 'gaussians.npz' and np.allclose(model_to_world, expected_transform)
        declaration = native_model_metadata['post_deadline_refinement']
        assert native_model_metadata['additional_training'] is True and declaration['post_deadline'] is True
        assert declaration['online_credit'] is False and declaration['input_sha256'] == file_digest(terminal)
        assert native_model_metadata['sha256'] == file_digest(refined / 'gaussians.npz')
        assert 'color_limitation' not in native_model_metadata
        calls.append(config.run_name)
        result = dict(appearance_per_stratum={'all': dict(psnr=24., ssim=.8, lpips=.3)})
        write(episode_dir / 'reconstructions' / config.run_name / 'eval.json', result)
        return result
    monkeypatch.setattr(retrain, 'run_retrain_eval', score)
    before = terminal.read_bytes()
    result = helper.evaluate_refined(cell, refined, tmp_path / 'surface.npz', tmp_path / 'cube', tmp_path / 'regional')
    assert result['complete'] and result['additional_training'] is True and result['online_credit'] is False
    assert result['label'] == 'post_deadline_refinement' and result['schema'] == 'activebench_native_refined_evaluation_v1'
    assert calls == ['native-refined-evaluation', 'native-refined-regional']   # never the native-final names
    assert result['terminal_model_sha256'] == file_digest(terminal) and terminal.read_bytes() == before
    assert result['evaluations']['cube']['psnr'] == 24. and result['refinement']['steps'] == 4000
    with pytest.raises(ValueError, match='output exists'):
        helper.evaluate_refined(cell, refined, tmp_path / 'surface.npz', tmp_path / 'cube', tmp_path / 'regional')


@pytest.mark.parametrize('change', [
    dict(schema='something_else'), dict(post_deadline=False), dict(additional_training=False), dict(online_credit=True),
    dict(input=dict(gaussians_sha256='0' * 64)),             # refined from another model than the authenticated one
    dict(output=dict(sha256='0' * 64)), dict(output=dict(gaussian_count=2)),
    dict(arrays=dict(source_poses_w2c=np.zeros((2, 7), np.float32))),   # keyframe poses must stay the export's
])
def test_refined_evaluation_refuses_a_receipt_that_does_not_bind_the_terminal_model(tmp_path, helper, saved_raum,
                                                                                    monkeypatch, change):
    change = dict(change)
    poses_changed = 'arrays' in change
    cell, episode, terminal, refined = refined_cell(tmp_path, saved_raum, **change)
    if poses_changed:   # the receipt of the changed file is consistent; only the poses differ
        receipt = json.loads((refined / 'refinement.json').read_text())
        receipt['output']['sha256'] = file_digest(refined / 'gaussians.npz')
        write(refined / 'refinement.json', receipt)
    monkeypatch.setattr(retrain, 'run_retrain_eval', lambda *a, **k: pytest.fail('scorer reached'))
    with pytest.raises(ValueError, match='does not bind the authenticated terminal model'):
        helper.evaluate_refined(cell, refined, tmp_path / 'surface.npz', tmp_path / 'cube')
    assert not (episode / 'reconstructions').exists()


def test_refined_evaluation_is_defined_for_the_raum_terminal_export_only(tmp_path, helper, saved_raum):
    cell, episode, terminal, refined = refined_cell(tmp_path, saved_raum)
    status = json.loads((cell / 'status.json').read_text())
    status['native_final_reconstruction']['provider'] = 'native_final_gaussian_export_v1'
    write(cell / 'status.json', status)
    with pytest.raises(ValueError, match='RAUM terminal export'):
        helper.evaluate_refined(cell, refined, tmp_path / 'surface.npz', tmp_path / 'cube')
    write(cell / 'status.json', dict(status, comparable=False))
    with pytest.raises(ValueError, match='completed comparable acquisition'):
        helper.evaluate_refined(cell, refined, tmp_path / 'surface.npz', tmp_path / 'cube')


def test_scorer_accepts_trained_models_only_as_declared_post_deadline_refinements(tmp_path):
    model = tmp_path / 'gaussians.npz'
    model.write_bytes(b'identity-only-preflight')
    metadata = dict(kind='gaussians', source='method_native', additional_training=True,
        sha256=file_digest(model), coordinate_frame='native_estimated_world_no_GT_orientation')

    def run(record, **extra):
        return retrain.run_retrain_eval(tmp_path, tmp_path / 'unused.npz', config=retrain.RetrainConfig(backend='native'),
                                        native_model_path=model, native_model_metadata=record, **extra)
    for declaration in (None, {}, dict(post_deadline=True), dict(post_deadline=True, online_credit=True),
                        dict(post_deadline=False, online_credit=False)):
        record = dict(metadata) if declaration is None else dict(metadata, post_deadline_refinement=declaration)
        with pytest.raises(ValueError, match='missing, changed or invalid'):
            run(record, model_to_world=np.eye(4))
    declared = dict(metadata, post_deadline_refinement=dict(post_deadline=True, online_credit=False))
    # past the identity gate: the next check is the estimated-gauge alignment
    with pytest.raises(ValueError, match='requires evaluator-only rigid alignment'):
        run(declared)
