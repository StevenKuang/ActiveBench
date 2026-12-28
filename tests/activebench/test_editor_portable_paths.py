"""Portable ${VAR} project paths: the editor reads the files a tracked campaign names, keeps its text.

The default-campaign tests open configs/campaign/default.yaml through the backend API with the four
path roots set (ACTIVEBENCH_ROOT is this checkout, the others come from the environment or
root_defaults()). They skip when the external simulator/humanoid assets are not installed. The
relocation and expansion contracts use small synthetic files and always run. CPU only; no simulator.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from activebench.configuration import expand_values, file_digest, root_defaults
from activebench.file_identity import matches
from campaign_editor.backends.activebench.actor_library import _roots, extend_actor_library
from campaign_editor.backends.activebench.backend import ActiveBenchBackend
from campaign_editor.backends.activebench.campaign import load_export
from campaign_editor.backends.activebench.cutaway_framing import editing_frame
from campaign_editor.backends.activebench.document import (
    DIFFICULTIES, collision_requirements, compile_scene, export_project, import_project, validate_project)
from campaign_editor.backends.activebench.measurements import source_fingerprint
from campaign_editor.paths import child_key, expand, is_portable, local_path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / 'configs' / 'campaign' / 'default.yaml'
SCENES = ('apartment_1', 'mp3d_17DRP5sb8fy', 'interior_0007', 'interior_0044')
ROOTS = ('ACTIVEBENCH_ROOT', 'ACTIVEBENCH_DATA', 'HABITAT_SIM_ROOT', 'HABITAT_GS_ROOT')
UNSET = 'CAMPAIGN_EDITOR_PORTABLE_TEST_UNSET'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- expansion contract (always runs)

def test_values_without_variables_keep_their_meaning_and_do_not_import_the_platform(tmp_path):
    script = '''
import importlib.abc, os, sys
from pathlib import Path
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'activebench' or fullname.startswith('activebench.'):
            raise AssertionError('plain path imported the platform: ' + fullname)
sys.meta_path.insert(0, Block())
from campaign_editor.paths import local_path, is_portable
assert local_path('/abs/a.glb') == Path('/abs/a.glb')
assert local_path('~/a.glb') == Path.home() / 'a.glb'
assert local_path('rel/a.glb', base='/base') == Path('/base/rel/a.glb')
assert local_path('/abs/a.glb', base='/base') == Path('/abs/a.glb')
assert not is_portable('/abs/a.glb') and is_portable('${ACTIVEBENCH_DATA}/a') and is_portable('$HOME/a')
print('ok')
'''
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), PYTHONDONTWRITEBYTECODE='1')
    result = subprocess.run([sys.executable, '-c', script], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0 and result.stdout.strip() == 'ok', result.stdout + result.stderr


def test_portable_values_follow_the_platform_expansion(monkeypatch, tmp_path):
    monkeypatch.setenv('ACTIVEBENCH_DATA', str(tmp_path / 'data'))
    assert local_path('${ACTIVEBENCH_DATA}/assets/a.urdf') == tmp_path / 'data/assets/a.urdf'
    assert local_path('$ACTIVEBENCH_DATA/a.urdf') == tmp_path / 'data/a.urdf'
    monkeypatch.delenv('HABITAT_GS_ROOT', raising=False)
    assert expand('${HABITAT_GS_ROOT}/data/x.gs.ply') == root_defaults()['HABITAT_GS_ROOT'] + '/data/x.gs.ply'
    monkeypatch.delenv(UNSET, raising=False)
    with pytest.raises(ValueError, match='unresolved environment variable'):
        local_path('${%s}/x.npz' % UNSET)


def test_dependency_keys_inherit_the_portable_root():
    parent = '${HABITAT_SIM_ROOT}/data/replica/configs/objects/box.object_config.json'
    assert child_key(parent, '../../objects/box.glb') == '${HABITAT_SIM_ROOT}/data/replica/objects/box.glb'
    assert child_key(parent, 'box.navmesh') == '${HABITAT_SIM_ROOT}/data/replica/configs/objects/box.navmesh'
    for value in ('/abs/box.glb', '~/box.glb', '', None, '${OTHER}/box.glb'):
        assert child_key(parent, value) is None
    assert child_key('/abs/configs/box.object_config.json', 'box.glb') is None


def test_unresolved_variables_are_explicit_never_a_silent_missing_file(monkeypatch):
    monkeypatch.delenv(UNSET, raising=False)
    config = dict(episode=dict(collision='swept3d_v1', collision_config=dict(
        proxy_path='${%s}/proxy.npz' % UNSET, proxy_sha256='0' * 64, body_radius_m=.15, contact_margin_m=.005)))
    result = collision_requirements(config, dict(body_radius_m=.15, contact_margin_m=.005))
    assert result['requires_prepare_collision'] is True
    assert any('unresolved environment variable' in reason for reason in result['reasons'])


def test_standard_human_roots_include_the_portable_data_root(monkeypatch, tmp_path):
    monkeypatch.setenv('ACTIVEBENCH_DATA', str(tmp_path / 'data'))
    roots = _roots([], dict(objects=[], humans=[]), True)
    assert (tmp_path / 'data/assets/habitat_humanoids').resolve() in roots
    assert (tmp_path / 'data/assets/habitat_humanoids').resolve() not in _roots([], dict(objects=[], humans=[]), False)


def test_portable_stage_chain_keeps_portable_identity_keys(monkeypatch, tmp_path):
    """Dependencies a portable stage declares relatively (nested stage, glTF payloads, nav asset)
    are recorded under the joined portable text; each key expands to the hashed file."""
    from campaign_editor.backends.activebench.document import new_project
    data = tmp_path / 'data'
    monkeypatch.setenv('ACTIVEBENCH_DATA', str(data))

    def write(relative, payload):
        path = data / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload if isinstance(payload, bytes) else json.dumps(payload).encode())
        return path
    files = [write('source/model.gltf', {'asset': {'version': '2.0'}, 'buffers': [{'uri': 'mesh.bin'}],
                                         'images': [{'uri': 'wall%20colour.png'}]}),
             write('source/mesh.bin', b'vertex data fixture'), write('source/wall colour.png', b'texture'),
             write('stages/metadata/render.stage_config.json', {'render_asset': '../../source/model.gltf'}),
             write('stages/calibrated.navmesh', b'metric navigation mesh'),
             write('stages/metric.stage_config.json', {'render_asset': 'metadata/render.stage_config.json',
                                                      'nav_asset': 'calibrated.navmesh'})]
    project = new_project([dict(
        habitat=dict(scene_path='${ACTIVEBENCH_DATA}/stages/metric.stage_config.json', width=64, height=48, hfov=90.),
        campaign=dict(scene='calibrated-room', difficulty='d0'), start_pose=[0., 1.3, 0., 0., 0.], seed=0,
        motion=dict(speed=.5, yaw_rate_deg=60., pitch_rate_deg=60., body_radius_m=.15),
        episode=dict(max_sim_time=2., clock_mode='realtime_wall_v1', collision='none'),
        distractors=[], humans=[])])
    result = export_project(project, tmp_path / 'export')
    identities = result['manifest']['external_asset_identities']
    assert set(identities) == {'${ACTIVEBENCH_DATA}/' + str(p.relative_to(data)) for p in files}
    for key, record in identities.items():
        assert record == dict(sha256=file_digest(local_path(key)), bytes=local_path(key).stat().st_size)
    assert load_export(tmp_path / 'export' / 'campaign.yaml')['external_missing'] == []
    files[1].write_bytes(b'vertex data CHANGED')
    with pytest.raises(ValueError, match='external simulator asset changed'):
        load_export(tmp_path / 'export' / 'campaign.yaml')


# ---------------------------------------------------------------- packaged floor-raster relocation

@pytest.fixture
def packaged_raster(tmp_path, monkeypatch):
    """A floor raster packaged as scenes/<scene>/actors/<round>/... with its byte-copied round receipt."""
    package = tmp_path / 'checkout'
    monkeypatch.setenv('ACTIVEBENCH_ROOT', str(package))
    model = tmp_path / 'room.gs.ply'
    model.write_bytes(b'Original model stays unopened')
    nav = np.zeros((4, 5), dtype=bool)
    nav[1, 1] = nav[1, 2] = True
    arrays = dict(origin=np.array([-2., 3.]), cell=.5, nav=nav,
                  support_y=np.where(nav, 1., np.nan), floor_supported=nav.copy())
    relative = Path('2026-10-28-round/geometry/room')

    def build(scene_dir='room', declared_tail=relative, declared_sha=None, source_scene=None):
        folder = package / 'scenes' / scene_dir / 'actors' / relative
        folder.mkdir(parents=True, exist_ok=True)
        grid, receipt = folder / 'support.npz', folder / 'receipt.json'
        np.savez_compressed(grid, **arrays)
        proof = dict(scene_id='room', source_scene=source_scene or str(model), geometry=dict(
            path='/author/checkout/experiments/rounds/' + str(declared_tail / 'support.npz'),
            sha256=declared_sha or sha(grid)))
        receipt.write_text(json.dumps(proof))
        portable = '${ACTIVEBENCH_ROOT}/' + str(folder.relative_to(package))
        scene = dict(id='room', config=dict(habitat=dict(scene_path=str(model))),
                     difficulty_profiles={d: dict(humans=[], distractors=[]) for d in DIFFICULTIES},
                     overview_geometry=dict(geometry=portable + '/support.npz', geometry_sha256=sha(grid),
                                            geometry_receipt=portable + '/receipt.json',
                                            geometry_receipt_sha256=sha(receipt)))
        return scene
    return build, model, tmp_path


def test_packaged_round_copy_binds_by_bytes_and_round_path(packaged_raster):
    build, _, _ = packaged_raster
    frame = editing_frame(build())
    assert frame['status'] == 'ready', frame
    assert frame['source_geometry']['geometry_binding'] == 'packaged_round_copy_v1'
    assert frame['source_geometry']['geometry'].startswith('${ACTIVEBENCH_ROOT}/scenes/room/actors/')
    assert 'source_scene_binding' not in frame['source_geometry']


@pytest.mark.parametrize('change', ['other_scene_package', 'other_round_path', 'other_bytes'])
def test_packaged_round_copy_never_binds_another_raster(packaged_raster, change):
    build, _, _ = packaged_raster
    scene = build(**{'other_scene_package': dict(scene_dir='kitchen'),
                     'other_round_path': dict(declared_tail=Path('2026-10-28-round/geometry/kitchen')),
                     'other_bytes': dict(declared_sha='0' * 64)}[change])
    frame = editing_frame(scene)
    assert frame['status'] == 'unavailable' and 'does not bind' in frame['error']


def test_receipt_source_scene_relocates_only_through_the_simulator_roots(packaged_raster, monkeypatch):
    build, _, tmp_path = packaged_raster
    stage = tmp_path / 'gs' / 'data' / 'scene_datasets' / 'room.gs.ply'
    stage.parent.mkdir(parents=True)
    stage.write_bytes(b'stage')
    monkeypatch.setenv('HABITAT_GS_ROOT', str(tmp_path / 'gs'))
    scene = build(source_scene='/build/machine/Projects/habitat-gs/data/scene_datasets/room.gs.ply')
    scene['config']['habitat']['scene_path'] = '${HABITAT_GS_ROOT}/data/scene_datasets/room.gs.ply'
    frame = editing_frame(scene)
    assert frame['status'] == 'ready', frame
    assert frame['source_geometry']['source_scene_binding'] == 'relocated_root_v1'
    scene = build(source_scene='/build/machine/elsewhere/data/scene_datasets/room.gs.ply')
    scene['config']['habitat']['scene_path'] = '${HABITAT_GS_ROOT}/data/scene_datasets/room.gs.ply'
    frame = editing_frame(scene)
    assert frame['status'] == 'unavailable' and 'source scene differs' in frame['error']


def test_receipt_source_scene_in_root_notation_expands_like_project_paths(packaged_raster, monkeypatch):
    build, _, tmp_path = packaged_raster
    stage = tmp_path / 'gs' / 'data' / 'scene_datasets' / 'room.gs.ply'
    stage.parent.mkdir(parents=True)
    stage.write_bytes(b'stage')
    monkeypatch.setenv('HABITAT_GS_ROOT', str(tmp_path / 'gs'))
    scene = build(source_scene='${HABITAT_GS_ROOT}/data/scene_datasets/room.gs.ply')
    scene['config']['habitat']['scene_path'] = str(stage)
    frame = editing_frame(scene)
    assert frame['status'] == 'ready', frame
    assert 'source_scene_binding' not in frame['source_geometry']   # the expanded path is the scene itself
    assert frame['source_geometry']['source_scene'] == '${HABITAT_GS_ROOT}/data/scene_datasets/room.gs.ply'
    monkeypatch.setenv('HABITAT_GS_ROOT', str(tmp_path / 'other'))
    assert 'source scene differs' in editing_frame(scene)['error']
    monkeypatch.delenv(UNSET, raising=False)
    scene = build(source_scene='${%s}/data/scene_datasets/room.gs.ply' % UNSET)
    scene['config']['habitat']['scene_path'] = str(stage)
    frame = editing_frame(scene)
    assert frame['status'] == 'unavailable' and 'unresolved environment variable' in frame['error']


# ---------------------------------------------------------------- the tracked default campaign

def _installed(project):
    missing = []
    for scene in project['scenes']:
        habitat = scene['config']['habitat']
        for key in ('scene_path', 'scene_dataset_config_file'):
            value = habitat.get(key, 'default')
            if value != 'default' and not local_path(value).is_file():
                missing.append(value)
    humans = local_path('${ACTIVEBENCH_DATA}/assets/habitat_humanoids')
    if not humans.is_dir():
        missing.append(str(humans))
    return missing


@pytest.fixture(scope='module')
def campaign():
    """configs/campaign/default.yaml opened through the backend, with the four roots set."""
    if not DEFAULT.is_file():
        pytest.skip('configs/campaign/default.yaml is not in this checkout')
    with pytest.MonkeyPatch.context() as patch:
        defaults = root_defaults()
        patch.setenv('ACTIVEBENCH_ROOT', str(ROOT))  # this checkout's scenes/
        for name in ROOTS[1:]:
            patch.setenv(name, os.environ.get(name, defaults[name]))
        backend = ActiveBenchBackend()
        project = backend.load_project(DEFAULT)
        missing = _installed(project)
        if missing:
            pytest.skip('external default-campaign assets are not installed: ' + ', '.join(missing[:3]))
        diagnostics = []
        presets, _ = extend_actor_library(dict(objects=[], humans=[]),
            [local_path('${ACTIVEBENCH_DATA}/assets/habitat_humanoids')], diagnostics, include_standard_roots=False)
        yield dict(backend=backend, project=project, trusted=presets['humans'], text=DEFAULT.read_bytes())


@pytest.fixture(scope='module')
def portable_export(campaign, tmp_path_factory):
    root = tmp_path_factory.mktemp('portable') / 'export'
    return root, export_project(campaign['project'], root)


def _absolute(project):
    """The same campaign written with this machine's absolute paths (the pre-migration form)."""
    result = expand_values(copy.deepcopy(project))
    for scene in result['scenes']:
        measurement = scene['evaluation']['regional'].get('measurement')
        if measurement:  # the fingerprint covers the source's paths, as in the migration
            measurement['source_fingerprint'] = source_fingerprint(measurement['source'])
    return validate_project(result)


def test_default_campaign_is_portable_and_complete(campaign):
    project = campaign['project']
    assert [scene['id'] for scene in project['scenes']] == list(SCENES)
    assert all(scene['enabled'] for scene in project['scenes'])
    text = campaign['text'].decode()
    for name in ROOTS:
        assert local_path('${%s}' % name).as_posix() not in text
    for scene in project['scenes']:
        assert is_portable(scene['config']['habitat']['scene_path'])
        assert scene['config']['episode']['collision_config']['proxy_path'].startswith(
            '${ACTIVEBENCH_ROOT}/scenes/%s/collision/' % scene['id'])


def test_workspace_from_default_campaign_serves_assets_and_saves_exact_bytes(campaign, tmp_path):
    from campaign_editor.server import EditorWorkspace
    project, backend = campaign['project'], campaign['backend']
    catalog = dict(project=copy.deepcopy(project), scenes=project['scenes'],
                   presets=dict(objects=[], humans=copy.deepcopy(campaign['trusted'])))
    workspace = EditorWorkspace(tmp_path / 'workspace', catalog, sys.executable, backend=backend)
    try:
        saved = tmp_path / 'workspace' / 'project.yaml'
        assert saved.read_bytes() == campaign['text']  # a new workspace starts as an exact copy
        payload = workspace.load()
        assert payload['project'] == project
        for scene in payload['project']['scenes']:
            result = workspace.scene_assets(payload['project'], scene['id'])
            assert result['source']['scene_path'] == scene['config']['habitat']['scene_path']
            served = workspace.assets[result['scene_url'].rsplit('/', 1)[1]]
            assert served.is_file() and served == Path(result['source']['resolved_path'])
            assert result['editing_frame']['status'] == 'ready', result['editing_frame']
            # The paper's receipt names the raster by its authoring path (bound to the packaged copy); the receipt
            # published with cleaned metadata (scenes/cleaned_files.json) names the packaged copy itself.
            declared = json.loads(local_path(scene['overview_geometry']['geometry_receipt']).read_text())['geometry']
            expected = None if declared['path'].startswith('${ACTIVEBENCH_ROOT}/scenes/') else 'packaged_round_copy_v1'
            assert result['editing_frame']['source_geometry'].get('geometry_binding') == expected
            for difficulty in ('d1', 'd2', 'd3'):
                profile = scene['difficulty_profiles'][difficulty]
                rows = workspace.actor_instances(payload['project'], scene['id'], difficulty)['actors']
                assert len(rows) == len(profile['humans']) + len(profile['distractors'])
                assert len([r for r in rows if r['kind'] == 'human']) == len(profile['humans'])
                failed = [(r['kind'], r['index'], r.get('error') or r.get('gait_error'))
                          for r in rows if 'error' in r or 'gait_error' in r]
                assert not failed, (scene['id'], difficulty, failed[:3])
                for row in rows:
                    model = workspace.assets[row['appearance']['model_url'].rsplit('/', 1)[1]]
                    assert model.is_file()
                    if row['kind'] == 'human':
                        assert row['gait']['displacement']
        result = workspace.save(payload['project'], payload['document']['revision'])
        assert result['path'] == str(saved.resolve()) and saved.read_bytes() == campaign['text']
        workspace.save_as(payload['project'], str(tmp_path / 'copy.yaml'))
        assert (tmp_path / 'copy.yaml').read_bytes() == campaign['text']
    finally:
        workspace.executor.shutdown(wait=True, cancel_futures=True)
    assert DEFAULT.read_bytes() == campaign['text']


def test_default_campaign_compiles_against_its_packaged_proxies(campaign, tmp_path):
    project = campaign['project']
    for scene in project['scenes']:
        for difficulty in DIFFICULTIES:
            config = compile_scene(project, scene['id'], difficulty, tmp_path / scene['id'] / difficulty)
            validation = config['editor']['collision_validation']
            assert validation['requires_prepare_collision'] is False, (scene['id'], difficulty, validation)
            assert validation['reasons'] == ['start_and_actor_sweeps_not_validated']
            # The compiled episode keeps the project's portable text; the runtime expands it.
            assert config['habitat']['scene_path'] == scene['config']['habitat']['scene_path']
            assert (config['episode']['collision_config']['proxy_path']
                    == scene['config']['episode']['collision_config']['proxy_path'])


def test_default_campaign_export_records_portable_identities_of_existing_files(campaign, portable_export):
    root, result = portable_export
    identities = result['manifest']['external_asset_identities']
    assert identities and all(key.startswith('${') for key in identities)
    for key, record in identities.items():
        path = local_path(key)
        assert not record.get('missing') and path.is_file(), key
        assert path.stat().st_size == record['bytes'] and file_digest(path) == record['sha256'], key
    for scene in campaign['project']['scenes']:
        collision = scene['config']['episode']['collision_config']
        # the recorded bytes are the proxy the document names, or its version published with cleaned metadata
        assert matches(local_path(collision['proxy_path']), collision['proxy_sha256'],
                       identities[collision['proxy_path']]['sha256']) is not None
        assert scene['config']['habitat']['scene_path'] in identities
    diagnostics = result['manifest']['validation']['diagnostics']
    assert len(diagnostics) == 16 and not any(d['requires_prepare_collision'] for d in diagnostics)
    exported = load_export(root / 'campaign.yaml')
    assert exported['external_missing'] == []
    text = (root / 'provenance' / 'project.yaml').read_text()
    assert yaml.safe_load(text) == campaign['project']
    for name in ROOTS:
        assert local_path('${%s}' % name).as_posix() not in text


def test_absolute_path_project_still_names_the_same_files(campaign, portable_export, tmp_path):
    absolute = _absolute(campaign['project'])
    path = tmp_path / 'absolute.yaml'
    path.write_text(yaml.safe_dump(absolute, sort_keys=False))
    assert '${' not in path.read_text()
    imported = import_project(path)
    assert imported['writable'] and imported['project'] == absolute
    backend = campaign['backend']
    for scene in absolute['scenes']:
        portable = next(s for s in campaign['project']['scenes'] if s['id'] == scene['id'])
        result = backend.scene_assets(absolute, scene['id'])
        expected = backend.scene_assets(campaign['project'], scene['id'])
        assert result['_assets'] == expected['_assets']
        assert result['editing_frame']['status'] == 'ready'
        rows = backend.actor_instances(absolute, scene['id'], 'd3', campaign['trusted'])['actors']
        assert not [r for r in rows if 'error' in r or 'gait_error' in r]
        config = compile_scene(absolute, scene['id'], 'd3', tmp_path / scene['id'])
        assert config['editor']['collision_validation']['requires_prepare_collision'] is False
        assert config['habitat']['scene_path'] == str(local_path(portable['config']['habitat']['scene_path']))
    result = export_project(absolute, tmp_path / 'export')
    identities = result['manifest']['external_asset_identities']
    assert all(Path(key).is_absolute() for key in identities)
    resolved = {str(Path(key).resolve()): record for key, record in identities.items()}
    portable = {str(local_path(key).resolve()): record
                for key, record in portable_export[1]['manifest']['external_asset_identities'].items()}
    assert resolved == portable
    from campaign_editor.files import DocumentStore
    (tmp_path / 'workspace').mkdir()
    store = DocumentStore(tmp_path / 'workspace', backend, absolute)
    store.open(path)
    before = path.read_bytes()
    store.save(absolute)
    assert path.read_bytes() == before


def test_packaged_episode_imports_as_a_portable_draft(campaign, tmp_path):
    episode = ROOT / 'scenes' / 'apartment_1' / 'episodes' / 'apartment_1__d3__s0.yaml'
    if not episode.is_file():
        pytest.skip('packaged apartment_1 D3 episode is not in this checkout')
    raw = yaml.safe_load(episode.read_text())
    imported = import_project(episode)
    assert imported['format'] == 'episode_config' and not imported['writable']
    scene = imported['project']['scenes'][0]
    assert scene['config']['habitat']['scene_path'] == raw['habitat']['scene_path']
    assert (scene['config']['episode']['collision_config']['proxy_path']
            == raw['episode']['collision_config']['proxy_path'])
    human = scene['difficulty_profiles']['d3']['humans'][0]
    assert human['asset'] == raw['humans'][0]['asset'] and is_portable(human['trajectory']['path'])
    text = yaml.safe_dump(imported['project'], sort_keys=False)
    for name in ROOTS:
        assert local_path('${%s}' % name).as_posix() not in text
    config = compile_scene(imported['project'], scene['id'], 'd3', tmp_path / 'd3')
    assert config['editor']['collision_validation']['requires_prepare_collision'] is False
