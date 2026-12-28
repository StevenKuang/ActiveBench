"""Viewer discovery stays independent of native rendering and copies no models."""
import json
from pathlib import Path

import numpy as np
import pytest

from campaign_editor.backends.activebench.assets import scene_assets


def project(path, dataset='default'):
    return {'scenes': [{'id': 'room', 'config': {'habitat': {
        'scene_path': str(path), 'scene_dataset_config_file': str(dataset)}}}]}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def test_direct_glb_uses_habitat_stage_frame_and_stat_without_model_copy(tmp_path, monkeypatch):
    path = tmp_path / 'room.glb'
    path.write_bytes(b'fixture, not opened by a renderer')
    original = Path.read_bytes
    monkeypatch.setattr(Path, 'read_bytes', lambda p: (_ for _ in ()).throw(AssertionError('whole model read'))
                        if p == path else original(p))
    before = set(tmp_path.iterdir())
    result = scene_assets(project(path), 'room')
    assert result['_assets'] == {'scene_url': str(path)}
    assert result['scene_kind'] == 'mesh'
    assert result['file_type'] == 'glb'
    assert result['bytes'] == path.stat().st_size
    assert result['viewer_only']
    assert result['source']['mtime_ns'] == path.stat().st_mtime_ns
    assert np.allclose(result['world_from_asset'], [[1, 0, 0, 0], [0, 0, 1, 0],
                                                     [0, -1, 0, 0], [0, 0, 0, 1]])
    assert np.allclose(result['transform']['quaternion_xyzw'], [-2**-.5, 0, 0, 2**-.5])
    assert set(tmp_path.iterdir()) == before


@pytest.mark.parametrize('filename,header,kind', [
    ('room.gs.ply', b'not read for declared GS', 'gaussian'),
    ('room.3dgs.ply', b'not read for declared GS', 'gaussian'),
    ('room.ply', b'ply\nproperty float f_dc_0\nproperty float opacity\nproperty float scale_0\nend_header\n', 'gaussian'),
    ('mesh.ply', b'ply\nelement vertex 3\nproperty float x\nend_header\n', 'mesh'),
])
def test_ply_explicit_format_and_identity_frame(tmp_path, filename, header, kind):
    path = tmp_path / filename
    path.write_bytes(header)
    result = scene_assets(project(path), 'room')
    assert result['scene_kind'] == kind
    assert result['file_type'] == 'ply'
    assert np.allclose(result['world_from_asset'], np.eye(4))


def test_dataset_explicit_axes_override_default_and_relative_file_resolves(tmp_path):
    path = tmp_path / 'stages' / 'room.glb'
    path.parent.mkdir()
    path.write_bytes(b'glb fixture')
    config = write_json(tmp_path / 'dataset.json', {'stages': {'default_attributes': {
        'up': [0, 1, 0], 'front': [0, 0, -1], 'scale': [2, 2, 2]}}})
    result = scene_assets(project('stages/room.glb', config), 'room')
    assert result['source']['resolved_path'] == str(path)
    assert np.allclose(result['world_from_asset'], np.diag([2, 2, 2, 1]))
    assert len(result['source']['dataset_config_sha256']) == 64


@pytest.mark.parametrize('attributes', [
    {'scale': [-1, 1, 1]}, {'scale': [0, 1, 1]}, {'units_to_meters': 0},
    {'up': [0, 1, 0], 'front': [0, 1, 0]}, {'origin': [1, 0, 0]},
])
def test_unsupported_asset_transforms_fail_instead_of_rendering_wrong_world_axes(tmp_path, attributes):
    path = tmp_path / 'room.glb'
    path.write_bytes(b'mesh fixture')
    config = write_json(tmp_path / 'dataset.json', {'stages': {'default_attributes': attributes}})
    with pytest.raises(ValueError):
        scene_assets(project(path, config), 'room')


@pytest.fixture
def dataset(tmp_path):
    config = write_json(tmp_path / 'dataset.json', {
        'stages': {'paths': {'.json': ['configs/stages']}},
        'objects': {'paths': {'.json': ['configs/objects']}},
        'scene_instances': {'paths': {'.json': ['configs/scenes']}}})
    mesh = tmp_path / 'mesh.glb'
    mesh.write_bytes(b'mesh fixture')
    stage = write_json(tmp_path / 'configs/stages/base.stage_config.json', {
        'render_asset': '../../mesh.glb', 'up': [0, 1, 0], 'front': [0, 0, -1]})
    write_json(tmp_path / 'configs/objects/chair.object_config.json', {
        'render_asset': '../../mesh.glb', 'scale': [2, 1, 1]})
    instance = write_json(tmp_path / 'configs/scenes/apt_0.scene_instance.json', {
        'stage_instance': {'template_name': 'stages/base'},
        'object_instances': [{'template_name': 'objects/chair', 'translation': [1, 2, 3],
                              'rotation': [2**-.5, 0, 2**-.5, 0], 'uniform_scale': .5}]})
    return config, mesh, stage, instance


def test_dataset_handle_resolves_stage_and_rigid_assembly_without_simulator(dataset):
    config, mesh, _, instance = dataset
    result = scene_assets(project('apt_0', config), 'room')
    assert result['_assets'] == {'scene_url': str(mesh), 'instance_0_url': str(mesh)}
    assert result['assembly_complete']
    assert result['source']['scene_instance_path'] == str(instance)
    assert np.allclose(result['world_from_asset'], np.eye(4))
    assert len(result['instances']) == 1
    obj = result['instances'][0]
    assert obj['asset_key'] == 'instance_0_url'
    assert np.allclose(obj['transform']['position'], [1, 2, 3])
    assert np.allclose(obj['transform']['scale'], [1, .5, .5])
    assert np.allclose(obj['transform']['quaternion_xyzw'], [0, 2**-.5, 0, 2**-.5])
    assert np.allclose(np.asarray(obj['world_from_asset'])[:3, 0], [0, 0, -1])


def test_stage_template_handle_and_file_supported(dataset):
    config, mesh, stage, _ = dataset
    for handle in ('stages/base', str(stage)):
        result = scene_assets(project(handle, config), 'room')
        assert result['_assets']['scene_url'] == str(mesh)
        assert np.allclose(result['world_from_asset'], np.eye(4))


def test_unsupported_assembly_placement_is_reported_not_guessed(dataset):
    config, _, _, instance = dataset
    payload = json.loads(instance.read_text())
    payload['object_instances'][0]['translation_origin'] = 'COM'
    payload['articulated_object_instances'] = [{'template_name': 'door'}]
    instance.write_text(json.dumps(payload))
    result = scene_assets(project('apt_0', config), 'room')
    assert not result['assembly_complete']
    assert result['instances'] == []
    assert any('COM-origin' in d for d in result['diagnostics'])
    assert any('articulated' in d for d in result['diagnostics'])


def test_external_gltf_resources_referenced_in_place(tmp_path):
    mesh = write_json(tmp_path / 'scene.gltf', {'asset': {'version': '2.0'},
        'buffers': [{'uri': 'mesh.bin'}], 'images': [{'uri': 'textures/red%20wall.png'},
                                                   {'uri': 'data:image/png;base64,eA=='}]})
    (tmp_path / 'mesh.bin').write_bytes(b'buffer')
    (tmp_path / 'textures').mkdir()
    (tmp_path / 'textures/red wall.png').write_bytes(b'image')
    result = scene_assets(project(mesh), 'room')
    assert result['file_type'] == 'gltf'
    assert result['resource_assets'] == {'mesh.bin': 'resource_0_url',
                                        'textures/red%20wall.png': 'resource_1_url'}
    assert result['_assets']['resource_1_url'] == str(tmp_path / 'textures/red wall.png')


@pytest.mark.parametrize('uri', ['https://example.org/texture.png', '/etc/passwd', 'missing.bin'])
def test_gltf_missing_or_remote_resources_fail_explicitly(tmp_path, uri):
    mesh = write_json(tmp_path / 'scene.gltf', {'buffers': [{'uri': uri}]})
    with pytest.raises((ValueError, FileNotFoundError)):
        scene_assets(project(mesh), 'room')


def test_missing_model_and_unknown_scene_fail_without_output(tmp_path):
    with pytest.raises(FileNotFoundError, match='does not exist'):
        scene_assets(project(tmp_path / 'missing.glb'), 'room')
    with pytest.raises(ValueError, match='unknown scene'):
        scene_assets(project(tmp_path / 'missing.glb'), 'other')
    assert list(tmp_path.iterdir()) == []


def test_ambiguous_dataset_handle_never_selects_an_arbitrary_scene(dataset):
    config, _, _, instance = dataset
    duplicate = instance.parent / 'nested' / instance.name
    write_json(duplicate, json.loads(instance.read_text()))
    with pytest.raises(ValueError, match='ambiguous'):
        scene_assets(project('apt_0', config), 'room')
