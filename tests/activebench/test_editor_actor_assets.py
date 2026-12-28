"""Native actor appearance discovery remains CPU-only and preserves asset bytes."""
import copy
import json
import os
from pathlib import Path
import struct

import numpy as np
import pytest

from campaign_editor.backends.activebench.actor_assets import actor_assets


def project(dataset='default'):
    return {'scenes': [{'id': 'room', 'config': {'habitat': {
        'scene_path': 'unused-scene.glb', 'scene_dataset_config_file': str(dataset)}}}]}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def write_glb(path, metadata=None):
    value = {'asset': {'version': '2.0'}, 'nodes': [{'scale': [.01, .01, .01]}],
             'materials': [{'pbrMetallicRoughness': {'baseColorFactor': [.8, .2, .1, 1.]}}]}
    value.update(metadata or {})
    chunk = json.dumps(value).encode()
    chunk += b' ' * (-len(chunk) % 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack('<4sIIII', b'glTF', 2, 20 + len(chunk), len(chunk), 0x4E4F534A) + chunk)
    return path


@pytest.fixture
def object_preset(tmp_path):
    model = write_glb(tmp_path / 'chair.glb')
    template = write_json(tmp_path / 'chair.object_config.json', {'render_asset': 'chair.glb'})
    spec = {'name': 'chair', 'object_template': str(template),
            'trajectory': {'type': 'waypoint_patrol', 'waypoints': [[0, 0, 0], [1, 0, 0]], 'speed': .3}}
    return spec, template, model


def test_object_preview_uses_real_material_mesh_in_object_frame(object_preset, tmp_path, monkeypatch):
    spec, template, model = object_preset
    original_spec = copy.deepcopy(spec)
    model_bytes = model.read_bytes()
    original = Path.read_bytes
    monkeypatch.setattr(Path, 'read_bytes', lambda path: (_ for _ in ()).throw(
        AssertionError('must not hash/read the whole model')) if path == model else original(path))
    before = set(tmp_path.iterdir())
    result = actor_assets(project(), 'room', 'object', spec)
    assert result['schema'] == 'campaign_editor_actor_assets_v1'
    assert result['_assets'] == {'model_url': str(model)}
    assert result['file_type'] == 'glb' and result['kind'] == 'object'
    assert result['model_basename'] == 'chair.glb'
    assert np.allclose(result['world_from_asset'], np.eye(4))
    assert result['pose'] == 'asset rest pose'
    assert result['resource_assets'] == {} and result['diagnostics'] == []
    assert result['source']['asset']['bytes'] == len(model_bytes)
    assert spec == original_spec and set(tmp_path.iterdir()) == before
    assert original(model) == model_bytes


def test_actor_scale_overrides_template_scale_preserving_internal_gltf_nodes(object_preset):
    spec, template, model = object_preset
    template.write_text(json.dumps({'render_asset': 'chair.glb', 'scale': [2, 3, 4], 'units_to_meters': .5}))
    original = model.read_bytes()
    baseline = actor_assets(project(), 'room', 'object', spec)
    assert np.allclose(baseline['world_from_asset'], np.diag([1., 1.5, 2., 1.]))
    spec['scale'] = 1.6
    overridden = actor_assets(project(), 'room', 'object', spec)
    assert np.allclose(overridden['world_from_asset'], np.diag([.8, .8, .8, 1.]))
    assert overridden['appearance_key'] != baseline['appearance_key']
    assert model.read_bytes() == original


def test_registered_handle_inherits_object_defaults_and_explicit_axes(tmp_path):
    dataset = write_json(tmp_path / 'dataset.json', {'objects': {
        'paths': {'.json': ['configs/objects']},
        'default_attributes': {'up': [0, 0, 1], 'front': [0, 1, 0], 'scale': [2, 2, 2]}}})
    model = write_glb(tmp_path / 'chair.glb')
    write_json(tmp_path / 'configs/objects/chair.object_config.json', {'render_asset': '../../chair.glb'})
    result = actor_assets(project(dataset), 'room', 'object', {'object_template': 'objects/chair'})
    assert result['_assets']['model_url'] == str(model)
    assert np.allclose(result['world_from_asset'], [[2, 0, 0, 0], [0, 0, 2, 0],
                                                   [0, -2, 0, 0], [0, 0, 0, 1]])
    assert result['authored_axes']['up'] == [0, 0, 1]
    assert result['source']['dataset']['path'] == str(dataset)


def test_ambiguous_object_handle_fails_instead_of_choosing_arbitrarily(tmp_path):
    dataset = write_json(tmp_path / 'dataset.json', {'objects': {'paths': {'.json': ['configs']}}})
    write_json(tmp_path / 'configs/a/chair.object_config.json', {'render_asset': 'a.glb'})
    write_json(tmp_path / 'configs/b/chair.object_config.json', {'render_asset': 'b.glb'})
    with pytest.raises(ValueError, match='ambiguous'):
        actor_assets(project(dataset), 'room', 'object', {'object_template': 'chair'})


@pytest.mark.parametrize('scale', [True, 0, -1, float('nan'), float('inf'), '2'])
def test_invalid_actor_scale_does_not_return_a_proxy(object_preset, scale):
    spec, _, _ = object_preset
    spec['scale'] = scale
    with pytest.raises(ValueError, match='scale'):
        actor_assets(project(), 'room', 'object', spec)


def test_cache_key_ignores_actor_name_route_and_label_but_tracks_model_stat(object_preset):
    spec, _, model = object_preset
    original = actor_assets(project(), 'room', 'object', spec)
    changed = copy.deepcopy(spec)
    changed.update(name='different-actor', label='Different card label', trajectory={'type': 'circle', 'radius': 2})
    same = actor_assets(project(), 'room', 'object', changed)
    assert same['appearance_key'] == original['appearance_key']
    assert same['label'] == 'Different card label'
    stamp = model.stat()
    os.utime(model, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1_000_000))
    assert actor_assets(project(), 'room', 'object', changed)['appearance_key'] != original['appearance_key']


def test_cache_key_tracks_template_and_external_texture_changes(object_preset, tmp_path):
    spec, template, _ = object_preset
    texture = tmp_path / 'red wall.png'
    texture.write_bytes(b'texture bytes; not decoded here')
    gltf = write_json(tmp_path / 'chair.gltf', {'asset': {'version': '2.0'},
        'buffers': [{'uri': 'mesh.bin'}], 'images': [{'uri': 'red%20wall.png'}]})
    (tmp_path / 'mesh.bin').write_bytes(b'positions')
    template.write_text(json.dumps({'render_asset': gltf.name}))
    original = actor_assets(project(), 'room', 'object', spec)
    assert original['resource_assets'] == {'mesh.bin': 'resource_0_url', 'red%20wall.png': 'resource_1_url'}
    assert original['_assets']['resource_1_url'] == str(texture)
    assert original['file_type'] == 'gltf'
    texture.write_bytes(b'new texture bytes')
    updated = actor_assets(project(), 'room', 'object', spec)
    assert updated['appearance_key'] != original['appearance_key']
    template.write_text(json.dumps({'render_asset': gltf.name, 'scale': [2, 2, 2]}))
    assert actor_assets(project(), 'room', 'object', spec)['appearance_key'] != updated['appearance_key']


@pytest.mark.parametrize('uri', ['missing.png', '/etc/passwd', 'https://example.org/skin.png'])
def test_missing_or_remote_gltf_resources_fail_explicitly(object_preset, tmp_path, uri):
    spec, template, _ = object_preset
    gltf = write_json(tmp_path / 'chair.gltf', {'images': [{'uri': uri}]})
    template.write_text(json.dumps({'render_asset': gltf.name}))
    with pytest.raises((ValueError, FileNotFoundError)):
        actor_assets(project(), 'room', 'object', spec)


def test_human_uses_real_skinned_glb_not_urdf_debug_boxes_or_motion(tmp_path, monkeypatch):
    urdf = tmp_path / 'female_0.urdf'
    urdf.write_bytes(b'URDF content is deliberately not parsed')
    motion = tmp_path / 'must-not-unpickle.pkl'
    motion.write_bytes(b'not a trusted pickle')
    model = write_glb(tmp_path / 'female_0.glb', {
        'nodes': [{'rotation': [.7071068, 0, 0, .7071068]}], 'skins': [{'joints': [0]}]})
    template = write_json(tmp_path / 'female_0.ao_config.json', {'render_asset': model.name,
        'debug_render_primitives': False})
    original = Path.read_bytes
    original_text = Path.read_text
    forbidden = (urdf, motion, model)
    monkeypatch.setattr(Path, 'read_bytes', lambda path: (_ for _ in ()).throw(AssertionError('forbidden whole read'))
                        if path in forbidden else original(path))
    monkeypatch.setattr(Path, 'read_text', lambda path, *a, **k: (_ for _ in ()).throw(AssertionError('forbidden text read'))
                        if path in forbidden else original_text(path, *a, **k))
    result = actor_assets(project(), 'room', 'human', {'asset': str(urdf), 'motion': str(motion),
        'appearance': 'female_0', 'name': 'walker', 'gait_phase': .2})
    assert result['_assets'] == {'model_url': str(model)}
    assert np.allclose(result['world_from_asset'], np.eye(4))
    assert result['label'] == 'female_0'
    assert result['source']['template']['path'] == str(template)
    assert result['source']['articulated_asset']['resolved_path'] == str(urdf)
    assert result['pose'] == 'asset rest pose'
    alternate = actor_assets(project(), 'room', 'human', {'asset': str(urdf), 'motion': 'other.pkl',
        'appearance': 'a label', 'name': 'another', 'gait_phase': .9, 'root_height': 1.1,
        'body_height': 1.9, 'trajectory': {'type': 'recorded_crowd', 'path': 'never-open.npz'}})
    assert alternate['appearance_key'] == result['appearance_key']


@pytest.mark.parametrize('missing', ['urdf', 'ao_config', 'render_asset'])
def test_missing_human_components_fail_without_substituting_collision_geometry(tmp_path, missing):
    urdf = tmp_path / 'male_0.urdf'
    if missing != 'urdf':
        urdf.write_bytes(b'not parsed')
    if missing != 'ao_config':
        write_json(tmp_path / 'male_0.ao_config.json', {'render_asset': 'male_0.glb'})
    with pytest.raises(FileNotFoundError):
        actor_assets(project(), 'room', 'human', {'asset': str(urdf)})


def test_unsupported_real_asset_format_and_missing_template_fail(object_preset, tmp_path):
    spec, template, model = object_preset
    dae = tmp_path / 'chair.dae'
    dae.write_bytes(b'unsupported original model')
    template.write_text(json.dumps({'render_asset': dae.name}))
    with pytest.raises(ValueError, match='does not support'):
        actor_assets(project(), 'room', 'object', spec)
    template.unlink()
    with pytest.raises(FileNotFoundError, match='template'):
        actor_assets(project(), 'room', 'object', spec)
    assert model.is_file()


def test_unknown_scene_and_actor_kind_are_rejected(object_preset):
    spec, _, _ = object_preset
    with pytest.raises(ValueError, match='unknown scene'):
        actor_assets(project(), 'other', 'object', spec)
    with pytest.raises(ValueError, match='kind'):
        actor_assets(project(), 'room', 'proxy', spec)
