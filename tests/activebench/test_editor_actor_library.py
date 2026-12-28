"""Portable local inventory contracts; fixture receipts are not native qualification."""
import copy
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import pytest
import yaml

from campaign_editor.backends.activebench.actor_library import (
    HUMAN_REVISION, HUMAN_SOURCE, _roots, extend_actor_library, object_origin_diameter,
    read_gltf_metadata)
from campaign_editor.backends.activebench.catalog import build_catalog


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    monkeypatch.delenv('ACTIVEBENCH_HUMAN_ASSETS', raising=False)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def metadata(textured=True):
    result = dict(asset={'version': '2.0'}, scene=0, scenes=[{'nodes': [0]}],
        nodes=[{'mesh': 0, 'scale': [.01, .01, .01]}],
        meshes=[{'primitives': [{'attributes': {'POSITION': 0}, 'material': 0}]}],
        accessors=[{'type': 'VEC3', 'count': 2, 'min': [-100., -50., -25.], 'max': [100., 50., 25.]}],
        materials=[{'pbrMetallicRoughness': {'baseColorFactor': [.8, .8, .8, 1.]}}])
    if textured:
        result['materials'][0]['pbrMetallicRoughness']['baseColorTexture'] = {'index': 0}
        result['textures'] = [{'source': 0}]
        result['images'] = [{'bufferView': 0, 'mimeType': 'image/png'}]
    return result


def write_glb(path, value):
    chunk = json.dumps(value).encode()
    chunk += b' ' * (-len(chunk) % 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack('<4sIIII', b'glTF', 2, 20 + len(chunk), len(chunk), 0x4E4F534A) + chunk)
    return path


@pytest.fixture
def object_dataset(tmp_path):
    root = tmp_path / 'sim/data/replica_cad'
    model = write_glb(root / 'objects/frl_apartment_chair_01.glb', metadata())
    collision = root / 'objects/chair-collision.glb'
    collision.write_bytes(b'collision binding; native loading is outside this test')
    template = write_json(root / 'configs/objects/frl_apartment_chair_01.object_config.json',
        dict(render_asset='../../objects/' + model.name, collision_asset='../../objects/' + collision.name))
    write_json(root / 'replicaCAD.scene_dataset_config.json', {'objects': {}})
    return root, template, model


def inventory(presets=None, roots=()):
    diagnostics = []
    raw, grouped = extend_actor_library(presets or dict(objects=[], humans=[]), roots,
        diagnostics, include_standard_roots=False)
    return raw, grouped, diagnostics


def test_discovery_groups_repeated_appearance_and_retains_every_original_native_spec(object_dataset):
    root, template, _ = object_dataset
    original = dict(name='original', object_template=str(template), scale=1.,
        object_diag_m=1., trajectory={'type': 'circle', 'radius': 2})
    alias = dict(copy.deepcopy(original), name='different name', trajectory={'type': 'random_walk', 'seed': 9})
    larger = dict(copy.deepcopy(original), name='larger', scale=2.)
    supplied = dict(objects=[original, alias, larger], humans=[])
    frozen = copy.deepcopy(supplied)
    raw, groups, diagnostics = inventory(supplied, [root])
    assert diagnostics == [] and supplied == frozen
    assert raw['objects'][:3] == frozen['objects']
    assert len(raw['objects']) == 4 and len(groups['objects']) == 1
    group = groups['objects'][0]
    assert group['representative_index'] == 0 and group['preset_indices'] == [0, 1, 2, 3]
    assert len(group['variants']) == 3
    assert group['variants'][0]['preset_indices'] == group['variants'][0]['aliases'] == [0, 1]
    assert group['variants'][1]['preset_index'] == 2
    assert group['source']['name'] == 'ReplicaCAD'
    assert group['model_basename'] == 'frl_apartment_chair_01.glb'
    assert group['material']['textured'] is True
    assert raw['objects'][3]['object_diag_m'] > 2.2


def test_scale_is_variant_but_material_binding_is_a_distinct_group(object_dataset):
    _, template, _ = object_dataset
    alternative = write_json(template.with_name('same-mesh.object_config.json'),
        dict(render_asset='../../objects/frl_apartment_chair_01.glb', force_flat_shading=True))
    raw, groups, _ = inventory(dict(objects=[{'name': 'a', 'object_template': str(template), 'scale': 1.},
        {'name': 'b', 'object_template': str(template), 'scale': 3.},
        {'name': 'c', 'object_template': str(alternative)}], humans=[]))
    assert len(groups['objects']) == 2
    assert groups['objects'][0]['preset_indices'][:2] == [0, 1]
    assert groups['objects'][1]['preset_indices'][0] == 2
    assert raw['objects'][0]['scale'] == 1. and raw['objects'][1]['scale'] == 3.


def test_mixed_working_and_unresolved_original_presets_remain_selectable(object_dataset):
    _, template, _ = object_dataset
    originals = dict(objects=[dict(name='available', object_template=str(template)),
        dict(name='historical handle', object_template='not-currently-registered'),
        dict(name='other route', object_template='not-currently-registered', trajectory={'type': 'circle'})], humans=[])
    raw, library, diagnostics = inventory(originals)
    assert raw['objects'][:3] == originals['objects']
    unresolved = next(group for group in library['objects'] if group['material']['textured'] is None)
    assert unresolved['material']['label'] == 'Material not indexed'
    assert unresolved['preset_indices'] == [1, 2]
    assert unresolved['variants'][0]['preset_indices'] == [1, 2]
    assert unresolved['diagnostics'] and diagnostics


def test_origin_bound_keeps_hierarchy_column_major_matrix_and_template_frame(tmp_path):
    gltf = metadata()
    gltf['scenes'][0]['nodes'] = [0, 2]
    gltf['nodes'] = [{'translation': [5, 0, 0], 'children': [1]}, {'mesh': 0, 'scale': [2, 1, 1]},
        {'mesh': 1, 'matrix': [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -3, 4, 0, 1]}]
    gltf['accessors'] = [{'type': 'VEC3', 'count': 2, 'min': [-1, -1, -1], 'max': [1, 1, 1]},
                         {'type': 'VEC3', 'count': 2, 'min': [-.5, -.5, -.5], 'max': [.5, .5, .5]}]
    gltf['meshes'].append({'primitives': [{'attributes': {'POSITION': 1}}]})
    model = write_glb(tmp_path / 'offset.glb', gltf)
    original = model.read_bytes()
    diameter = object_origin_diameter(model, dict(up=[0, 0, 1], front=[0, 1, 0],
        scale=[2, 3, 4], units_to_meters=.5))
    # Merged transformed AABB has origin extents [7, 2, 6.75]. A centered
    # diagonal or dropped parent transform would underestimate this envelope.
    expected = 2 * np.linalg.norm([7, 2, 6.75])
    assert expected <= diameter <= expected * 1.000001
    assert model.read_bytes() == original


def test_bounds_respect_active_scene_and_quaternion_rotation(tmp_path):
    gltf = metadata()
    gltf.update(scene=1, scenes=[{'nodes': [0]}, {'nodes': [1]}],
        nodes=[{'mesh': 0, 'translation': [100, 0, 0]},
               {'mesh': 0, 'rotation': [0, 0, 2**-.5, 2**-.5]}])
    gltf['accessors'][0].update(min=[0, 0, 0], max=[2, 1, 0])
    model = write_glb(tmp_path / 'active.glb', gltf)
    expected = 2 * np.sqrt(5)
    assert object_origin_diameter(model, {}) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize('mutation,match', [
    (lambda d: d['accessors'][0].pop('max'), 'bounds'),
    (lambda d: d['accessors'][0].update(count=0), 'bounds'),
    (lambda d: d['nodes'][0].update(children=[0]), 'cyclic'),
    (lambda d: d['nodes'][0].update(skin=0), 'unskinned'),
    (lambda d: d['meshes'][0]['primitives'][0].update(targets=[{'POSITION': 0}]), 'morph'),
    (lambda d: d.update(animations=[{}]), 'Animated'),
    (lambda d: d.update(scenes=[]), 'hierarchy'),
])
def test_unsupported_bounds_skip_only_new_discoveries_preserving_old_presets(object_dataset, mutation, match):
    root, template, model = object_dataset
    gltf = metadata()
    mutation(gltf)
    write_glb(model, gltf)
    original = dict(name='retained historical actor', object_template=str(template), object_diag_m=5.)
    raw, _, diagnostics = inventory(dict(objects=[original], humans=[]), [root])
    assert raw['objects'] == [original]
    assert any(match in item['error'] for item in diagnostics)


def test_missing_collision_and_external_texture_are_not_admitted_as_new_presets(object_dataset):
    root, template, model = object_dataset
    attrs = json.loads(template.read_text())
    (template.parent / attrs['collision_asset']).unlink()
    raw, _, diagnostics = inventory(roots=[root])
    assert raw['objects'] == [] and any('collision' in item['error'] for item in diagnostics)
    attrs.pop('collision_asset')
    gltf = write_json(model.with_suffix('.gltf'), metadata())
    value = json.loads(gltf.read_text())
    value['images'] = [{'uri': 'missing.png'}]
    gltf.write_text(json.dumps(value))
    attrs['render_asset'] = '../../objects/' + gltf.name
    template.write_text(json.dumps(attrs))
    raw, _, diagnostics = inventory(roots=[root])
    assert raw['objects'] == [] and any('missing' in item['error'].lower() for item in diagnostics)


def test_parent_sim_root_and_original_preset_paths_find_installed_objects(object_dataset):
    root, template, _ = object_dataset
    raw, _, diagnostics = inventory(roots=[root.parents[1]])
    assert len(raw['objects']) == 1 and diagnostics == []
    raw, _, diagnostics = inventory(dict(objects=[{'name': 'old', 'object_template': str(template)}], humans=[]))
    assert len(raw['objects']) == 2 and diagnostics == []


def test_no_base_color_texture_is_truthful_material_information(object_dataset):
    root, _, model = object_dataset
    write_glb(model, metadata(textured=False))
    _, groups, _ = inventory(roots=[root])
    assert groups['objects'][0]['material'] == dict(textured=False,
        label='Solid material (no base-color texture)')


@pytest.fixture
def human_root(tmp_path):
    root = tmp_path / 'assets/habitat_humanoids'
    folder = root / 'female_1'
    folder.mkdir(parents=True)
    urdf = folder / 'female_1.urdf'
    urdf.write_bytes(b'synthetic armature; never loaded natively')
    config = write_json(folder / 'female_1.ao_config.json', {'render_asset': 'female_1.glb'})
    model = write_glb(folder / 'female_1.glb', metadata())
    motion = folder / 'female_1_motion_data_smplx.pkl'
    motion.write_bytes(b'not a pickle; library must never deserialize motion')
    hashes = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (urdf, config, model, motion)}
    write_json(root / 'source.json', dict(source=HUMAN_SOURCE, revision=HUMAN_REVISION,
        files={str(Path(path).relative_to(root)): sha for path, sha in hashes.items()}))
    write_json(root / 'editor_envelopes.json', dict(schema='campaign_editor_human_envelopes_v1',
        source_revision=HUMAN_REVISION, entries={'female_1': dict(body_radius=.58,
            body_height=1.84, root_height=.91, asset_hashes=hashes,
            scope='Synthetic receipt fixture; no scientific native claim')}))
    return root


def test_humans_require_complete_trusted_assets_and_hash_bound_envelope(human_root, monkeypatch):
    import pickle
    monkeypatch.setattr(pickle, 'load', lambda *a, **k: pytest.fail('library must never deserialize motion'))
    raw, grouped, diagnostics = inventory(roots=[human_root])
    assert diagnostics == [] and len(raw['humans']) == len(grouped['humans']) == 1
    human = raw['humans'][0]
    assert (human['body_radius'], human['body_height'], human['root_height']) == (.58, 1.84, .91)
    assert human['appearance'] == 'female_1' and human['trajectory']['type'] == 'waypoint_patrol'
    assert grouped['humans'][0]['source']['name'] == 'Habitat Humanoids'
    assert grouped['humans'][0]['material']['textured'] is True


@pytest.mark.parametrize('failure', ['missing_envelope', 'wrong_envelope_hash', 'wrong_source_revision',
                                    'changed_motion', 'invalid_dimensions', 'missing_native_entry'])
def test_unqualified_humans_are_skipped_with_diagnostics_but_originals_remain(human_root, failure):
    envelope_path = human_root / 'editor_envelopes.json'
    envelope = json.loads(envelope_path.read_text())
    if failure == 'missing_envelope':
        envelope_path.unlink()
    elif failure == 'wrong_source_revision':
        source = json.loads((human_root / 'source.json').read_text())
        source['revision'] = 'untrusted'
        (human_root / 'source.json').write_text(json.dumps(source))
    elif failure == 'changed_motion':
        (human_root / 'female_1/female_1_motion_data_smplx.pkl').write_bytes(b'changed')
    else:
        entry = envelope['entries']['female_1']
        if failure == 'wrong_envelope_hash':
            entry['asset_hashes'][str(human_root / 'female_1/female_1.glb')] = '0' * 64
        elif failure == 'invalid_dimensions':
            entry['body_radius'] = -1
        else:
            envelope['entries'] = {}
        envelope_path.write_text(json.dumps(envelope))
    original = dict(name='legacy', asset=str(human_root / 'female_1/female_1.urdf'),
        motion=str(human_root / 'female_1/female_1_motion_data_smplx.pkl'), body_radius=.3)
    raw, _, diagnostics = inventory(dict(objects=[], humans=[original]), [human_root])
    assert raw['humans'] == [original] and diagnostics


def test_explicit_human_environment_root_is_supported_without_unrelated_discovery(human_root, monkeypatch):
    empty, _, _ = inventory()
    assert empty == dict(objects=[], humans=[])
    monkeypatch.setenv('ACTIVEBENCH_HUMAN_ASSETS', str(human_root))
    raw, _, diagnostics = inventory()
    assert len(raw['humans']) == 1 and diagnostics == []


def test_standard_data_root_uses_current_home_and_explicit_roots_can_isolate_it(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, 'home', lambda: tmp_path / 'community-user')
    raw = dict(objects=[], humans=[])
    expected = Path('/media/community-user/Data/activebench/assets/habitat_humanoids')
    assert expected in _roots([], raw, include_standard_roots=True)
    assert expected not in _roots([], raw, include_standard_roots=False)


@pytest.mark.parametrize('field,value', [('source', None), ('source', 17), ('files', None), ('files', [])])
def test_damaged_human_source_metadata_reports_diagnostic_and_keeps_working_objects(human_root, object_dataset, field, value):
    manifest_path = human_root / 'source.json'
    manifest = json.loads(manifest_path.read_text())
    manifest[field] = value
    manifest_path.write_text(json.dumps(manifest))
    root, _, _ = object_dataset
    raw, library, diagnostics = inventory(roots=[human_root, root])
    assert len(raw['objects']) == len(library['objects']) == 1
    assert raw['humans'] == [] and diagnostics
    assert any('pinned official revision' in item['error'] for item in diagnostics)


def test_bounded_glb_metadata_rejects_oversized_or_malformed_headers(tmp_path):
    path = tmp_path / 'bad.glb'
    path.write_bytes(struct.pack('<4sIIII', b'glTF', 2, 20, 32 * 1024 * 1024, 0x4E4F534A))
    with pytest.raises(ValueError, match='bounded'):
        read_gltf_metadata(path)
    path.write_bytes(b'not a glb')
    with pytest.raises(ValueError, match='incomplete'):
        read_gltf_metadata(path)


def test_catalog_adds_library_without_injecting_discovered_actors_into_scene_document(object_dataset, tmp_path):
    root, _, _ = object_dataset
    config = dict(habitat=dict(scene_path=str(tmp_path / 'room.glb')),
                  campaign=dict(scene='room', difficulty='d0'), humans=[], distractors=[])
    folder = tmp_path / 'configs'
    folder.mkdir()
    (folder / 'scene.yaml').write_text(yaml.safe_dump(config))
    catalog = build_catalog(configs_dir=folder, dataset_roots=[root])
    assert len(catalog['presets']['objects']) == len(catalog['actor_library']['objects']) == 1
    for profile in catalog['project']['scenes'][0]['difficulty_profiles'].values():
        assert profile == dict(humans=[], distractors=[])
    assert catalog['project']['scenes'][0]['config'] == config
