"""Metric wrappers bind one unchanged GLB and one actual scene-node scale."""
import hashlib
import json
import struct

import pytest

from campaign_editor.backends.activebench.calibration_assets import (
    create_calibrated_stage, inspect_calibrated_stage,
)
from campaign_editor.backends.activebench.assets import scene_assets


def glb(tmp_path):
    data = struct.pack('<9f', 0, 0, 0, 10, 0, 0, 0, 10, 0)
    metadata = dict(asset={'version': '2.0'}, scene=0,
                    scenes=[{'nodes': [0]}], nodes=[{'mesh': 0}],
                    meshes=[{'primitives': [{'attributes': {'POSITION': 0}}]}],
                    buffers=[{'byteLength': len(data)}],
                    bufferViews=[{'buffer': 0, 'byteOffset': 0, 'byteLength': len(data)}],
                    accessors=[{'bufferView': 0, 'componentType': 5126, 'count': 3,
                                'type': 'VEC3', 'min': [0, 0, 0], 'max': [10, 10, 0]}])
    text = json.dumps(metadata).encode()
    text += b' ' * (-len(text) % 4)
    binary = (struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(text) + 8 + len(data)) +
              struct.pack('<II', len(text), 0x4E4F534A) + text +
              struct.pack('<II', len(data), 0x004E4942) + data)
    path = tmp_path / 'original.glb'
    path.write_bytes(binary)
    return path, hashlib.sha256(binary).hexdigest(), binary, metadata, data


def test_wrapper_reuses_exact_original_buffer_bytes_and_node_graph(tmp_path):
    source, sha, original, metadata, data = glb(tmp_path)
    folder = tmp_path / 'calibration'
    record = create_calibrated_stage(source, folder, .5, sha)
    wrapper = json.loads((folder / 'original-metric.gltf').read_text())
    assert len(list(folder.iterdir())) == 2
    assert source.read_bytes() == original
    assert wrapper['nodes'][:-1] == metadata['nodes']
    assert wrapper['nodes'][-1] == dict(name='campaign_editor_metric_root', scale=[.5] * 3, children=[0])
    assert wrapper['scenes'][0]['nodes'] == [1]
    assert wrapper['meshes'] == metadata['meshes']
    assert wrapper['buffers'][0] == dict(uri='../original.glb', byteLength=len(original))
    view = wrapper['bufferViews'][0]
    assert original[view['byteOffset']:view['byteOffset'] + view['byteLength']] == data
    assert record['meters_per_source_unit'] == .5
    assert record['source_sha256'] == sha
    assert inspect_calibrated_stage(record['stage_path'], sha) == record
    assert create_calibrated_stage(source, folder, .5, sha) == record
    # The editor resolves the same original bytes and explicit Z-up stage.
    result = scene_assets({'scenes': [dict(id='room', config=dict(habitat=dict(
        scene_path=record['stage_path']))) ]}, 'room')
    assert result['authored_axes'] == dict(up=[0., 0., 1.], front=[0., 1., 0.])
    assert str(source) in result['_assets'].values()


@pytest.mark.parametrize('factor', [0, -1, True, float('inf'), float('nan')])
def test_invalid_metric_factor_cannot_create_files(tmp_path, factor):
    source, sha, *_ = glb(tmp_path)
    with pytest.raises(ValueError):
        create_calibrated_stage(source, tmp_path / 'calibration', factor, sha)
    assert not (tmp_path / 'calibration').exists()


def test_source_changed_conflicting_scale_and_tampered_wrapper_fail(tmp_path):
    source, sha, original, *_ = glb(tmp_path)
    folder = tmp_path / 'calibration'
    record = create_calibrated_stage(source, folder, .5, sha)
    with pytest.raises(ValueError, match='preserved'):
        create_calibrated_stage(source, folder, .6, sha)
    wrapper_path = folder / 'original-metric.gltf'
    wrapper = json.loads(wrapper_path.read_text())
    wrapper['nodes'][0]['translation'] = [1, 0, 0]
    wrapper_path.write_text(json.dumps(wrapper))
    with pytest.raises(ValueError, match='differs'):
        inspect_calibrated_stage(record['stage_path'], sha)
    # An equal-length source edit cannot masquerade as the bound original.
    source.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(ValueError, match='identity changed'):
        create_calibrated_stage(source, tmp_path / 'later', .5, sha)


def test_explicit_stage_cannot_reuse_unscaled_navigation(tmp_path):
    source, sha, *_ = glb(tmp_path)
    record = create_calibrated_stage(source, tmp_path / 'calibration', .5, sha)
    from pathlib import Path
    path = Path(record['stage_path'])
    stage = json.loads(path.read_text())
    stage['nav_asset'] = '../original.navmesh'
    path.write_text(json.dumps(stage))
    with pytest.raises(ValueError, match='no original navmesh'):
        inspect_calibrated_stage(path, sha)


def test_rebuilt_navigation_identity_is_explicit_and_repeat_creation_keeps_it(tmp_path):
    from pathlib import Path
    source, sha, *_ = glb(tmp_path)
    folder = tmp_path / 'calibration'
    record = create_calibrated_stage(source, folder, .5, sha)
    stage_path = Path(record['stage_path'])
    nav = Path(record['wrapper_path']).with_suffix('.navmesh')
    nav.write_bytes(b'fixture of separately rebuilt metric navigation')
    stage = json.loads(stage_path.read_text())
    stage['nav_asset'] = nav.name
    stage_path.write_text(json.dumps(stage))
    binding = inspect_calibrated_stage(stage_path, sha)
    assert binding['navmesh_path'] == str(nav)
    assert binding['navmesh_sha256'] == hashlib.sha256(nav.read_bytes()).hexdigest()
    assert binding['stage_sha256'] != record['stage_sha256']
    assert create_calibrated_stage(source, folder, .5, sha) == binding
    nav.write_bytes(b'another navigation revision')
    assert inspect_calibrated_stage(stage_path, sha)['navmesh_sha256'] != binding['navmesh_sha256']
