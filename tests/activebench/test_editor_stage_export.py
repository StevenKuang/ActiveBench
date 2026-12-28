"""Explicit metric stages freeze their original assets without copying them."""
import json
from pathlib import Path

import pytest

from activebench.configuration import file_digest
from campaign_editor.backends.activebench.campaign import load_export
from campaign_editor.backends.activebench.document import export_project, new_project


def project(scene_path):
    return new_project([dict(
        habitat=dict(scene_path=str(scene_path), width=64, height=48, hfov=90.),
        campaign=dict(scene='calibrated-room', difficulty='d0'),
        start_pose=[0., 1.3, 0., 0., 0.], seed=0,
        motion=dict(speed=.5, yaw_rate_deg=60., pitch_rate_deg=60., body_radius_m=.15),
        episode=dict(max_sim_time=2., clock_mode='realtime_wall_v1', collision='none'),
        distractors=[], humans=[]
    )])


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return path


def fixture_stage(tmp_path):
    original = tmp_path / 'original.glb'
    original.write_bytes(b'original source model; renderer not invoked')
    # This old navigation mesh must not enter a calibrated stage implicitly.
    original.with_suffix('.navmesh').write_bytes(b'old unscaled navigation mesh')
    collision = tmp_path / 'collision.ply'
    collision.write_bytes(b'collision fixture')
    navmesh = tmp_path / 'calibrated.navmesh'
    navmesh.write_bytes(b'new metric navigation mesh')
    stage = write_json(tmp_path / 'metric.stage_config.json', {
        'render_asset': 'original.glb', 'collision_asset': 'collision.ply',
        'nav_asset': 'calibrated.navmesh', 'scale': [.6277667473740235] * 3,
        'up': [0, 0, 1], 'front': [0, 1, 0]})
    return stage, original, collision, navmesh


def test_metric_stage_export_freezes_original_and_declared_collision_navigation(tmp_path):
    stage, original, collision, navmesh = fixture_stage(tmp_path)
    source_before = {p: p.read_bytes() for p in (stage, original, collision, navmesh)}
    bundle = tmp_path / 'export'
    result = export_project(project(stage), bundle)
    identities = result['manifest']['external_asset_identities']
    assert set(identities) == {str(p.resolve()) for p in source_before}
    for path in source_before:
        assert identities[str(path.resolve())] == dict(sha256=file_digest(path), bytes=path.stat().st_size)
        assert path.read_bytes() == source_before[path]
    assert str(original.with_suffix('.navmesh')) not in identities
    assert load_export(bundle / 'campaign.yaml')['external_missing'] == []
    assert not any(p.suffix in ('.glb', '.ply', '.navmesh', '.png') for p in bundle.rglob('*'))


@pytest.mark.parametrize('dependency', ['render', 'collision', 'navigation'])
def test_frozen_export_rejects_changed_file_behind_unchanged_stage_template(tmp_path, dependency):
    stage, original, collision, navmesh = fixture_stage(tmp_path)
    bundle = tmp_path / 'export'
    export_project(project(stage), bundle)
    old_stage = stage.read_bytes()
    path = dict(render=original, collision=collision, navigation=navmesh)[dependency]
    content = path.read_bytes()
    # Preserve byte length so verification must authenticate the content hash.
    path.write_bytes(bytes([content[0] ^ 1]) + content[1:])
    assert stage.read_bytes() == old_stage
    with pytest.raises(ValueError, match='external simulator asset changed'):
        load_export(bundle / 'campaign.yaml')


def test_stage_external_gltf_payloads_and_metadata_are_frozen_in_place(tmp_path):
    model = write_json(tmp_path / 'source' / 'model.gltf', {
        'asset': {'version': '2.0'}, 'buffers': [{'uri': 'mesh.bin'}],
        'images': [{'uri': 'wall%20colour.png'}]})
    buffer = model.parent / 'mesh.bin'
    texture = model.parent / 'wall colour.png'
    buffer.write_bytes(b'vertex data fixture')
    texture.write_bytes(b'texture fixture')
    nested = write_json(tmp_path / 'metadata' / 'render.stage_config.json', {
        'render_asset': '../source/model.gltf'})
    semantic = write_json(tmp_path / 'semantic.json', {'classes': []})
    stage = write_json(tmp_path / 'metric.stage_config.json', {
        'render_asset': 'metadata/render.stage_config.json',
        'semantic_descriptor_filename': 'semantic.json'})
    bundle = tmp_path / 'export'
    result = export_project(project(stage), bundle)
    assert set(result['manifest']['external_asset_identities']) == {
        str(p.resolve()) for p in (stage, nested, model, buffer, texture, semantic)}
    assert load_export(bundle / 'campaign.yaml')['external_missing'] == []
    texture.write_bytes(b'changed fixture')
    with pytest.raises(ValueError, match='external simulator asset changed'):
        load_export(bundle / 'campaign.yaml')
    assert not any(p.suffix in ('.gltf', '.bin', '.png') for p in bundle.rglob('*'))


def test_missing_declared_stage_asset_stays_in_manifest_and_validation_denominator(tmp_path):
    stage = write_json(tmp_path / 'metric.stage_config.json', {'render_asset': 'missing.glb'})
    bundle = tmp_path / 'export'
    result = export_project(project(stage), bundle)
    missing = str(tmp_path / 'missing.glb')
    assert result['manifest']['external_asset_identities'][missing] == {'missing': True}
    assert load_export(bundle / 'campaign.yaml')['external_missing'] == [missing]


def test_stage_metadata_cycles_terminate_without_scanning_unrelated_files(tmp_path):
    stage = write_json(tmp_path / 'metric.stage_config.json', {'render_asset': 'nested.json'})
    nested = write_json(tmp_path / 'nested.json', {'collision_asset': stage.name})
    unrelated = tmp_path / 'unrelated.glb'
    unrelated.write_bytes(b'not a declared dependency')
    result = export_project(project(stage), tmp_path / 'export')
    assert set(result['manifest']['external_asset_identities']) == {str(stage), str(nested)}


def test_direct_glb_export_keeps_original_asset_and_adjacent_navmesh_contract(tmp_path):
    model = tmp_path / 'original.glb'
    navmesh = model.with_suffix('.navmesh')
    model.write_bytes(b'unchanged direct-GLB fixture')
    navmesh.write_bytes(b'existing native navigation mesh')
    write_json(model.with_suffix('.stage_config.json'), {'render_asset': 'not-selected.glb'})
    bundle = tmp_path / 'export'
    result = export_project(project(model), bundle)
    assert set(result['manifest']['external_asset_identities']) == {str(model), str(navmesh)}
    assert load_export(bundle / 'campaign.yaml')['external_missing'] == []
