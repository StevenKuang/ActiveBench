"""World framing reads bound floor evidence without touching source models."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import struct
import zipfile

import numpy as np
import pytest

from campaign_editor.backends.activebench.assets import scene_assets
from campaign_editor.backends.activebench.cutaway_framing import editing_frame


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def bound_scene(tmp_path):
    model = tmp_path / 'room.gs.ply'
    model.write_bytes(b'Original model stays unopened and unmodified')
    grid, receipt = tmp_path / 'support.npz', tmp_path / 'receipt.json'
    nav = np.zeros((4, 5), dtype=bool)
    nav[1, 1] = nav[1, 2] = nav[2, 3] = True
    known = np.zeros_like(nav)
    known[1, 1] = known[1, 2] = known[0, 0] = True
    heights = np.full(nav.shape, np.nan)
    heights[1, 1], heights[1, 2], heights[0, 0], heights[2, 3] = 1., 1.4, -999., 100.
    arrays = dict(origin=np.array([-2., 3.]), cell=.5, nav=nav,
                  support_y=heights, floor_supported=known)
    scene = dict(id='room', config=dict(habitat=dict(scene_path=str(model))),
                 difficulty_profiles={d: dict(humans=[], distractors=[]) for d in ('d0', 'd1', 'd2', 'd3')})
    proof = dict(scene_id='room', source_scene=str(model))

    def write():
        np.savez_compressed(grid, **arrays)
        proof['geometry'] = dict(path=str(grid), sha256=sha(grid))
        receipt.write_text(json.dumps(proof))
        scene['overview_geometry'] = dict(geometry=str(grid), geometry_sha256=sha(grid),
            geometry_receipt=str(receipt), geometry_receipt_sha256=sha(receipt))
    write()
    return scene, arrays, proof, write


def test_world_floor_bounds_and_padding_are_bound_and_no_source_data_is_read(bound_scene, monkeypatch):
    scene, _, _, _ = bound_scene
    original_scene = copy.deepcopy(scene)
    model = Path(scene['config']['habitat']['scene_path'])
    before_files = {p.name: p.read_bytes() for p in model.parent.iterdir()}
    original = Path.open
    monkeypatch.setattr(Path, 'open', lambda path, *args, **kwargs: (_ for _ in ()).throw(
        AssertionError('source model must not be read for framing')) if path == model else original(path, *args, **kwargs))
    result = scene_assets(dict(scenes=[scene]), 'room')
    frame = result['editing_frame']
    assert frame['status'] == 'ready'
    assert frame['floor_y'] == pytest.approx(1.2)
    assert np.allclose(frame['nav_bounds_xz'], [[-1.75, 3.25], [-.75, 4.75]])
    assert np.allclose(frame['bounds_xz'], [[-2.35, 2.65], [-.15, 5.35]])
    assert frame['padding_m'] == .6
    assert frame['nav_cells'] == 3 and frame['measured_floor_cells'] == 2
    assert frame['source_geometry']['source_scene'] == str(model)
    assert frame['source_geometry']['geometry_sha256'] == scene['overview_geometry']['geometry_sha256']
    assert result['_assets'] == {'scene_url': str(model)}
    assert scene == original_scene
    monkeypatch.undo()
    assert {p.name: p.read_bytes() for p in model.parent.iterdir()} == before_files


def test_absent_proof_is_explicit_and_original_scene_still_loads(bound_scene):
    scene, _, _, _ = bound_scene
    scene.pop('overview_geometry')
    result = scene_assets(dict(scenes=[scene]), 'room')
    assert result['scene_kind'] == 'gaussian'
    assert result['editing_frame']['status'] == 'unavailable'
    assert 'floor_y' not in result['editing_frame'] and 'bounds_xz' not in result['editing_frame']
    assert result['diagnostics'] == []


@pytest.mark.parametrize('kind', ['grid', 'receipt'])
def test_hash_mismatch_only_disables_editing_frame(bound_scene, kind):
    scene, _, _, _ = bound_scene
    key = 'geometry' if kind == 'grid' else 'geometry_receipt'
    path = Path(scene['overview_geometry'][key])
    path.write_bytes(path.read_bytes() + b' ')
    result = scene_assets(dict(scenes=[scene]), 'room')
    assert result['editing_frame']['status'] == 'unavailable'
    assert 'hash mismatch' in result['editing_frame']['error']
    assert result['source']['resolved_path'] == scene['config']['habitat']['scene_path']


@pytest.mark.parametrize('change,message', [
    ({'scene_id': 'other'}, 'different scene'),
    ({'source_scene': '/other/scene.gs.ply'}, 'source scene differs'),
    ({'source_scene': ''}, 'identify its source scene'),
    ({'geometry': {}}, 'bind the selected support raster'),
])
def test_receipt_must_bind_current_scene_and_selected_raster(bound_scene, change, message):
    scene, _, proof, _ = bound_scene
    proof.update(change)
    receipt = Path(scene['overview_geometry']['geometry_receipt'])
    receipt.write_text(json.dumps(proof))
    scene['overview_geometry']['geometry_receipt_sha256'] = sha(receipt)
    frame = editing_frame(scene)
    assert frame['status'] == 'unavailable' and message in frame['error']


def test_wrong_geometry_receipt_reference_is_not_used(bound_scene):
    scene, _, proof, _ = bound_scene
    proof['geometry']['path'] = '/other/support.npz'
    receipt = Path(scene['overview_geometry']['geometry_receipt'])
    receipt.write_text(json.dumps(proof))
    scene['overview_geometry']['geometry_receipt_sha256'] = sha(receipt)
    assert 'does not bind' in editing_frame(scene)['error']


@pytest.mark.parametrize('case', ['missing_nav', 'empty_nav', 'nav_shape', 'nav_nan', 'nav_fraction',
                                  'no_supported', 'no_finite', 'bad_origin', 'bad_cell'])
def test_invalid_or_unknown_floor_never_becomes_guessed_framing(bound_scene, case):
    scene, arrays, _, write = bound_scene
    if case == 'missing_nav': arrays.pop('nav')
    elif case == 'empty_nav': arrays['nav'][:] = False
    elif case == 'nav_shape': arrays['nav'] = np.ones((2, 3), bool)
    elif case in ('nav_nan', 'nav_fraction'):
        arrays['nav'] = arrays['nav'].astype(float)
        arrays['nav'][0, 0] = np.nan if case == 'nav_nan' else .5
    elif case == 'no_supported': arrays['floor_supported'][:] = False
    elif case == 'no_finite': arrays['support_y'][:] = np.nan
    elif case == 'bad_origin': arrays['origin'][0] = np.inf
    elif case == 'bad_cell': arrays['cell'] = -1
    write()
    frame = editing_frame(scene)
    assert frame['status'] == 'unavailable'
    assert 'floor_y' not in frame and 'bounds_xz' not in frame


def test_unique_actor_binding_can_supply_frame_but_ambiguous_bindings_need_selection(bound_scene):
    scene, _, _, _ = bound_scene
    binding = scene.pop('overview_geometry')
    actor = dict(name='same', editor_provenance=dict(geometry=binding))
    scene['difficulty_profiles']['d1']['humans'] = [actor]
    scene['difficulty_profiles']['d2']['humans'] = [copy.deepcopy(actor)]
    assert editing_frame(scene)['source_geometry']['selection'] == 'unique_actor_geometry'
    scene['difficulty_profiles']['d2']['humans'][0]['editor_provenance']['geometry']['geometry_sha256'] = 'f' * 64
    frame = editing_frame(scene)
    assert frame['status'] == 'unavailable' and 'references differ' in frame['error']
    scene['overview_geometry'] = binding
    assert editing_frame(scene)['status'] == 'ready'


def test_corrupt_or_missing_evidence_does_not_block_original_model(bound_scene):
    scene, _, _, _ = bound_scene
    Path(scene['overview_geometry']['geometry']).unlink()
    result = scene_assets(dict(scenes=[scene]), 'room')
    assert result['editing_frame']['status'] == 'unavailable'
    assert result['bytes'] > 0 and result['_assets']['scene_url']


@pytest.mark.parametrize('compressed', [False, True])
def test_corrupt_internal_npz_crc_remains_a_framing_failure(bound_scene, compressed):
    scene, arrays, proof, _ = bound_scene
    grid = Path(scene['overview_geometry']['geometry'])
    receipt = Path(scene['overview_geometry']['geometry_receipt'])
    (np.savez_compressed if compressed else np.savez)(grid, **arrays)
    with zipfile.ZipFile(grid) as archive:
        entry = archive.getinfo('origin.npy')
    raw = bytearray(grid.read_bytes())
    name_size, extra_size = struct.unpack_from('<HH', raw, entry.header_offset + 26)
    offset = entry.header_offset + 30 + name_size + extra_size
    raw[offset + (entry.compress_size // 2 if compressed else entry.file_size - 1)] ^= 1
    grid.write_bytes(raw)
    proof['geometry']['sha256'] = scene['overview_geometry']['geometry_sha256'] = sha(grid)
    receipt.write_text(json.dumps(proof))
    scene['overview_geometry']['geometry_receipt_sha256'] = sha(receipt)
    result = scene_assets(dict(scenes=[scene]), 'room')
    assert result['editing_frame']['status'] == 'unavailable'
    assert result['editing_frame']['error']
    if not compressed:
        assert 'CRC' in result['editing_frame']['error']
    assert result['_assets']['scene_url'] == scene['config']['habitat']['scene_path']
