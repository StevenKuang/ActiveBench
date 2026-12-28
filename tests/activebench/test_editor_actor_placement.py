"""CPU floor correction rejects unknowns and preserves source trajectories."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from campaign_editor.backends.activebench.actor_placement import actor_placement
from campaign_editor.backends.activebench.document import new_project
from test_editor_actor_library import metadata, write_glb
from test_editor_server import http, workspace, post


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def placement(tmp_path):
    gltf = metadata(False)
    gltf['nodes'] = [dict(mesh=0)]
    gltf['accessors'][0].update(min=[-.1, -.5, -.1], max=[.1, .5, .1])
    model = write_glb(tmp_path / 'model.glb', gltf)
    template = tmp_path / 'model.object_config.json'
    template.write_text(json.dumps(dict(render_asset=model.name, COM=[0, 0, 0])))
    actor = dict(name='keep-name', object_template=str(template), trajectory=dict(
        type='waypoint_patrol', waypoints=[[0., .1, 0.], [1., .1, 0.]],
        mode='loop', speed=.35, phase=12.3, face_motion=True))
    project = new_project([dict(habitat=dict(scene_path=str(tmp_path / 'scene.glb')),
        campaign=dict(scene='room', difficulty='d1'), start_pose=[0., 1., 0., 0., 0.],
        episode=dict(clock_mode='realtime_wall_v1', max_sim_time=300., collision='none'),
        distractors=[actor])])
    scene = project['scenes'][0]
    raster = tmp_path / 'support.npz'
    np.savez(raster, origin=np.array([-5., -5.]), cell=np.array(.25),
        support_y=np.zeros((41, 41)), floor_supported=np.ones((41, 41), bool))
    receipt = tmp_path / 'receipt.json'
    receipt.write_text(json.dumps(dict(scene_id=scene['id'], support_scope='synthetic contract fixture only',
        geometry=dict(path=str(raster), sha256=file_hash(raster)))))
    scene['overview_geometry'] = dict(geometry=str(raster), geometry_sha256=file_hash(raster),
        geometry_receipt=str(receipt), geometry_receipt_sha256=file_hash(receipt))
    return project, scene['id'], dict(object_template=str(template)), model, raster, receipt


@pytest.fixture
def project(placement):
    return placement[0]


def run(placement):
    project, scene_id, spec, *_ = placement
    return actor_placement(project, scene_id, 'd1', 'object', 0, spec)


def update_raster(placement, **changes):
    project, _, _, _, raster, receipt = placement
    with np.load(raster) as source:
        data = {k: source[k] for k in source.files}
    data.update(changes)
    np.savez(raster, **data)
    binding = project['scenes'][0]['overview_geometry']
    binding['geometry_sha256'] = file_hash(raster)
    value = json.loads(receipt.read_text())
    value['geometry']['sha256'] = file_hash(raster)
    receipt.write_text(json.dumps(value))
    binding['geometry_receipt_sha256'] = file_hash(receipt)


def test_only_proposes_minimum_nonnegative_lift_and_never_mutates_path(placement):
    before = copy.deepcopy(placement[:3])
    result = run(placement)
    assert result['lift_m'] == pytest.approx(.4)
    assert result['minimum_local_y_m'] == -.5
    assert result['trajectory_mutated'] is False
    assert placement[:3] == before
    assert result['request_binding']['actor_index'] == 0
    assert 'not exact mesh contact' in result['scope']


@pytest.mark.parametrize('root_y', [.5, 1.4, 10.])
def test_supported_tabletop_and_airborne_paths_are_never_lowered(placement, root_y):
    actor = placement[0]['scenes'][0]['difficulty_profiles']['d1']['distractors'][0]
    for p in actor['trajectory']['waypoints']:
        p[1] = root_y
    assert run(placement)['lift_m'] == 0.


def test_override_scale_replaces_template_scale_and_preserves_units_and_node_hierarchy(placement):
    template = Path(placement[2]['object_template'])
    template.write_text(json.dumps(dict(render_asset=placement[3].name, COM=[0, 0, 0],
        scale=[4., 5., 6.], units_to_meters=.5)))
    placement[2]['scale'] = 2.
    assert run(placement)['minimum_local_y_m'] == pytest.approx(-.5)
    gltf = metadata(False)
    gltf['nodes'] = [dict(children=[1], translation=[0, .2, 0]), dict(mesh=0)]
    gltf['accessors'][0].update(min=[-.1, -.5, -.1], max=[.1, .5, .1])
    write_glb(placement[3], gltf)
    assert run(placement)['minimum_local_y_m'] == pytest.approx(-.3)


def test_unknown_floor_off_center_footprint_is_rejected(placement):
    known = np.ones((41, 41), bool)
    known[20, 21] = False
    update_raster(placement, floor_supported=known)
    with pytest.raises(ValueError, match='Unknown floor'):
        run(placement)


def test_closed_segment_is_checked_not_just_waypoints(placement):
    actor = placement[0]['scenes'][0]['difficulty_profiles']['d1']['distractors'][0]
    actor['trajectory']['waypoints'] = [[0., .1, 0.], [2., .1, 0.], [2., .1, 2.]]
    known = np.ones((41, 41), bool)
    known[24, 24] = False
    update_raster(placement, floor_supported=known)
    with pytest.raises(ValueError, match='Unknown floor'):
        run(placement)


@pytest.mark.parametrize('change', ['raster', 'receipt_hash', 'scene', 'binding', 'source_scene', 'missing'])
def test_floor_sources_are_hash_bound_and_never_fall_back_to_zero_plane(placement, change):
    scene = placement[0]['scenes'][0]
    binding = scene['overview_geometry']
    if change == 'raster':
        binding['geometry_sha256'] = '0' * 64
    elif change == 'receipt_hash':
        binding['geometry_receipt_sha256'] = '0' * 64
    elif change == 'missing':
        del scene['overview_geometry']
    else:
        receipt = json.loads(placement[5].read_text())
        if change == 'scene':
            receipt['scene_id'] = 'another-room'
        elif change == 'source_scene':
            receipt['source_scene'] = '/different-scene.glb'
        else:
            receipt['geometry']['sha256'] = '0' * 64
        placement[5].write_text(json.dumps(receipt))
        binding['geometry_receipt_sha256'] = file_hash(placement[5])
    with pytest.raises(ValueError):
        run(placement)


def test_old_actor_geometry_is_valid_fallback_when_scene_has_none(placement):
    scene = placement[0]['scenes'][0]
    actor = scene['difficulty_profiles']['d1']['distractors'][0]
    actor['editor_provenance'] = dict(geometry=scene.pop('overview_geometry'))
    assert run(placement)['lift_m'] == pytest.approx(.4)


@pytest.mark.parametrize('attributes', [dict(COM=[0, .1, 0]), {}, dict(compute_COM=True),
    dict(COM=[0, 0, 0], recenter=True)])
def test_unqualified_native_origin_is_explicitly_rejected(placement, attributes):
    Path(placement[2]['object_template']).write_text(json.dumps(dict(render_asset=placement[3].name, **attributes)))
    with pytest.raises(ValueError, match='COM/recentering'):
        run(placement)


@pytest.mark.parametrize('kind', ['circle', 'random_walk'])
def test_complete_native_deterministic_paths_are_supported(placement, kind):
    actor = placement[0]['scenes'][0]['difficulty_profiles']['d1']['distractors'][0]
    actor['trajectory'] = (dict(type='circle', center=[0., .1, 0.], radius=1., angular_speed=.2, phase=2.)
        if kind == 'circle' else dict(type=kind, bounds_min=[-1., .1, -1.], bounds_max=[1., .1, 1.],
        num_waypoints=8, speed=.35, seed=83))
    assert run(placement)['lift_m'] == pytest.approx(.4)


def test_zero_speed_circle_checks_only_native_phase_resolved_root(placement):
    actor = placement[0]['scenes'][0]['difficulty_profiles']['d1']['distractors'][0]
    # A full circle would leave the raster. Its actual static root is at X=0.
    actor['trajectory'] = dict(type='circle', center=[-10., .1, 0.], radius=10., angular_speed=0., phase=0.)
    assert run(placement)['lift_m'] == pytest.approx(.4)


def test_up_front_axis_conversion_affects_true_local_vertical_bound(placement):
    template = Path(placement[2]['object_template'])
    template.write_text(json.dumps(dict(render_asset=placement[3].name, COM=[0, 0, 0],
        up=[0, 0, 1], front=[0, 1, 0])))
    assert run(placement)['minimum_local_y_m'] == pytest.approx(-.1)


@pytest.mark.parametrize('change', ['animated', 'skinned', 'morph', 'bounds_missing'])
def test_unqualified_model_geometry_is_rejected_instead_of_using_a_proxy(placement, change):
    gltf = metadata(False)
    if change == 'animated':
        gltf['animations'] = [dict(channels=[])]
    elif change == 'skinned':
        gltf['nodes'][0]['skin'] = 0
    elif change == 'morph':
        gltf['meshes'][0]['primitives'][0]['targets'] = [dict(POSITION=0)]
    else:
        del gltf['accessors'][0]['min']
    write_glb(placement[3], gltf)
    with pytest.raises(ValueError):
        run(placement)


def test_http_uses_trusted_catalog_preset_and_no_worker_or_gpu(http, workspace, project, placement, monkeypatch):
    workspace.catalog['presets'] = dict(objects=[placement[2]])
    monkeypatch.setattr(workspace, 'submit', lambda *_: pytest.fail('CPU placement must not queue a worker'))
    before = copy.deepcopy(project)
    payload = dict(project=project, scene_id=placement[1], difficulty='d1', kind='object',
        preset_index=0, actor_index=0, spec=dict(object_template='/untrusted-ignored.json'))
    status, _, raw = post(http, '/api/actor-placement', payload)
    assert status == 200, raw
    result = json.loads(raw)
    assert result['lift_m'] == pytest.approx(.4)
    assert result['request_binding']['preset_index'] == 0
    assert result['asset_source']['template'] == placement[2]['object_template']
    assert project == before and not workspace.jobs
    for bad in [True, -1, 999, '0']:
        payload['preset_index'] = bad
        assert post(http, '/api/actor-placement', payload)[0] == 400
