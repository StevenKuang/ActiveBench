"""Uniform model scale preserves native/replay gait and metre-based envelopes.

CPU interface checks use a native allocation stub; real asset/native skin
qualification remains a separate gate, not a claim made by these fixtures.
"""
import base64
from dataclasses import replace
import json
from pathlib import Path
import pickle
import shutil
import subprocess

import numpy as np
import pytest

from activebench.humans import AnimatedHuman, HumanSpec
from activebench.web_humans import export_human_tracks
from campaign_editor.backends.activebench.actor_assets import actor_assets
from campaign_editor.backends.activebench.document import compile_scene, new_project
from test_human_grounding import native_stub, asset_fixture, _receipt, _spec
from test_grounded_human_views import scene, replay_assets, hashes, replay, receipt
from test_editor_actor_assets import project, write_glb
from test_editor_document import config, human


@pytest.mark.parametrize('value', [0., -.1, float('nan'), float('inf'), True, '0.9', None])
def test_invalid_uniform_scale_is_rejected_without_asset_reads(value):
    with pytest.raises(ValueError, match='uniform_scale'):
        _spec(uniform_scale=value)


def test_default_roundtrip_retains_historical_fields_and_bytes():
    legacy = _spec().to_dict()
    assert 'uniform_scale' not in legacy
    assert HumanSpec.from_dict(dict(legacy, uniform_scale=1.)).to_dict() == legacy
    assert HumanSpec.from_dict(dict(legacy, uniform_scale=.95)).to_dict()['uniform_scale'] == .95


@pytest.mark.parametrize('scale', [.95, .9])
def test_native_scales_entire_gait_about_floor_and_uses_native_model_scale(
        scale, native_stub, asset_fixture):
    spec, _, walk = asset_fixture
    # Nonzero clip translations exercise the terms outside skeleton scaling.
    walk['transform_array'][:, :3, 3] = np.column_stack((
        np.sin(np.arange(130)) * .02, np.cos(np.arange(130)) * .03, np.arange(130) * .01))
    Path(spec.motion).write_bytes(pickle.dumps(dict(walk_motion=walk)))
    files = hashes(spec.asset_files())
    offsets = np.linspace(-.08, .12, 130)
    spec = replace(spec, grounding=_receipt(files), gait_phase=.17)
    spec.grounding['offsets_y_m'] = offsets.tolist()
    manager = native_stub[0].get_articulated_object_manager()
    calls = []
    original = manager.add_articulated_object_from_urdf
    manager.add_articulated_object_from_urdf = lambda *a, **kw: (calls.append(kw), original(*a, **kw))[1]
    native_stub[0].get_articulated_object_manager = lambda: manager
    ordinary = AnimatedHuman(native_stub[0], spec, load_trajectory=False)
    small_spec = replace(spec, uniform_scale=scale, root_height=spec.root_height * scale,
        body_radius=spec.body_radius * scale, body_height=spec.body_height * scale)
    small = AnimatedHuman(native_stub[0], small_spec, load_trajectory=False)
    assert calls == [dict(fixed_base=True, maintain_link_order=True),
        dict(fixed_base=True, maintain_link_order=True, global_scale=scale, force_reload=True)]
    np.testing.assert_allclose(small.displacement, ordinary.displacement * scale)
    floor = np.array([1.2, -.21, 3.4])
    for frame in range(130):
        distance = frame * .97
        yaw = frame * .117
        ordinary.pose_gait(floor, yaw, distance)
        small.pose_gait(floor, yaw, distance * scale)
        a, b = ordinary.obj.transformation.value, small.obj.transformation.value
        np.testing.assert_allclose(b[:3, :3], a[:3, :3], atol=1e-14)
        np.testing.assert_allclose(b[:3, 3] - floor, (a[:3, 3] - floor) * scale, atol=1e-14)
        np.testing.assert_array_equal(small.obj.joint_positions, ordinary.obj.joint_positions)
        # Native global_scale scales link/skin coordinates, not floor roots.
        vertices = np.array([[.2, -.5, .1], [-.1, .3, .4]])
        world_a = vertices @ a[:3, :3].T + a[:3, 3]
        world_b = (vertices * scale) @ b[:3, :3].T + b[:3, 3]
        np.testing.assert_allclose(world_b - floor, (world_a - floor) * scale, atol=1e-14)
    assert small_spec.visual_floor_offset == pytest.approx(0.)


@pytest.mark.parametrize('scale', [.95, .9])
def test_replay_scales_skin_roots_and_gait_stride_once(scale, replay_assets, tmp_path):
    spec, files, _ = replay_assets
    spec = replace(spec, root_height=.9, grounding=receipt(hashes(files), np.linspace(-.1, .2, 130).tolist()))
    old = export_human_tracks(replay(spec.to_dict()), tmp_path / 'old', 'data')[0]
    small = replace(spec, uniform_scale=scale, root_height=.9 * scale,
        body_radius=spec.body_radius * scale, body_height=spec.body_height * scale)
    new = export_human_tracks(replay(small.to_dict()), tmp_path / 'new', 'data')[0]
    a, b = [np.asarray(t['gait']['roots']).reshape(-1, 4, 4) for t in (old, new)]
    np.testing.assert_allclose(b[:, :3], a[:, :3] * scale, atol=1e-14)
    np.testing.assert_array_equal(b[:, 3], a[:, 3])
    np.testing.assert_allclose(new['gait']['displacement'], np.asarray(old['gait']['displacement']) * scale)
    assert new['gait']['bone_positions'] == old['gait']['bone_positions']
    assert new['gait']['joints'] == old['gait']['joints']
    assert new['track'] == old['track'] and new['times'] == old['times']


@pytest.mark.parametrize('scale', [.95, .9])
def test_collision_observer_and_browser_keep_actual_body_dimensions(scale):
    sim, person = scene(delta=0.)
    person.spec = replace(person.spec, uniform_scale=scale, root_height=.9 * scale,
        body_radius=.3 * scale, body_height=1.8 * scale)
    bounds = np.asarray(sim.collision_obstacles(.5, 1.5)[0]['bounds_start'])
    assert bounds[0, 1] == pytest.approx(2.)
    assert bounds[1, 1] == pytest.approx(2. + 1.8 * scale)
    actor = sim._observer_actor_display(.5)['actors'][0]
    np.testing.assert_allclose(actor['size_xyz'], [.6 * scale, 1.8 * scale, .6 * scale])
    node = shutil.which('node')
    if not node:
        pytest.skip('Node required for browser floor contract')
    source = Path(__file__).resolve().parents[2] / 'src/campaign_editor/static/motion.js'
    url = 'data:text/javascript;base64,' + base64.b64encode(source.read_bytes()).decode()
    program = "const {humanVisualFloorOffset:f}=await import(process.argv[1]); console.log(f(JSON.parse(process.argv[2])));"
    result = subprocess.run([node, '--input-type=module', '-e', program, url, json.dumps(person.spec.to_dict())],
        capture_output=True, text=True, check=True, timeout=20)
    assert float(result.stdout) == pytest.approx(0.)


def test_editor_compile_preserves_scale_without_shrinking_declared_body_twice(config, tmp_path):
    p = new_project([config])
    actor = human()
    actor.update(uniform_scale=.9, root_height=.81, body_radius=.54, body_height=1.62)
    s = p['scenes'][0]
    s['difficulty_profiles']['d1']['humans'] = [actor]
    value = compile_scene(p, s['id'], 'd1', tmp_path / 'tracks')['humans'][0]
    for field in ('uniform_scale', 'root_height', 'body_radius', 'body_height'):
        assert value[field] == actor[field]
    assert value['trajectory']['type'] == 'recorded_crowd'


def test_rest_preview_scales_original_model_and_separates_cache_identity(tmp_path):
    urdf = tmp_path / 'human.urdf'
    urdf.write_text('<robot/>')
    urdf.with_suffix('.ao_config.json').write_text(json.dumps(dict(render_asset='human.glb')))
    model = write_glb(tmp_path / 'human.glb')
    original = model.read_bytes()
    old = actor_assets(project(), 'room', 'human', dict(asset=str(urdf)))
    new = actor_assets(project(), 'room', 'human', dict(asset=str(urdf), uniform_scale=.9))
    np.testing.assert_allclose(new['world_from_asset'], np.diag([.9, .9, .9, 1.]))
    assert old['appearance_key'] != new['appearance_key']
    assert model.read_bytes() == original
