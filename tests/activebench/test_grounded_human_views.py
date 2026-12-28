"""Grounded human envelopes and Spark gait roots preserve their floor binding."""
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import pickle
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from activebench.humans import HumanSpec, RecordedHumanTrajectory
from activebench.sim import DynamicSceneSim
from activebench.web_humans import export_human_tracks


def receipt(files=None, offsets=None):
    return dict(schema='native_gait_skin_floor_v1', offsets_y_m=offsets or [0.] * 130,
        asset_hashes=files or {str(i): '0' * 64 for i in range(4)}, reference_root_height_m=.9)


def trajectory():
    value = RecordedHumanTrajectory.__new__(RecordedHumanTrajectory)
    value.index = 0
    value.data = (np.array([0., 1., 2.]), np.array([[[0., 2., 0.]], [[1., 2., 1.]], [[2., 2., 0.]]]),
                  np.zeros((3, 1)), np.arange(3, dtype=float)[:, None], {})
    return value


def scene(*, delta, grounded=True, gait_offset=.3):
    spec = HumanSpec('walker', '/unused/walker.urdf', '/unused/walk.pkl',
        dict(type='recorded_crowd', path='/unused/track.npz', index=0), root_height=.9 + delta,
        grounding=receipt() if grounded else None)
    root = np.eye(4)
    root[:3, 3] = [.5, 2. + spec.root_height + gait_offset, .5]
    human = SimpleNamespace(spec=spec, trajectory=trajectory(), obj=SimpleNamespace(transformation=root, joints=[1, 2]))
    sim = DynamicSceneSim.__new__(DynamicSceneSim)
    sim._scene_owner = threading.get_ident()
    sim._objects, sim._humans = [], [human]
    sim.config = SimpleNamespace(distractors=[], humans=[spec], trajectory_seed=0)
    return sim, human


@pytest.mark.parametrize('delta', [-.22, .18])
def test_grounded_collision_envelope_uses_visual_floor_for_both_bounds(delta):
    sim, human = scene(delta=delta)
    before = human.obj.transformation.copy()
    result = sim.collision_obstacles(.5, 1.5)[0]
    bounds = np.asarray(result['bounds_start'])
    assert bounds[0, 1] == pytest.approx(2. + delta)
    assert bounds[1, 1] == pytest.approx(2. + delta + human.spec.body_height)
    assert result['bounds_start'] == result['bounds_end']
    assert result['approximation']['floor_delta_m'] == pytest.approx(delta)
    np.testing.assert_array_equal(human.obj.transformation, before)
    assert human.obj.joints == [1, 2]


@pytest.mark.parametrize('delta', [-.22, .18])
def test_grounded_observer_envelope_ignores_gait_root_bob_and_preserves_actual_root(delta):
    sim, human = scene(delta=delta, gait_offset=.37)
    first = sim._observer_actor_display(.5)['actors'][0]
    expected = [.5, 2. + delta + human.spec.body_height / 2, .5]
    np.testing.assert_allclose(np.asarray(first['T_world_actor'])[:3, 3], expected)
    np.testing.assert_array_equal(first['T_world_root'], human.obj.transformation)
    human.obj.transformation[1, 3] -= .61
    second = sim._observer_actor_display(.5)['actors'][0]
    assert second['T_world_actor'] == first['T_world_actor']
    assert second['T_world_root'] != first['T_world_root']
    assert second['center_policy'] == 'world_upright_recorded_floor_plus_visual_floor_delta_plus_half_body_height'


def test_legacy_custom_root_height_keeps_old_collision_and_root_following_envelope():
    sim, human = scene(delta=.18, grounded=False, gait_offset=.37)
    result = sim.collision_obstacles(.5, 1.5)[0]
    assert result['bounds_start'][0][1] == 2.
    assert result['bounds_start'][1][1] == 2. + human.spec.body_height
    assert 'floor_delta_m' not in result['approximation']
    first = sim._observer_actor_display(.5)['actors'][0]
    assert first['T_world_actor'][1][3] == pytest.approx(2. + .37 + human.spec.body_height / 2)
    assert first['center_policy'] == 'world_upright_actual_root_minus_declared_root_height_plus_half_body_height'
    human.obj.transformation[1, 3] += .1
    second = sim._observer_actor_display(.5)['actors'][0]
    assert second['T_world_actor'][1][3] - first['T_world_actor'][1][3] == pytest.approx(.1)


@pytest.fixture
def replay_assets(tmp_path):
    folder = tmp_path / 'assets'
    folder.mkdir()
    asset = folder / 'walker.urdf'
    asset.write_text('<robot><link name="pelvis"/><link name="limb"/>'
        '<joint name="joint" type="spherical"><parent link="pelvis"/><child link="limb"/>'
        '<origin xyz="0 0 0" rpy="0 0 0"/></joint></robot>')
    config = asset.with_suffix('.ao_config.json')
    config.write_text(json.dumps(dict(render_asset='walker.glb')))
    render = folder / 'walker.glb'
    render.write_bytes(b'fixture-render-model')
    motion = folder / 'walk.pkl'
    walk = dict(joints_array=np.tile([0., 0., 0., 1.], (130, 1, 1)),
        transform_array=np.tile(np.eye(4), (130, 1, 1)), displacement=np.arange(130, dtype=float))
    motion.write_bytes(pickle.dumps(dict(walk_motion=walk)))
    spec = HumanSpec('walker', str(asset), str(motion),
        dict(type='recorded_crowd', path='unused.npz', index=0), root_height=1.04)
    files = [asset, config, render, motion]
    return spec, files, walk


def hashes(files):
    return {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def replay(value):
    return SimpleNamespace(manifest=dict(humans=[value]), humans=[('walker', trajectory())], t_end=1.5)


def test_spark_roots_add_only_the_matching_world_y_grounding_offset(replay_assets, tmp_path):
    spec, files, _ = replay_assets
    offsets = np.linspace(-.1, .23, 130).tolist()
    old = export_human_tracks(replay(spec.to_dict()), tmp_path / 'old', 'data')[0]
    grounded = replace(spec, grounding=receipt(hashes(files), offsets))
    new = export_human_tracks(replay(grounded.to_dict()), tmp_path / 'new', 'data')[0]
    old_roots, new_roots = [np.asarray(value['gait']['roots']).reshape(-1, 4, 4) for value in (old, new)]
    expected = np.zeros_like(old_roots)
    expected[:, 1, 3] = offsets
    np.testing.assert_allclose(new_roots - old_roots, expected, atol=1e-15)
    np.testing.assert_array_equal(old_roots[:, 1, 3], [spec.root_height] * 130)
    assert set(new) == set(old)
    for field in ('times', 'track'):
        assert new[field] == old[field]
    for field in ('phase', 'displacement', 'joints', 'bone_names', 'bone_positions', 'root_bone'):
        assert new['gait'][field] == old['gait'][field]


@pytest.mark.parametrize('changed', range(4))
def test_spark_rejects_any_changed_grounding_asset_before_loading_pickle(replay_assets, tmp_path, monkeypatch, changed):
    spec, files, _ = replay_assets
    grounded = replace(spec, grounding=receipt(hashes(files)))
    files[changed].write_bytes(files[changed].read_bytes() + b' \n')
    monkeypatch.setattr('activebench.web_humans.pickle.load', lambda *_: pytest.fail('loaded mismatched motion pickle'))
    with pytest.raises(ValueError, match='grounding asset'):
        export_human_tracks(replay(grounded.to_dict()), tmp_path / 'out', 'data')


def test_spark_checks_grounding_frame_count_after_exactly_one_trusted_load(replay_assets, tmp_path, monkeypatch):
    spec, files, walk = replay_assets
    shortened = {key: value[:-1] for key, value in walk.items()}
    Path(spec.motion).write_bytes(pickle.dumps(dict(walk_motion=shortened)))
    grounded = replace(spec, grounding=receipt(hashes(files)))
    original = pickle.load
    loads = []
    def load(stream):
        loads.append(stream.name)
        return original(stream)
    monkeypatch.setattr('activebench.web_humans.pickle.load', load)
    with pytest.raises(ValueError, match='frame count'):
        export_human_tracks(replay(grounded.to_dict()), tmp_path / 'out', 'data')
    assert loads == [spec.motion]


def test_spark_validates_relocated_quartet_without_rewriting_original_hash_keys(replay_assets, tmp_path, monkeypatch):
    spec, files, _ = replay_assets
    prefix = Path(spec.asset).parent
    monkeypatch.setenv('HABITAT_SIM_ROOT', str(prefix))
    archived = lambda path: '/recovery/Projects/habitat-sim/' + Path(path).name
    value = replace(spec, grounding=receipt({archived(path): digest for path, digest in hashes(files).items()})).to_dict()
    value['asset'], value['motion'] = archived(spec.asset), archived(spec.motion)
    before = copy.deepcopy(value)
    result = export_human_tracks(replay(value), tmp_path / 'out', 'data')[0]
    assert value == before
    assert len(result['gait']['roots']) == 130
    assert (tmp_path / 'out' / result['glb']).read_bytes() == files[2].read_bytes()
