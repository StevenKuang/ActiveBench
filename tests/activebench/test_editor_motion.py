"""Compare browser preview motion against actual simulator trajectory classes."""
import base64
import copy
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from activebench.distractors import make_trajectory
from activebench.humans import RecordedHumanTrajectory
from campaign_editor.backends.activebench.document import compile_human_recording
from campaign_editor.backends.activebench.motion import geometry_motion, motion_pose


def scene_with(*, objects=(), humans=()):
    return dict(difficulty_profiles={
        difficulty: dict(distractors=copy.deepcopy(list(objects)) if difficulty == 'd1' else [],
                         humans=copy.deepcopy(list(humans)) if difficulty == 'd1' else [])
        for difficulty in ('d0', 'd1', 'd2', 'd3')})


def browser(cases, action='pose'):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node is required to compare the browser evaluator with Python')
    source = Path(__file__).resolve().parents[2] / 'src/campaign_editor/static/motion.js'
    module = 'data:text/javascript;base64,' + base64.b64encode(source.read_bytes()).decode()
    script = '''
      import fs from 'node:fs';
      const {actorPose, translateActor} = await import(process.argv[1]);
      const request = JSON.parse(fs.readFileSync(0, 'utf8'));
      const result = request.cases.map(c => {
        try {
          return request.action === 'translate' ? translateActor(c.actor, c.delta) :
            actorPose(c.actor, c.kind, c.time, c.record);
        } catch (error) { return {error: error.message}; }
      });
      process.stdout.write(JSON.stringify(result));
    '''
    completed = subprocess.run([node, '--input-type=module', '-e', script, module],
        input=json.dumps(dict(cases=cases, action=action)), text=True,
        capture_output=True, check=True, timeout=30)
    return json.loads(completed.stdout)


def assert_pose(actual, expected):
    assert not isinstance(actual, dict), actual
    np.testing.assert_allclose(actual[0], expected[0], atol=1e-10, rtol=1e-10)
    delta = (actual[1] - expected[1] + np.pi) % (2 * np.pi) - np.pi
    assert delta == pytest.approx(0., abs=1e-10)


@pytest.mark.parametrize('trajectory', [
    # Missing mode must retain the native default closed loop.
    dict(type='waypoint_patrol', waypoints=[[0, 0, 0], [1, 0, 0], [1, 0, 2]], speed=1.),
    # Coincident points and exact knots select the outgoing nonzero segment.
    dict(type='waypoint_patrol', waypoints=[[0, 0, 0], [0, 0, 0], [1, 0, 0], [1, 0, 0], [1, 1, 2]], speed=1., mode='pingpong'),
    dict(type='waypoint_patrol', waypoints=[[0, 0, 0], [1, 0, 0], [1, 0, 2]], speed=.7, phase=-3.2, mode='pingpong'),
    dict(type='waypoint_patrol', waypoints=[[0, 0, 0], [1, 0, 0]], speed=1., phase=.2, face_motion=False),
    dict(type='circle', center=[1, 2, 3], radius=2., angular_speed=-.8, phase=-2.2),
    dict(type='circle', center=[1, 2, 3], radius=2., angular_speed=0., phase=2.2),
])
def test_browser_native_motion_matches_simulator_at_knots_and_reversals(trajectory):
    actor = dict(name='box', trajectory=trajectory)
    times = [0., .1, .2, 1., 2., 3., 4., 5., 7.2]
    actual = browser([dict(actor=actor, kind='object', time=t) for t in times])
    native = make_trajectory(trajectory)
    for time, pose in zip(times, actual):
        assert_pose(pose, native.pose_at(time))


def test_seeded_random_walk_resolves_same_object_index_and_explicit_seed():
    trajectory = dict(type='random_walk', bounds_min=[-1, 0, -2], bounds_max=[3, 0, 2],
                      num_waypoints=6, speed=.6)
    actors = [dict(name='first', trajectory=trajectory),
              dict(name='second', trajectory=trajectory),
              dict(name='explicit', trajectory=dict(trajectory, seed=77))]
    records = geometry_motion(scene_with(objects=actors), 8., 19)['d1']
    cases, expected = [], []
    for index, (actor, record) in enumerate(zip(actors, records)):
        native = make_trajectory(actor['trajectory'], seed=19 + index)
        np.testing.assert_allclose(record['motion']['waypoints'], native.waypoints)
        assert record['trajectory_seed'] == 19
        assert record['source_trajectory'] == actor['trajectory']
        for time in [0., .5, 2.3, 8.]:
            cases.append(dict(actor=actor, kind='object', time=time, record=record))
            expected.append(native.pose_at(time))
    for actual, target in zip(browser(cases), expected):
        assert_pose(actual, target)


def test_edited_source_cannot_animate_old_recorded_or_random_track():
    actor = dict(name='random', trajectory=dict(type='random_walk', bounds_min=[0, 0, 0],
        bounds_max=[1, 1, 1], speed=.4))
    record = geometry_motion(scene_with(objects=[actor]), 2., 4)['d1'][0]
    edited = copy.deepcopy(actor)
    edited['trajectory']['speed'] = .8
    result = browser([dict(actor=edited, kind='object', time=1., record=record)])[0]
    assert 'Load current motion data' in result['error']


def test_recorded_knots_and_wrapped_headings_survive_horizon_clipping(tmp_path):
    times = np.array([0., .2, .21, .9, 1.5, 2.])
    positions = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 2], [2, 0, 2], [3, 0, 0], [4, 0, 0.]])
    headings = np.array([3.1, -3.1, -2.8, -.7, 1., 2.])
    path = tmp_path / 'crowd.npz'
    np.savez(path, times=times, positions=positions[:, None, :], headings=headings[:, None],
             metadata=np.asarray('{}'))
    actor = dict(name='walker', trajectory=dict(type='recorded_crowd', path=str(path), index=0))
    record = geometry_motion(scene_with(humans=[actor]), 1.35)['d1'][0]
    assert record['motion']['times'] == [0., .2, .21, .9, 1.35]
    track = RecordedHumanTrajectory(actor['trajectory'])
    queries = [0., .1, .2, .205, .21, .8, 1.2, 1.35]
    actual = browser([dict(actor=actor, kind='human', time=t, record=record) for t in queries])
    for time, pose in zip(queries, actual):
        assert_pose(pose, track.pose_at(time))
        assert_pose(motion_pose(record['motion'], time), track.pose_at(time))
    with pytest.raises(ValueError, match='does not cover'):
        geometry_motion(scene_with(humans=[actor]), 2.1)


def test_editable_human_preview_matches_exported_recording_with_shared_turn_knots(tmp_path):
    actors = [dict(name='a', trajectory=dict(type='waypoint_patrol',
                  waypoints=[[0., 0., 0.], [1., 0., 0.], [1., 0., 1.]],
                  mode='pingpong', speed=.7, phase=-.2)),
              dict(name='b', trajectory=dict(type='waypoint_patrol',
                  waypoints=[[0., 0., 0.], [0., 0., .53]], speed=.8))]
    duration = 3.15
    compiled = compile_human_recording(actors, duration, tmp_path/'export.npz')
    records = geometry_motion(scene_with(humans=actors), duration)['d1']
    cases, expected = [], []
    for index, (actor, record) in enumerate(zip(actors, records)):
        native = RecordedHumanTrajectory(dict(compiled, index=index))
        np.testing.assert_allclose(record['motion']['times'], native.data[0], atol=0., rtol=0.)
        np.testing.assert_allclose(record['motion']['positions'], native.data[1][:, index], atol=0., rtol=0.)
        np.testing.assert_allclose(record['motion']['yaws'], native.data[2][:, index], atol=0., rtol=0.)
        for time in np.concatenate([[0., duration], np.linspace(1.3, 1.7, 21)]):
            cases.append(dict(actor=actor, kind='human', time=float(time), record=record))
            expected.append(native.pose_at(float(time)))
    for actual, target in zip(browser(cases), expected):
        assert_pose(actual, target)


@pytest.mark.parametrize('trajectory', [
    dict(type='waypoint_patrol', waypoints=[[0, 0, 0], [1, 2, 3]], speed=.7, phase=-2.),
    dict(type='circle', center=[1, 2, 3], radius=2., angular_speed=-.8, phase=1.),
])
def test_whole_actor_drag_translates_path_without_changing_timing(trajectory):
    actor = dict(name='actor', trajectory=trajectory)
    delta = [2., -.5, -1.]
    translated = browser([dict(actor=actor, delta=delta)], action='translate')[0]
    before = make_trajectory(actor['trajectory'])
    after = make_trajectory(translated['trajectory'])
    for time in [0., .3, 2., 5.]:
        a, yaw_a = before.pose_at(time)
        b, yaw_b = after.pose_at(time)
        np.testing.assert_allclose(b, a + delta)
        assert yaw_b == pytest.approx(yaw_a)
    assert translated['trajectory']['phase'] == trajectory['phase']


def test_recorded_drag_requires_explicit_conversion_and_invalid_delta_rejected():
    actor = dict(name='walker', trajectory=dict(type='recorded_crowd', path='immutable.npz', index=0))
    result = browser([dict(actor=actor, delta=[1, 0, 0]), dict(actor=actor, delta=[1, 0])], action='translate')
    assert 'Convert this trajectory' in result[0]['error']
    assert 'finite XYZ' in result[1]['error']


def test_missing_recorded_data_and_out_of_horizon_times_are_not_fabricated(tmp_path):
    actor = dict(name='walker', trajectory=dict(type='recorded_crowd', path='missing.npz', index=0))
    assert 'Load current motion' in browser([dict(actor=actor, kind='human', time=0.)])[0]['error']
    with pytest.raises(ValueError, match='finite and positive'):
        geometry_motion(scene_with(), float('nan'))
