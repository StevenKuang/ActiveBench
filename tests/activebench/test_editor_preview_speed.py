"""Paired previews avoid unrelated condition work without changing frame inputs."""
import copy
from pathlib import Path

import numpy as np
import pytest

from campaign_editor.backends.activebench import worker
from campaign_editor.backends.activebench.document import compile_scene, new_project


@pytest.fixture
def project(tmp_path):
    payload = dict(habitat=dict(scene_path=str(tmp_path / 'scene.glb'),
        width=640, height=480, hfov=75.), campaign=dict(scene='room', difficulty='d0'),
        start_pose=[1., 1.3, 2., .1, -.2], seed=0, trajectory_seed=0,
        episode=dict(clock_mode='realtime_wall_v1', max_sim_time=2., collision='none'))
    value = new_project([payload])
    value.update(budget_seconds=2., seed=13, trajectory_seed=17)
    scene = value['scenes'][0]
    scene['evaluation']['uniform']['resolution'] = 32
    scene['difficulty_profiles']['d1']['humans'] = [dict(name='unavailable-track',
        asset='person.urdf', motion='native-walk.pkl', appearance='custom',
        trajectory=dict(type='recorded_crowd', path=str(tmp_path / 'missing-crowd.npz'),
                        sha256='0' * 64, index=0))]
    scene['difficulty_profiles']['d2']['distractors'] = [dict(name='chair', object_template='chair',
        scale=1.6, trajectory=dict(type='waypoint_patrol',
            waypoints=[[0., 1., 0.], [1., 1., 0.]], speed=.4, mode='pingpong'))]
    return value


class FrameSimulator:
    """Small deterministic responses; only validates the worker contract."""
    def __init__(self):
        self.calls = []
        self.closed = False

    def observe(self, pose, time_s, **options):
        self.calls.append((pose, time_s, options))
        return dict(rgb=np.full((1, 4, 3), 40, np.uint8),
            rgb_clean=np.full((1, 4, 3), 100, np.uint8),
            depth=np.asarray([[.4, .6, .8, .2]]),
            depth_clean=np.asarray([[.5, .5, .8, .5]]),
            human_mask=np.asarray([[True, True, False, False]]))

    def close(self):
        self.closed = True


@pytest.mark.parametrize('unselected_track', ['missing_recorded', 'editable_waypoints'])
def test_paired_preview_of_available_condition_does_not_compile_other_human_recordings(project, tmp_path, monkeypatch, unselected_track):
    if unselected_track == 'editable_waypoints':
        project['scenes'][0]['difficulty_profiles']['d1']['humans'][0]['trajectory'] = dict(
            type='waypoint_patrol', waypoints=[[0., 0., 0.], [1., 0., 0.]],
            speed=.3, mode='pingpong')
    original = copy.deepcopy(project)
    expected = compile_scene(project, 'room', 'd2', tmp_path / 'expected')
    sim, payloads = FrameSimulator(), []
    monkeypatch.setattr(worker, 'simulator', lambda payload: payloads.append(payload) or sim)
    result = worker.run_job(dict(operation='preview', project=project, scene_id='room',
        difficulty='d2', time_s=.5), tmp_path / 'preview')
    assert payloads == [expected]
    assert project == original
    assert sim.closed and len(sim.calls) == 1
    pose, time_s, options = sim.calls[0]
    assert pose.position.tolist() == original['scenes'][0]['start_pose'][:3]
    assert time_s == .5 and options == dict(include_clean=True, include_mask=True)
    assert result['occlusion_fraction'] == .5
    assert result['human_occlusion_fraction'] == .25
    assert set(result['_assets']) == {'rgb_url', 'clean_url', 'mask_url'}
    assert all(Path(path).is_file() for path in result['_assets'].values())
    assert not list((tmp_path / 'preview').rglob('humans.npz'))


def test_uniform_cube_paired_preview_preserves_selected_dynamic_objects_and_humans(project, tmp_path, monkeypatch):
    scene = project['scenes'][0]
    scene['difficulty_profiles']['d2']['humans'] = [dict(name='edited-walker',
        asset='person.urdf', motion='native-walk.pkl', appearance='custom',
        trajectory=dict(type='waypoint_patrol', waypoints=[[0., 0., 0.], [.4, 0., .2]],
                        speed=.3, mode='pingpong'))]
    original = copy.deepcopy(project)
    sim, payloads = FrameSimulator(), []
    monkeypatch.setattr(worker, 'simulator', lambda payload: payloads.append(payload) or sim)
    result = worker.run_job(dict(operation='preview', project=project, scene_id='room',
        difficulty='d2', time_s=1., uniform_cube=True), tmp_path / 'cube')
    assert sim.closed and len(payloads) == 1
    payload = payloads[0]
    assert payload['habitat']['width'] == payload['habitat']['height'] == 32
    assert payload['habitat']['hfov'] == 90.
    assert payload['distractors'] == original['scenes'][0]['difficulty_profiles']['d2']['distractors']
    assert payload['humans'][0]['name'] == 'edited-walker'
    track = payload['humans'][0]['trajectory']
    assert track['type'] == 'recorded_crowd' and Path(track['path']).is_file()
    assert Path(track['path']).parent == tmp_path / 'cube/trajectories/d2'
    with np.load(track['path'], allow_pickle=False) as data:
        assert data['times'][0] == 0 and data['times'][-1] == project['budget_seconds']
    assert payload['seed'] == 13 and payload['trajectory_seed'] == 17
    assert payload['episode']['max_sim_time'] == project['budget_seconds']
    assert result['human_occlusion_fraction'] == .25
    assert sim.calls[0][2] == dict(include_clean=True, include_mask=True)
    assert project == original


@pytest.mark.parametrize('operation', ['validate', 'sample_uniform', 'sample_regional',
                                     'measure_regional', 'prepare_references', 'prepare_collision'])
def test_validation_and_evaluation_still_require_other_condition_recordings(project, tmp_path, monkeypatch, operation):
    # An unrelated unavailable recording must remain a campaign preparation
    # failure. The selected-frame shortcut must not leak into scientific checks.
    def unexpected(payload):
        pytest.fail('A missing required human recording must fail before opening the simulator')
    monkeypatch.setattr(worker, 'simulator', unexpected)
    with pytest.raises(FileNotFoundError, match='missing-crowd'):
        worker.run_job(dict(operation=operation, project=project, scene_id='room',
            difficulty='d2', time_s=.5), tmp_path / operation)


def test_paired_preview_still_requires_its_selected_human_recording(project, tmp_path, monkeypatch):
    monkeypatch.setattr(worker, 'simulator', lambda payload: pytest.fail('Invalid selected track must fail first'))
    with pytest.raises(FileNotFoundError, match='missing-crowd'):
        worker.run_job(dict(operation='preview', project=project, scene_id='room',
            difficulty='d1', time_s=.5), tmp_path / 'selected-missing')
