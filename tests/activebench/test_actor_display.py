"""CPU-only actual-object stand-ins for viewer actor bounds and lifecycle."""
import copy
import json
from types import SimpleNamespace as NS
import numpy as np
import pytest
from activebench.sim import DynamicSceneSim
from activebench.ros_observer import actor_display, LedgerObserver


def rigid():
    t = np.eye(4); t[:3, 3] = [2, 3, 4]
    return NS(transformation=t, aabb=NS(min=[-1, 0, -2], max=[1, 2, 2]))


def payload():
    return dict(schema='observer_actor_display_v1', frame='habitat_yup', scene_time_s=1., actors=[
        dict(id='rigid:cup', kind='rigid', representation='rigid_bounds',
             T_world_actor=np.eye(4).tolist(), size_xyz=[1, 2, 3])])


def test_actual_bounds_and_human_root_envelope():
    scene = object.__new__(DynamicSceneSim)
    scene.config = NS(distractors=[NS(name='cup')]); scene._objects = [rigid()]
    root = np.eye(4); root[:3, 3] = [4, 1.1, 6]
    scene._humans = [NS(obj=NS(transformation=root),
        spec=NS(name='walker', body_radius=.3, body_height=1.8, root_height=.9))]
    result = scene._observer_actor_display(1.)
    a, b = result['actors']
    np.testing.assert_allclose(np.asarray(a['T_world_actor'])[:3, 3], [2, 4, 4])
    assert a['size_xyz'] == [2, 2, 4]
    assert b['T_world_root'] == root.tolist()
    assert b['size_xyz'] == [.6, 1.8, .6]
    np.testing.assert_allclose(np.asarray(b['T_world_actor'])[:3, 3], root[:3, 3])
    scene._objects[0].transformation[0, 3] = 99
    assert a['T_world_actor'][0][3] == 2  # owned output


def test_optout_and_ten_hz(monkeypatch):
    scene = object.__new__(DynamicSceneSim); scene._objects = []; scene._humans = []
    scene._pose_distractors = lambda *args, **kwargs: None
    scene.config = NS(distractors=[])
    monkeypatch.delenv('ACTIVEBENCH_OBSERVER_ACTORS', raising=False)
    assert 'actor_display' not in scene.advance_scene(0.)
    monkeypatch.setenv('ACTIVEBENCH_OBSERVER_ACTORS', '1')
    assert 'actor_display' in scene.advance_scene(0.)
    assert 'actor_display' not in scene.advance_scene(.05)
    assert scene.advance_scene(.1)['actor_display']['actors'] == []


@pytest.mark.parametrize('change', ['duplicate', 'rotation', 'size', 'frame', 'roster'])
def test_bad_payload_rejected(change):
    v = payload()
    if change == 'duplicate': v['actors'] *= 2
    if change == 'rotation': v['actors'][0]['T_world_actor'][0][0] = 2
    if change == 'size': v['actors'][0]['size_xyz'][0] = 0
    if change == 'frame': v['frame'] = 'estimated_map'
    if change == 'roster': v['actors'] *= 65
    with pytest.raises(ValueError): actor_display(v)


def test_ledger_raw_frame_removal_regression_and_epoch_reset(tmp_path):
    p = tmp_path/'runtime-timing.jsonl'; ledger = LedgerObserver(tmp_path)
    def append(stamp, display, epoch=10):
        row = dict(type='control_actor_update', epoch_monotonic_s=epoch,
            scene_time_s=stamp, camera_pose_evaluator_only=[0,0,0,0,0],
            actor_update=dict(distractor_count=len(display['actors']), human_count=0, actor_display=display))
        with p.open('a') as f: f.write(json.dumps(row)+'\n')
        ledger.poll()
    v = payload(); append(1, v)
    assert ledger.status(11)['actor_display']['frame'] == 'habitat_yup'
    stale = copy.deepcopy(v); stale['scene_time_s'] = .5; append(1.1, stale)
    assert ledger.actor_display is None and ledger.error_count == 1
    empty = dict(v, scene_time_s=1.2, actors=[]); append(1.2, empty)
    assert ledger.actor_display['actors'] == []
    with p.open('a') as f: f.write(json.dumps(dict(epoch_monotonic_s=20))+'\n')
    ledger.poll(); assert ledger.actor_display is None


def test_optional_export_failure_preserves_scene_and_observer_pose(monkeypatch, tmp_path):
    scene = object.__new__(DynamicSceneSim); scene.config = NS(distractors=[NS(name='cup')])
    scene._objects = [NS(transformation=np.eye(4), aabb=NS(min=[0, 0, 0], max=[0, 1, 1]))]
    scene._humans = []; posed = []
    scene._pose_distractors = lambda t, clean: posed.append(t)
    monkeypatch.setenv('ACTIVEBENCH_OBSERVER_ACTORS', '1')
    update = scene.advance_scene(1.)
    assert posed == [1.] and scene._scene_time == 1.
    assert update['distractor_count'] == 1 and 'actor_display_error' in update
    assert 'actor_display_error' not in scene.advance_scene(1.05)  # failed attempts are rate limited too
    ledger = LedgerObserver(tmp_path); ledger.actor_display = payload()
    row = dict(type='control_actor_update', epoch_monotonic_s=10., scene_time_s=1.,
        camera_pose_evaluator_only=[1, 2, 3, 0, 0], actor_update=update)
    (tmp_path/'runtime-timing.jsonl').write_text(json.dumps(row)+'\n')
    ledger.poll()
    assert ledger.actor_display is None and ledger.error_count == 1
    assert ledger.actor_counts == dict(distractor_count=1, human_count=0)
    assert ledger.pose_time == 1 and ledger.control_rows == 1
    np.testing.assert_allclose(ledger.pose[:3, 3], [1, -3, 2])
