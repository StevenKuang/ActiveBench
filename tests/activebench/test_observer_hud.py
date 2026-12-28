"""Actual-clock bounds and independent planning/execution display contracts."""
import json
import numpy as np
from activebench.ros_observer import LedgerObserver
from activebench.visualization.hud import render_hud


def emit(root, *rows):
    with (root/'runtime-events.jsonl').open('a') as f:
        for row in rows: f.write(json.dumps(row)+'\n')


def test_clock_wait_running_deadline_stop_and_epoch(tmp_path):
    observer = LedgerObserver(tmp_path)
    assert observer.status(100)['clock_state'] == 'waiting'
    emit(tmp_path, dict(type='ready', epoch_monotonic_s=100, deadline_monotonic_s=220))
    observer.poll()
    assert observer.status(130)['episode_elapsed_s'] == 30
    assert observer.status(999)['episode_elapsed_s'] == 120
    assert observer.status(999)['clock_state'] == 'deadline_reached'
    (tmp_path/'manifest.json').write_text(json.dumps(dict(clock=dict(epoch_monotonic_s=100, acquisition_stop_monotonic_s=175))))
    status = observer.status(999)
    assert status['episode_elapsed_s'] == 75 and status['clock_state'] == 'stopped'
    emit(tmp_path, dict(type='ready', epoch_monotonic_s=300, deadline_monotonic_s=420))
    observer.poll()
    assert observer.status(305)['episode_elapsed_s'] == 5
    assert observer.status(305)['clock_state'] == 'running'


def test_overlap_identity_matching_and_hud_pixels(tmp_path):
    observer = LedgerObserver(tmp_path)
    emit(tmp_path, dict(type='ready', epoch_monotonic_s=100, deadline_monotonic_s=220),
         dict(type='decision_submitted', request_id='r1', submitted_monotonic_s=101),
         dict(type='command_started', request_id='r1', command_id='c1', action={'kind':'move'}, execution_time_s=2),
         dict(type='decision_submitted', request_id='r2', submitted_monotonic_s=104),
         dict(type='action_rejected', request_id='r0', reason='stale_reply'),
         dict(type='command_completed', command_id='old', source_time_s=4))
    observer.poll(); status = observer.status(106)
    assert status['planning_state']['request_id'] == 'r2' and status['planning_state']['state'] == 'pending'
    assert status['planning_state']['age_s'] == 2
    assert status['execution_state']['command_id'] == 'c1' and status['execution_state']['state'] == 'executing'
    first = render_hud(status); second = render_hud(status)
    assert first.shape == (180,900,3) and first.dtype == np.uint8
    np.testing.assert_array_equal(first, second)
    emit(tmp_path, dict(type='takeoff_request_completed', request_id='r2', received_monotonic_s=107),
         dict(type='command_expired', command_id='c1', reason='lease_end', source_time_s=8))
    observer.poll(); final = observer.status(150)
    assert final['planning_state']['age_s'] == 3 and final['planning_state']['state'] == 'completed'
    assert final['execution_state']['state'] == 'command_expired'
    assert final['execution_state']['terminal_reason'] == 'lease_end'
    assert not np.array_equal(first, render_hud(final))
    emit(tmp_path, dict(type='ready', epoch_monotonic_s=300, deadline_monotonic_s=420))
    observer.poll(); final = observer.status(301)
    assert final['planning_state'] is None and final['execution_state'] is None


def test_completed_manifest_wrong_epoch_does_not_freeze(tmp_path):
    observer = LedgerObserver(tmp_path)
    emit(tmp_path, dict(type='ready', epoch_monotonic_s=100, deadline_monotonic_s=220))
    observer.poll()
    (tmp_path/'manifest.json').write_text(json.dumps(dict(clock=dict(epoch_monotonic_s=90, acquisition_stop_monotonic_s=95))))
    assert observer.status(105)['episode_elapsed_s'] == 5


def test_existing_completed_manifest_before_first_epoch_poll(tmp_path):
    (tmp_path/'manifest.json').write_text(json.dumps(dict(clock=dict(
        epoch_monotonic_s=100, acquisition_stop_monotonic_s=175))))
    observer = LedgerObserver(tmp_path)
    assert observer.status(999)['clock_state'] == 'waiting'
    emit(tmp_path, dict(type='ready', epoch_monotonic_s=100, deadline_monotonic_s=220))
    observer.poll()
    status = observer.status(999)
    assert status['clock_state'] == 'stopped' and status['episode_elapsed_s'] == 75
