"""Offline playback contracts: recorded availability, rewind and bounded input."""
import hashlib
import json

import numpy as np
import pytest

from activebench.visualization import playback
from activebench.visualization.playback import ReplayClock, ReplayLedger


def write_rows(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))


def test_clock_pause_speed_clamp_and_every_seek_generation():
    wall = [1000.]
    clock = ReplayClock(100., 10., now=lambda: wall[0])
    wall[0] += 5
    assert clock.update() == 0 and clock.now_monotonic_s == 100
    clock.play()
    wall[0] += 2
    assert clock.update() == 2
    clock.set_speed(2)
    wall[0] += 1
    clock.pause()
    assert clock.cursor_s == 4 and not clock.playing
    wall[0] += 20
    assert clock.update() == 4
    clock.seek(-2)
    assert clock.cursor_s == 0 and clock.generation == 1
    clock.seek(0)
    assert clock.generation == 2
    clock.play()
    wall[0] += 20
    assert clock.update() == 10 and not clock.playing
    clock.seek(50)
    assert clock.cursor_s == 10 and clock.generation == 3
    assert clock.epoch == 100 and clock.duration_s == 10


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -1, True, '2'])
def test_clock_invalid_numbers(value):
    with pytest.raises(ValueError):
        ReplayClock(value, 10)
    with pytest.raises(ValueError):
        ReplayClock(100, value)
    clock = ReplayClock(100, 10)
    with pytest.raises(ValueError):
        clock.set_speed(value)
    if value != -1:
        with pytest.raises(ValueError):
            clock.seek(value)
    with pytest.raises(ValueError):
        clock.set_speed(0)


def fixture_episode(tmp_path):
    payload = tmp_path / 'state.json'
    payload.write_text('{"schema":"fixture"}')
    rotation = np.eye(4)
    angle = .4
    rotation[:3, :3] = [[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]]
    def publication(revision, available, eligible=True):
        return dict(type='state_validated', eligible_online=eligible,
                    host_available_monotonic_s=available,
                    received_monotonic_s=available - .1,
                    state_ref=dict(revision=revision, payload_ref=str(payload), source_watermark_s=.1),
                    payload_sha256=hashlib.sha256(payload.read_bytes()).hexdigest())
    write_rows(tmp_path / 'runtime-events.jsonl', [
        dict(type='ready', epoch_monotonic_s=100., deadline_monotonic_s=110.),
        dict(type='sensor_published', sequence=1, measurement_time_s=.1, availability_monotonic_s=101.),
        dict(type='decision_submitted', request_id='r', submitted_monotonic_s=101.2),
        publication(1, 102.),
        dict(type='command_started', command_id='c', request_id='r', execution_time_s=2.5, action={'kind': 'move'}),
        dict(type='command_completed', command_id='c', source_time_s=3., completed_monotonic_s=104.),
        publication(2, 105.),
        dict(type='sensor_published', sequence=2, measurement_time_s=3., availability_monotonic_s=106.),
        publication(90, 106.5, eligible=False),
        publication(100, 111.),
        dict(type='method_event_after_acquisition', eligible_online=False, host_available_monotonic_s=106.),
    ])
    actor = dict(id='human:0', kind='human', representation='human_body_envelope',
                 T_world_actor=np.eye(4).tolist(), size_xyz=[1., 2., 1.], T_world_root=rotation.tolist(),
                 center_policy='world_upright_actual_root_minus_declared_root_height_plus_half_body_height')
    def control(t, completed, x):
        return dict(type='control_actor_update', epoch_monotonic_s=100., deadline_monotonic_s=110.,
                    scene_time_s=t, completed_monotonic_s=completed, camera_pose_evaluator_only=[x, 2, 3, 0, 0],
                    actor_update=dict(actor_display=dict(schema='observer_actor_display_v1', frame='habitat_yup',
                                                          scene_time_s=t, actors=[actor])))
    write_rows(tmp_path / 'runtime-timing.jsonl', [control(.2, 100.8, 1), control(3., 105., 4)])
    calls = []
    def decoder(pub, **kwargs):
        calls.append(pub['state_ref']['revision'])
        rev = pub['state_ref']['revision']
        return dict(episode_id='test', revision=rev, estimate=dict(
            revision=rev, matrix=rotation, time_s=.1, frame='estimated_map', kind='full_se3'))
    return rotation, decoder, calls


def test_recorded_prefix_future_exclusion_full_roll_and_rewind(tmp_path):
    rotation, decoder, calls = fixture_episode(tmp_path)
    clock = ReplayClock(100, 10, now=lambda: 0.)
    replay = ReplayLedger(tmp_path, clock, estimate_decoder=decoder, max_path_points=1)
    replay.poll()
    assert replay.pose is None and replay.rgb is None and replay.revision == -1
    assert replay.frame_times == (1., 6.)
    clock.seek(1.9)
    replay.poll()
    assert replay.pose_time == .2 and replay.rgb['sequence'] == 1 and replay.revision == -1
    assert replay.planning_state['state'] == 'pending'
    clock.seek(2.2)
    replay.poll()
    assert replay.revision == 1 and calls == [1]
    np.testing.assert_allclose(replay.estimate['matrix'], rotation)
    np.testing.assert_allclose(replay.actor_display['actors'][0]['T_world_root'], rotation)
    clock.seek(3.5)
    replay.poll()
    assert replay.execution_state['state'] == 'executing'  # completion not yet available
    clock.seek(6.8)
    replay.poll()
    assert replay.revision == 2 and replay.rgb['sequence'] == 2
    assert replay.execution_state['state'] == 'command_completed'
    assert replay.pose_time == 3 and len(replay.path) == 1
    assert replay.input_stats['outside_timeline'] == 1
    previous = replay.ledger
    clock.seek(.5)
    assert replay.generation == clock.generation
    replay.poll()
    assert replay.ledger is not previous
    assert replay.pose is replay.rgb is replay.publication is replay.estimate is None
    assert replay.revision == -1 and not replay.path and replay.actor_display is None
    assert replay.execution_state is replay.planning_state is None
    status = replay.status(monotonic_s=1e20)
    assert status['episode_elapsed_s'] == .5
    assert status['clock_state'] == 'OFFLINE REPLAY paused'
    assert status['replay_generation'] == clock.generation
    clock.seek(10)
    replay.poll()
    assert replay.revision == 2  # ineligible and after-acquisition publications excluded


def test_playing_poll_and_status_use_cursor(tmp_path):
    wall = [0.]
    clock = ReplayClock(100, 10, now=lambda: wall[0])
    replay = ReplayLedger(tmp_path, clock)
    clock.play()
    wall[0] = 2
    replay.poll()
    status = replay.status(monotonic_s=-1)
    assert status['episode_elapsed_s'] == 2 and status['clock_state'].endswith('playing')
    clock.pause()
    wall[0] = 9
    replay.poll()
    assert replay.status()['episode_elapsed_s'] == 2
    assert replay.input_stats['missing_files'] == 2


def test_bad_missing_timestamps_and_unknown_events_do_not_guess(tmp_path):
    write_rows(tmp_path / 'runtime-events.jsonl', [
        dict(type='sensor_published', sequence=1, measurement_time_s=0),
        dict(type='sensor_published', sequence=2, measurement_time_s=0, availability_monotonic_s=True),
        dict(type='sensor_published', sequence=3, measurement_time_s=0,
             availability_monotonic_s='invalid', received_monotonic_s=101),
        dict(type='command_started', command_id='c', execution_time_s=-1),
        dict(type='action_rejected', reason='no timestamp'),
        dict(type='ready', epoch_monotonic_s=101),
        dict(type='unknown', completed_monotonic_s=101),
        dict(type=['invalid']),
    ])
    with (tmp_path / 'runtime-events.jsonl').open('ab') as stream:
        stream.write(b'bad\n[]\n{"split":')
    replay = ReplayLedger(tmp_path, ReplayClock(100, 10))
    replay.clock.seek(10)
    replay.poll()
    assert replay.rgb is None and replay.execution_state is None
    assert replay.input_stats['missing_timestamp'] == 5
    assert replay.input_stats['malformed'] == 4
    assert replay.input_stats['unknown'] == 2


def test_bounded_total_bytes_rows_and_oversized_recovery(tmp_path, monkeypatch):
    events = tmp_path / 'runtime-events.jsonl'
    write_rows(events, [dict(type='unknown'), dict(type='unknown')])
    monkeypatch.setattr(playback, 'MAX_JSONL_BYTES', 10)
    with pytest.raises(ValueError, match='byte bound'):
        ReplayLedger(tmp_path, ReplayClock(100, 10))
    monkeypatch.setattr(playback, 'MAX_JSONL_BYTES', 1000)
    monkeypatch.setattr(playback, 'MAX_JSONL_ROWS', 1)
    with pytest.raises(ValueError, match='row bound'):
        ReplayLedger(tmp_path, ReplayClock(100, 10))
    monkeypatch.setattr(playback, 'MAX_JSONL_ROWS', 10)
    monkeypatch.setattr(playback, 'MAX_LINE_BYTES', 80)
    events.write_bytes(b'x' * 200 + b'\n' + b'{"type":"ready","epoch_monotonic_s":100}\n')
    replay = ReplayLedger(tmp_path, ReplayClock(100, 10))
    replay.poll()
    assert replay.input_stats['oversized'] == 1 and replay.epoch == 100


def test_reader_rejects_file_symlink_outside_episode(tmp_path):
    episode = tmp_path / 'episode'
    episode.mkdir()
    external = tmp_path / 'external.jsonl'
    external.write_text('{}\n')
    (episode / 'runtime-events.jsonl').symlink_to(external)
    with pytest.raises(ValueError, match='escaped'):
        ReplayLedger(episode, ReplayClock(100, 10))
