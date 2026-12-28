"""lookahead_stop_v1: every 0.05 s the platform sweeps the committed trajectory over the stopping-distance window
(collision_reaction_s + v / (2 collision_brake_decel_m_s2), at most collision_lookahead_s) and stops the vehicle (whole pose held, command ended) when that makes contact and holding would not.
CPU fixtures: the x = 1.0 m wall of test_collision_runtime (a 0.155 m body touches it at x = 0.845) and synthetic
actor boxes; no Habitat or native backend."""
import itertools
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from activebench.api import AgentAction, MethodInfo
from activebench.common.camera import CameraPose
from activebench.episode import EpisodeSpec
from activebench.realtime_runner import RealtimeEpisodeRunner, run_realtime_episode
from activebench.runner import SegmentPath
from platform_fixture import Clock
from test_collision_runtime import CollisionSim, EndpointTransport, proxy_spec


def lookahead_runner(tmp_path, *, wall=True, lookahead_s=1., reaction_s=None):
    """reaction_s None: T0 equals the cap, so the window is the fixed lookahead_s at every speed (the tests that
    pin stop times); a declared T0 gives the stopping-distance window T0 + v / (2 a)."""
    spec = proxy_spec(tmp_path, wall=wall)
    spec.collision_response, spec.collision_lookahead_s = 'lookahead_stop_v1', lookahead_s
    spec.collision_reaction_s = lookahead_s if reaction_s is None else reaction_s
    clock, sim = Clock(), CollisionSim()
    runner = RealtimeEpisodeRunner(spec, sim, tmp_path / 'manual', clock=clock, sleep=clock.sleep)
    runner._prepare_collision()
    runner.epoch, runner.deadline = clock(), clock() + spec.max_sim_time
    runner.capabilities = {}
    return runner, clock, sim


def start(runner, clock, legs, command_id='c'):
    runner._start_stage(dict(command_id=command_id, valid_until_monotonic_s=runner.deadline, capture_each=False,
                             remaining=legs), clock())


def events(runner, kind):
    return [e for e in runner.events if e['type'] == kind]


def box(x, y, z=(-1., 1.)):
    return dict(id='actor', bounds_start=[[x[0], y[0], z[0]], [x[1], y[1], z[1]]],
                bounds_end=[[x[0], y[0], z[0]], [x[1], y[1], z[1]]])


def moving_box(x, y_of_t, z=(-1., 1.)):
    """Actor whose y-range at time t is y_of_t(t); the box over [left, right] spans both ends."""
    def obstacles(left, right):
        (a0, a1), (b0, b1) = y_of_t(left), y_of_t(right)
        return [dict(id='actor', bounds_start=[[x[0], a0, z[0]], [x[1], a1, z[1]]],
                     bounds_end=[[x[0], b0, z[0]], [x[1], b1, z[1]]])]
    return obstacles


def test_wall_beyond_the_window_does_not_stop_until_it_is_within_it(tmp_path):
    runner, clock, sim = lookahead_runner(tmp_path)
    goal = CameraPose.from_xyz_yaw_pitch([1.5, 0., 0.], yaw=.5)
    start(runner, clock, [(SegmentPath(runner.pose, goal), 3.)])   # 0.5 m/s: contact at x .845, t 1.69 s
    clock.sleep(.6)
    runner._advance(clock())
    assert not events(runner, 'lookahead_stop') and runner.pose.position[0] == pytest.approx(.3)
    clock.sleep(.4)
    runner._advance(clock())
    [stop] = events(runner, 'lookahead_stop')
    assert .69 <= stop['stop_time_s'] <= .7 + 1e-9
    assert stop['time_to_contact_s'] == pytest.approx(1.69 - stop['stop_time_s'], abs=1e-3)
    assert stop['time_to_contact_s'] <= 1. and stop['collision']['kind'] == 'static_occupied'
    held = runner.pose.copy()
    # braked at 2.5 m/s^2 from 0.5 m/s: 0.2 s and 0.05 m past the stop point, then at rest
    assert stop['brake_s'] == pytest.approx(.2, abs=1e-6) and stop['speed_m_s'] == pytest.approx(.5, abs=1e-6)
    assert held.position[0] == pytest.approx(stop['stop_time_s'] * .5 + .05, abs=1e-6)
    assert held.as_list() == pytest.approx(stop['rest_pose'])
    clock.sleep(1.)
    runner._advance(clock())
    # The whole pose is held (rotation stopped too) and the command ended at the stop; no contact ever happened.
    assert runner.pose.as_list() == held.as_list() and runner.active is None
    assert runner._continuation['stop_reason'] == 'lookahead_stop'
    assert runner._collision_outcomes['c']['reason'] == 'lookahead_stop'
    assert not events(runner, 'collision_contact') and not events(runner, 'motion_truncated')


def test_a_shorter_window_stops_later(tmp_path):
    runner, clock, sim = lookahead_runner(tmp_path, lookahead_s=.5)
    start(runner, clock, [(SegmentPath(runner.pose, CameraPose.from_xyz_yaw_pitch([1.5, 0., 0.])), 3.)])
    clock.sleep(2.)
    runner._advance(clock())
    [stop] = events(runner, 'lookahead_stop')
    assert 1.19 <= stop['stop_time_s'] <= 1.2 + 1e-9 and not events(runner, 'collision_contact')


def test_a_clear_route_is_never_stopped(tmp_path):
    runner, clock, sim = lookahead_runner(tmp_path)
    start(runner, clock, [(SegmentPath(runner.pose, CameraPose.from_xyz_yaw_pitch([.6, 0., 0.], yaw=1.)), 2.)])
    clock.sleep(2.5)
    runner._advance(clock())
    assert not events(runner, 'lookahead_stop') and runner.pose.position[0] == pytest.approx(.6)
    assert runner._lookahead_stats['checks'] >= 45          # 20 Hz checks over 2.5 s


def test_later_legs_of_the_same_command_are_checked(tmp_path):
    runner, clock, sim = lookahead_runner(tmp_path)
    side = CameraPose.from_xyz_yaw_pitch([0., .5, 0.])
    ahead = CameraPose.from_xyz_yaw_pitch([1.5, .5, 0.])
    # Leg 2 (1.5 m/s) touches the wall at t = 1 + .845 / 1.5 = 1.563 s: the stop comes during leg 1.
    start(runner, clock, [(SegmentPath(runner.pose, side), 1.), (SegmentPath(side, ahead), 1.)])
    clock.sleep(1.5)
    runner._advance(clock())
    [stop] = events(runner, 'lookahead_stop')
    assert .56 <= stop['stop_time_s'] <= .6 + 1e-9         # first 20 Hz check with the contact in its window
    assert runner.pose.position[0] == 0. and runner.pose.position[1] == pytest.approx(stop['stop_time_s'] * .5 + .05)
    assert not events(runner, 'collision_contact')


def test_an_actor_crossing_the_route_stops_the_vehicle(tmp_path):
    runner, clock, sim = lookahead_runner(tmp_path, wall=False)
    start(runner, clock, [(SegmentPath(runner.pose, CameraPose.from_xyz_yaw_pitch([1.5, 0., 0.])), 3.)])
    # The actor walks along +y through x .55-.75; the vehicle would meet it at t ~1.15 s, holding never does.
    sim.obstacles = moving_box((.55, .75), lambda t: (-1.5 + t, -1.3 + t))
    clock.sleep(2.)
    runner._advance(clock())
    [stop] = events(runner, 'lookahead_stop')
    assert stop['collision']['kind'] == 'dynamic' and stop['collision']['obstacle_id'] == 'actor'
    assert stop['stop_time_s'] < .2 and 0 < stop['time_to_contact_s'] <= stop['dynamic_horizon_s'] == pytest.approx(1.2)
    assert not events(runner, 'collision_contact')


def test_an_actor_walking_into_a_holding_vehicle_does_not_stop_it(tmp_path):
    runner, clock, sim = lookahead_runner(tmp_path, wall=False)
    start(runner, clock, [(SegmentPath(runner.pose, CameraPose.from_xyz_yaw_pitch([.4, 0., 0.])), 4.)])
    # A fast actor comes from behind (-x) along the route: it meets the vehicle whether it holds or not.
    sim.obstacles = lambda left, right: [dict(id='actor',
        bounds_start=[[-1. + 2. * left, -.1, -1.], [-.8 + 2. * left, .1, 1.]],
        bounds_end=[[-1. + 2. * right, -.1, -1.], [-.8 + 2. * right, .1, 1.]])]
    clock.sleep(.3)
    runner._advance(clock())
    assert not events(runner, 'lookahead_stop')
    assert runner._lookahead_stats['unavoidable_dynamic'] >= 1


def test_an_actor_coming_head_on_stops_the_vehicle_even_though_it_would_reach_a_holding_one(tmp_path):
    """Moving and holding both meet the actor within the window, holding later: the stop postpones the contact."""
    runner, clock, sim = lookahead_runner(tmp_path, wall=False)
    start(runner, clock, [(SegmentPath(runner.pose, CameraPose.from_xyz_yaw_pitch([1.5, 0., 0.])), 3.)])
    # the actor, already close, comes -x at 1 m/s from x 0.5-0.7: the moving vehicle would meet it at about 0.23 s, a
    # holding one at about 0.35 s; both inside the window, so the old "holding avoids it" rule would not have stopped
    sim.obstacles = lambda left, right: [dict(id='actor',
        bounds_start=[[.5 - left, -.1, -1.], [.7 - left, .1, 1.]],
        bounds_end=[[.5 - right, -.1, -1.], [.7 - right, .1, 1.]])]
    clock.sleep(1.)
    runner._advance(clock())
    [stop] = events(runner, 'lookahead_stop')
    assert stop['collision']['kind'] == 'dynamic' and runner._lookahead_stats['postponed_dynamic'] >= 1


def test_the_vehicle_may_move_away_from_an_actor_already_touching_it(tmp_path):
    runner, clock, sim = lookahead_runner(tmp_path, wall=False)
    sim.obstacles = lambda left, right: [box((-.3, .05), (-.2, .2))]   # overlaps the body at the origin
    clock.sleep(.2)
    runner._advance(clock())          # contact while hovering (the actor walked in)
    assert events(runner, 'collision_contact')
    start(runner, clock, [(SegmentPath(runner.pose, CameraPose.from_xyz_yaw_pitch([.8, 0., 0.])), 1.6)])
    clock.sleep(1.8)
    runner._advance(clock())
    assert runner.pose.position[0] == pytest.approx(.8)       # neither stopped nor cut at the ongoing contact
    assert not events(runner, 'lookahead_stop') and not events(runner, 'motion_truncated')


def test_rotation_in_place_is_never_stopped(tmp_path):
    runner, clock, sim = lookahead_runner(tmp_path, wall=False)
    turn = CameraPose.from_xyz_yaw_pitch([0., 0., 0.], yaw=1.5)
    start(runner, clock, [(SegmentPath(runner.pose, turn), 1.)])
    sim.obstacles = moving_box((-.2, .2), lambda t: (1. - 2 * t, 1.2 - 2 * t))
    clock.sleep(1.2)
    runner._advance(clock())
    assert not events(runner, 'lookahead_stop') and runner.pose.yaw == pytest.approx(1.5)


def test_a_superseding_command_starts_where_the_moving_vehicle_is(tmp_path):
    runner, clock, sim = lookahead_runner(tmp_path, wall=False)
    start(runner, clock, [(SegmentPath(runner.pose, CameraPose.from_xyz_yaw_pitch([1.5, 0., 0.])), 3.)], 'old')
    runner.streaming = True
    goal = CameraPose.from_xyz_yaw_pitch([.5, .5, 0.])
    envelope = SimpleNamespace(command_id='new', created_monotonic_s=clock(), valid_until_monotonic_s=runner.deadline)
    envelope.to_dict = lambda: dict(command_id='new')
    real_now = runner._now

    def moving_now():          # the old command keeps executing while the new one is prepared
        clock.sleep(.01)
        return real_now()
    with patch('activebench.realtime_runner.action_rejection', return_value=None), \
            patch.object(runner, '_now', moving_now), patch.object(runner, '_feedback', lambda *a, **k: None):
        clock.sleep(.5)
        reason, _ = runner._commit(AgentAction.move_to(goal), envelope, dict(request_id='new', anchor_id='a',
                                   reference_time_s=0., state_ref=None), clock())
    assert reason is None and runner.active['command_id'] == 'new'
    [anchor] = events(runner, 'command_reanchored')
    assert anchor['actual_start'] != anchor['prepared_start']
    first = next(s for s in runner.segments if s.command_id == 'new')
    assert first.path.start.as_list() == anchor['actual_start']   # no teleport back to the prepared start


def test_blocking_method_gets_the_stop_pose_and_the_reason(tmp_path):
    spec = proxy_spec(tmp_path)
    spec.collision_response = 'lookahead_stop_v1'
    clock, sim = Clock(), CollisionSim()
    action = AgentAction.move_to(CameraPose.from_xyz_yaw_pitch([1.5, 0., 0.], yaw=1.2))
    transport = EndpointTransport(clock, itertools.chain([action], itertools.repeat(AgentAction.hover(.2))),
        itertools.repeat(.0), info=MethodInfo('fixture', pose_access='gt'))
    result = run_realtime_episode(spec, transport, tmp_path / 'episode', sim, clock=clock, sleep=clock.sleep)
    assert result['failure'] is None
    feedback = transport.observations[1].action_feedback
    assert feedback['status'] == 'truncated' and feedback['reason'] == 'lookahead_stop'
    assert not {'pose', 'actual_stop', 'obstacle_id', 'kind'} & set(feedback)
    # 1 m/s: stopped once the contact was within v T0 + v^2 / (2 a) = 0.5 m, rests 0.25-0.3 m (v T0) short of it
    assert .845 - .3 - 1e-3 <= transport.observations[1].pose.position[0] < .845 - .25 + 1e-3
    import json
    trace = json.loads((tmp_path / 'episode/runtime-events.json').read_text())['events']
    assert any(e['type'] == 'command_completed' and e.get('reason') == 'lookahead_stop' for e in trace)
    assert not any(e['type'] == 'collision_contact' for e in trace)
    manifest = json.loads((tmp_path / 'episode/manifest.json').read_text())
    stats = manifest['collision_execution']['statistics']['lookahead']
    assert stats['stops'] == 1 and stats['stops_by_kind'] == {'static': 1} and stats['lookahead_s'] == 1.


def test_spec_validation(tmp_path):
    spec = proxy_spec(tmp_path)
    base = dict(spec.__dict__)
    ok = EpisodeSpec(**dict(base, collision_response='lookahead_stop_v1', collision_lookahead_s=.5))
    assert ok.collision_lookahead_s == .5
    with pytest.raises(ValueError, match='requires swept3d_v1'):
        EpisodeSpec(**dict(base, collision_response='lookahead_stop_v1', collision='none', collision_config=None))
    with pytest.raises(ValueError, match=r'\(0, 5\]'):
        EpisodeSpec(**dict(base, collision_response='lookahead_stop_v1', collision_lookahead_s=0.))
    with pytest.raises(ValueError, match='applies to lookahead_stop_v1 only'):
        EpisodeSpec(**dict(base, collision_response='reject_whole_action_v1', collision_lookahead_s=2.))



def test_the_stop_brakes_at_the_declared_deceleration_without_a_velocity_step(tmp_path):
    """Synthetic IMU comes from executed poses: an instant hold would put a velocity step (an acceleration impulse)
    into it; the brake keeps the speed continuous and the deceleration at collision_brake_decel_m_s2."""
    runner, clock, sim = lookahead_runner(tmp_path)
    start(runner, clock, [(SegmentPath(runner.pose, CameraPose.from_xyz_yaw_pitch([1.5, 0., 0.])), 3.)])
    clock.sleep(1.2)
    runner._advance(clock())
    [stop] = events(runner, 'lookahead_stop')
    from activebench.collision_motion import planned_pose
    t0, dt = stop['stop_time_s'], .01
    x = [planned_pose(runner, t0 - .05 + k * dt).position[0] for k in range(int(.4 / dt))]
    v = np.diff(x) / dt
    a = np.diff(v) / dt
    assert v[0] == pytest.approx(.5, abs=1e-6) and v[-1] == pytest.approx(0., abs=1e-6)
    assert np.all(np.diff(v) <= 1e-9) and np.max(np.abs(a)) <= 2.5 + 1e-6
    assert runner.active is None and not events(runner, 'collision_contact')



# ---- review fixes (review-lookahead-platform, 2026-11-08) ----

def test_a_stopped_takeoff_is_not_renewed_during_its_brake(tmp_path):
    """A: a renewal accepted inside the brake rewrote every takeoff segment end (overlap, pose jump, terminal delayed
    to the profile goal). A takeoff stopped by the look-ahead now refuses renewals and keeps its segments."""
    from activebench.realtime_takeoff import TakeoffControlReply
    from test_takeoff_retry import start as takeoff_start, takeoff_runner
    runner, clock = takeoff_runner(tmp_path)
    runner.spec.collision_response = 'lookahead_stop_v1'
    assert takeoff_start(runner, clock, 'r1', 'lift')['type'] == 'takeoff_started'
    clock.sleep(.5)
    runner._advance(clock())
    runner.active.update(truncated=True, stop_reason='lookahead_stop', lookahead_stopped=True)  # as _stop_now leaves it
    ends = [(s.start, s.end) for s in runner.segments]
    runner.takeoff.renewal_rejection = lambda *a, **k: None                   # the anchor checks are not under test
    runner.delivered_anchors['anchor']['record'] = None
    now = clock() - runner.epoch
    request = dict(request_id='r2', anchor_id='anchor', reference_time_s=now, state_ref=None, submitted_monotonic_s=clock(),
                   deadline_monotonic_s=runner.deadline, motion_generation=runner.motion_generation)
    runner.pending = dict(request=request)
    runner._takeoff_event(dict(request_id='r2', request=request, created_monotonic_s=clock(),
                               takeoff_control=TakeoffControlReply.renew('lift', 1).to_dict()))
    [rejected] = [e for e in runner.events if e['type'] == 'takeoff_lease_rejected']
    assert rejected['reason'] == 'takeoff_stopped' and [(s.start, s.end) for s in runner.segments] == ends


def test_superseding_a_braking_command_reports_the_stop_and_checks_the_new_one_at_once(tmp_path):
    """B: the stopped command keeps braking after the stop; a new command in that window used to turn the stop into
    'superseded'. It is reported as command_completed / lookahead_stop, and the new command is checked at its start."""
    runner, clock, sim = lookahead_runner(tmp_path)
    runner.streaming = True
    goal = CameraPose.from_xyz_yaw_pitch([1.5, 0., 0.])
    # 0.8 m/s toward the wall: beyond the 1 s window at the start, stopped in motion at the 0.1 s check, braking 0.32 s
    # (a stop at the first control instant of a start from rest holds instead; contact placement fix, 2026-11-09)
    start(runner, clock, [(SegmentPath(runner.pose, goal), 1.5 / .8)], 'old')
    clock.sleep(.15)
    runner._advance(clock())
    assert events(runner, 'lookahead_stop') and runner.active['command_id'] == 'old'
    assert not events(runner, 'lookahead_stop')[0]['start_from_rest']
    envelope = SimpleNamespace(command_id='new', created_monotonic_s=clock(), valid_until_monotonic_s=runner.deadline)
    envelope.to_dict = lambda: dict(command_id='new')
    with patch('activebench.realtime_runner.action_rejection', return_value=None), \
            patch.object(runner, '_feedback', lambda *a, **k: None):
        reason, _ = runner._commit(AgentAction.move_to(goal), envelope, dict(request_id='new', anchor_id='a',
                                   reference_time_s=0., state_ref=None), clock())
    assert reason is None
    old = [e for e in runner.events if e.get('command_id') == 'old' and e['type'] in ('command_completed', 'command_expired')]
    assert [(e['type'], e.get('reason')) for e in old] == [('command_completed', 'lookahead_stop')]
    clock.sleep(.011)
    runner._advance(clock())
    assert [e['command_id'] for e in events(runner, 'lookahead_stop')] == ['old', 'new']


def test_an_actor_touching_the_vehicle_does_not_hide_a_second_actor_ahead(tmp_path):
    """C: the escape exemption is for the touching actor only."""
    runner, clock, sim = lookahead_runner(tmp_path, wall=False)
    touching = box((-.3, .05), (-.2, .2))
    ahead = moving_box((.55, .75), lambda t: (-1.5 + t, -1.3 + t))   # crosses the route about 1.15 s ahead
    sim.obstacles = lambda left, right: [dict(touching, id='touching')] + [dict(o, id='ahead') for o in ahead(left, right)]
    clock.sleep(.2)
    runner._advance(clock())
    start(runner, clock, [(SegmentPath(runner.pose, CameraPose.from_xyz_yaw_pitch([1.5, 0., 0.])), 3.)])
    clock.sleep(1.)
    runner._advance(clock())
    stops = events(runner, 'lookahead_stop')
    assert stops and stops[0]['collision']['obstacle_id'] == 'ahead'


def test_a_contact_during_the_brake_is_reported_as_the_contact_cut(tmp_path):
    """D: a predicted contact closer than the brake distance: the elapsed sweep cuts the brake and the feedback says
    partial_collision, as the execution outcome does."""
    # a 0.2 s window: the 3 m/s start from rest is not stopped at its first instant (a stop there holds; contact
    # placement fix, 2026-11-09) but in motion at the 0.1 s check, 0.545 m from the contact
    runner, clock, sim = lookahead_runner(tmp_path, lookahead_s=.2)
    start(runner, clock, [(SegmentPath(runner.pose, CameraPose.from_xyz_yaw_pitch([1.5, 0., 0.])), .5)])  # 3 m/s
    clock.sleep(1.5)                                     # the brake from 3 m/s at 2.5 m/s^2 lasts 1.2 s
    runner._advance(clock())
    assert events(runner, 'lookahead_stop') and events(runner, 'motion_truncated')
    assert runner.collider.clearpose(runner.pose.position)
    assert runner._continuation.get('stop_reason') is None
    assert runner._collision_outcomes['c']['reason'] == 'execution_obstructed'



# ---- stopping-distance window (current speed + braking + a fixed reaction time) ----

@pytest.mark.parametrize('speed', [.5, 1.])
def test_the_window_is_the_stopping_distance_at_the_current_speed(tmp_path, speed):
    """Toward the x = 1.0 wall (contact at x 0.845): the stop comes once the contact is within v T0 + v^2 / (2 a)
    (T0 0.3 s, a 2.5 m/s^2), so the vehicle rests about v T0 short of it: 0.15 m at 0.5 m/s, 0.3 m at 1 m/s."""
    runner, clock, sim = lookahead_runner(tmp_path, reaction_s=.3)
    start(runner, clock, [(SegmentPath(runner.pose, CameraPose.from_xyz_yaw_pitch([1.5, 0., 0.])), 1.5 / speed)])
    for _ in range(400):
        clock.sleep(.01)
        runner._advance(clock())
    [stop] = events(runner, 'lookahead_stop')
    window = .3 + speed / (2 * 2.5)
    assert stop['lookahead_s'] == pytest.approx(window, abs=1e-3) and stop['reaction_s'] == .3
    assert stop['max_lookahead_s'] == 1. and stop['speed_m_s'] == pytest.approx(speed, abs=1e-6)
    # the first check (every 0.05 s) whose window reaches the contact
    assert window - .05 - 1e-3 < stop['time_to_contact_s'] <= window + 1e-9
    gap = .845 - runner.pose.position[0]
    assert speed * (.3 - .05) - 1e-3 < gap <= speed * .3 + 1e-3
    assert not events(runner, 'collision_contact') and not events(runner, 'motion_truncated')


def test_a_vehicle_at_rest_checks_the_reaction_time_ahead_and_the_window_grows_with_speed(tmp_path):
    from activebench.collision_motion import stopping_window_s
    runner, clock, sim = lookahead_runner(tmp_path, reaction_s=.3)
    assert stopping_window_s(runner, 0.) == pytest.approx(.3)
    assert stopping_window_s(runner, .5) == pytest.approx(.4)
    assert stopping_window_s(runner, 5.) == pytest.approx(1.)          # capped at collision_lookahead_s
    manifest = runner._collision_setup['response']
    assert 'stopping distance' in manifest and 'v*0.3 + v^2/(2*2.5)' in manifest


def test_the_reaction_time_is_declared_validated_and_loaded(tmp_path):
    base = dict(proxy_spec(tmp_path).__dict__, collision_response='lookahead_stop_v1')
    base.pop('collision_reaction_s')
    assert EpisodeSpec(**base).collision_reaction_s == .3
    for bad in (0., .04, 1.5, True, 'x'):
        with pytest.raises(ValueError, match='collision_reaction_s'):
            EpisodeSpec(**dict(base, collision_reaction_s=bad))
    assert EpisodeSpec(**dict(base, collision_reaction_s=1.)).collision_reaction_s == 1.
    with pytest.raises(ValueError, match='applies to lookahead_stop_v1 only'):
        EpisodeSpec(**dict(base, collision_response='reject_whole_action_v1', collision_reaction_s=.5))



# ---- takeoff_return (seen on mp3d: every fallback stroke started where the last one stopped and rose into the
# same ceiling again) ----

def _return_runner(tmp_path):
    """A 1.0 m tall stroke under a ceiling 0.70 m above the start (a 0.155 m body meets it at 0.545 m), renewed every
    0.5 s until the look-ahead stops it; returns the runner at rest after the stop."""
    from activebench.collision import OCCUPIED, FrozenVoxelCollider
    from activebench.realtime_takeoff import TakeoffControlReply
    from test_takeoff_retry import takeoff_runner
    runner, clock = takeoff_runner(tmp_path, takeoff_retry_v1=2)
    runner.spec.collision_response = 'lookahead_stop_v1'
    runner.spec.motion.speed = 1.
    states = np.full((80, 80, 80), 1, np.uint8)
    states[:, 34, :] = OCCUPIED
    runner.collider = FrozenVoxelCollider(states, [-1., -1., -1.], .05)

    def control(request_id, reply):
        now, generation = clock() - runner.epoch, runner.motion_generation
        runner.delivered_anchors['anchor'] = dict(
            anchor=SimpleNamespace(measurement_time_s=now, motion_generation=generation), sequence=0,
            record=dict(packet=SimpleNamespace(sequence=len(runner.events))))
        request = dict(request_id=request_id, anchor_id='anchor', reference_time_s=now, state_ref=None,
                       submitted_monotonic_s=clock(), deadline_monotonic_s=runner.deadline, motion_generation=generation)
        runner.pending = dict(request=request)
        runner._takeoff_event(dict(request_id=request_id, request=request, created_monotonic_s=clock(),
                                   takeoff_control=reply.to_dict()))
        return runner.events[-1]

    control('r1', TakeoffControlReply.start('lift', 'vertical_cycle_100_040_4s_cw_v1'))
    runner.takeoff.renewal_rejection = lambda *a, **k: None
    for k in range(1500):
        clock.sleep(.01)
        runner._advance(clock())
        if runner.active is None:
            break
        if k % 50 == 0 and not runner.active.get('stop_reason'):
            control('renew%d' % k, TakeoffControlReply.renew('lift', k // 50 + 1))
    assert events(runner, 'lookahead_stop') and runner.takeoff.status == 'truncated' and runner.active is None
    return runner, clock, control


def test_a_stopped_takeoff_returns_to_the_origin_height_then_the_fallback_starts_there(tmp_path):
    from activebench.realtime_takeoff import TakeoffControlReply
    runner, clock, control = _return_runner(tmp_path)
    stopped = runner.pose.copy()
    assert .3 < stopped.position[1] < .545
    control('back', TakeoffControlReply.return_to_origin('lift'))
    [started] = events(runner, 'takeoff_return_started')
    delta = -stopped.position[1]
    assert started['height_change_m'] == pytest.approx(delta) and started['takeoff_starts'] == 1
    duration = started['profile_parameters']['duration_s']
    assert duration == pytest.approx(max(1., 4. * np.sqrt(-delta), 1.875 * -delta / 1.))
    assert started['profile_parameters']['peak_vertical_acceleration_m_s2'] <= 10 * np.sqrt(3) / 3 / 16 + 1e-9
    assert [f['event'] for f in runner.feedback if f['request_id'] == 'back'] == ['command_accepted', 'command_started']
    heights = []
    for _ in range(int(duration / .01) + 50):
        clock.sleep(.01)
        runner._advance(clock())
        heights.append(runner.pose.position[1])
        pose = runner.pose
        assert pose.position[[0, 2]] == pytest.approx(stopped.position[[0, 2]]) and pose.yaw == pytest.approx(stopped.yaw)
    assert all(b <= a + 1e-12 for a, b in zip(heights, heights[1:]))           # one monotone descent
    assert runner.pose.position[1] == pytest.approx(0., abs=1e-9) and runner.active is None
    assert events(runner, 'waypoint_reached')[-1]['command_id'] == 'takeoff-return-lift'
    assert runner.takeoff_starts == 1 and not events(runner, 'collision_contact')
    # once per takeoff; the fallback (a takeoff_retry_v1 start) begins at the origin height
    assert control('again', TakeoffControlReply.return_to_origin('lift'))['reason'] == 'takeoff_return_already_used'
    fallback = control('r2', TakeoffControlReply.start('lift2', 'vertical_cycle_040_020_000_4s_cw_v1'))
    fallback = [e for e in runner.events if e['type'] == 'takeoff_started'][-1]
    assert fallback['trajectory_id'] == 'lift2' and fallback['operational_start_pose'][1] == pytest.approx(0., abs=1e-9)


def test_takeoff_return_is_refused_while_moving_for_another_takeoff_and_at_the_origin(tmp_path):
    from activebench.realtime_takeoff import TakeoffControlReply
    runner, clock, control = _return_runner(tmp_path)
    assert control('x', TakeoffControlReply.return_to_origin('other'))['reason'] == 'trajectory_identity_mismatch'
    control('back', TakeoffControlReply.return_to_origin('lift'))
    assert events(runner, 'takeoff_return_started')
    clock.sleep(.2)
    runner._advance(clock())
    runner._takeoff_returns.clear()                                      # (only the moving check is under test here)
    assert control('busy', TakeoffControlReply.return_to_origin('lift'))['reason'] == 'takeoff_return_while_moving'
    for _ in range(600):
        clock.sleep(.01)
        runner._advance(clock())
    runner._takeoff_returns.clear()
    assert control('home', TakeoffControlReply.return_to_origin('lift'))['reason'] == 'takeoff_return_at_origin'
    rejected = [f for f in runner.feedback if f['event'] == 'command_rejected']
    assert [f['reason'] for f in rejected] == ['trajectory_identity_mismatch', 'takeoff_return_while_moving',
                                               'takeoff_return_at_origin']


def test_takeoff_return_reply_and_profile_contracts():
    from activebench.realtime_takeoff import TakeoffControlReply, TakeoffReturnProfile
    pytest.importorskip('raum.ports.realtime_takeoff')   # parity with the method's port; absent from the release
    from raum.ports.realtime_takeoff import TakeoffControlReply as PortReply
    for cls in (TakeoffControlReply, PortReply):
        reply = cls.return_to_origin('lift')
        assert reply.to_dict() == dict(kind='takeoff_return', trajectory_id='lift')
        assert cls.from_dict(reply.to_dict()) == reply
        with pytest.raises(ValueError, match='fields do not match'):
            cls('takeoff_return', 'lift', profile='vertical_cycle_100_040_4s_cw_v1')
    profile = TakeoffReturnProfile.for_delta(-.9, .5)
    assert profile.duration_s == pytest.approx(4. * np.sqrt(.9))
    for t, height, velocity in ((0., 0., 0.), (profile.duration_s, -.9, 0.)):
        state = profile.state(t)
        assert state['height_m'] == pytest.approx(height) and state['vertical_velocity_m_s'] == pytest.approx(velocity)
        assert state['yaw_rad'] == 0.
    assert profile.peak_vertical_speed <= .5 and TakeoffReturnProfile.for_delta(.05, .5).duration_s == 1.
    assert TakeoffReturnProfile.for_delta(-2., .5).duration_s == pytest.approx(1.875 * 2. / .5)   # speed-limited



# ---- second review (verify-lookahead-fixes, 2026-11-08) ----

@pytest.mark.parametrize('drift', [5e-9, -5e-9, 2e-8])
def test_an_in_place_turn_with_nanometre_rounding_is_never_stopped(tmp_path, drift):
    """Camera-frame turn waypoints carry nanometres of rounding; toward an approaching actor that made the committed
    contact a few ns earlier than holding's and stopped the turn. A turn is not motion (LOOKAHEAD_MOVING_M)."""
    runner, clock, sim = lookahead_runner(tmp_path, wall=False)
    sim.obstacles = moving_box((-.1, .1), lambda t: (-1.5 + t, -1.3 + t))     # reaches the body at about 1.15 s
    goal = CameraPose.from_xyz_yaw_pitch([0., drift, 0.], yaw=1.)
    start(runner, clock, [(SegmentPath(runner.pose, goal), 2.)])
    for _ in range(100):
        clock.sleep(.01)
        runner._advance(clock())
    assert not events(runner, 'lookahead_stop') and runner.pose.yaw == pytest.approx(.5, abs=.02)


def test_two_touching_actors_are_both_exempt_and_each_counted_once(tmp_path):
    runner, clock, sim = lookahead_runner(tmp_path, wall=False)
    sim.obstacles = lambda left, right: [dict(box((.1, .3), (-.2, .2), (-.2, .2)), id='a'),
                                         dict(box((-.3, -.1), (-.2, .2), (-.2, .2)), id='b')]
    clock.sleep(.1)
    runner._advance(clock())
    start(runner, clock, [(SegmentPath(runner.pose, CameraPose.from_xyz_yaw_pitch([0., 0., 1.5])), 3.)])   # away
    for _ in range(200):
        clock.sleep(.01)
        runner._advance(clock())
    assert runner.pose.position[2] > .9 and not events(runner, 'motion_truncated')
    onsets = events(runner, 'collision_contact')
    assert sorted(e['collision']['obstacle_id'] for e in onsets) == ['a', 'b']


def test_the_takeoff_stop_flag_survives_a_contact_cut_in_the_brake(tmp_path):
    """A contact during a stopped takeoff's brake pops stop_reason (it is reported as the contact cut); the renewal
    guard keys on lookahead_stopped, which stays."""
    from activebench.collision_motion import _truncate
    runner, clock, sim = lookahead_runner(tmp_path, lookahead_s=.5)   # stopped in motion at 0.1 s, braking 0.6 s
    start(runner, clock, [(SegmentPath(runner.pose, CameraPose.from_xyz_yaw_pitch([1.5, 0., 0.])), 1.)], 'c')
    clock.sleep(.15)
    runner._advance(clock())
    assert runner.active['lookahead_stopped'] and runner.active['stop_reason'] == 'lookahead_stop'
    brake = runner.segments[-1]
    _truncate(runner, brake, brake.start, brake.end, dict(kind='dynamic', obstacle_id='x', fraction=.5,
                                                          blocked=True), clock() - runner.epoch)
    assert 'stop_reason' not in runner.active and runner.active['lookahead_stopped']
    runner.takeoff = SimpleNamespace(command_id='c')
    assert runner._takeoff_lookahead_stopped(runner.takeoff)



# ---- contingency rule (mp3d d3 run 05: stops at the stopping distance, then the same actor walked into the stopped
# vehicle 0.3-0.7 s later) ----

def test_a_wide_actor_crossing_ahead_is_avoided_by_resting_outside_its_path(tmp_path):
    """0.5 m/s along +x; a 0.5 m wide actor (x 0.5-1.0) crosses the route along +y, reaching it at 1.145 s. Stopping
    at the stopping distance of the first contact would rest at x 0.425, inside the actor's path, and be hit at
    1.145 s. The contingency track (continue 0.3 s, brake, hold) meets the actor from t ~0.3 s on, while braking now
    rests outside: the vehicle stops then and is never touched."""
    runner, clock, sim = lookahead_runner(tmp_path, wall=False, reaction_s=.3)
    sim.obstacles = moving_box((.5, 1.), lambda t: (-1.5 + t, -1.3 + t))
    start(runner, clock, [(SegmentPath(runner.pose, CameraPose.from_xyz_yaw_pitch([1.5, 0., 0.])), 3.)])
    for _ in range(250):
        clock.sleep(.01)
        runner._advance(clock())
    [stop] = events(runner, 'lookahead_stop')
    assert stop['collision']['kind'] == 'dynamic' and .25 <= stop['stop_time_s'] <= .4
    assert stop['dynamic_horizon_s'] == pytest.approx(1.) and stop['speed_after_reaction_m_s'] == pytest.approx(.5)
    assert runner.pose.position[0] + .155 < .5 and not events(runner, 'collision_contact')


def test_braking_positions_follow_the_committed_path_to_rest_then_hold(tmp_path):
    from activebench.collision_motion import _brake_position
    runner, clock, sim = lookahead_runner(tmp_path, wall=False, reaction_s=.3)
    start(runner, clock, [(SegmentPath(runner.pose, CameraPose.from_xyz_yaw_pitch([1.5, 0., 0.])), 3.)])   # 0.5 m/s
    base = clock() - runner.epoch
    # from 0.5 m/s at 2.5 m/s^2: 0.2 s and 0.05 m to rest, then held
    assert _brake_position(runner, base, .5, base + .1)[0] == pytest.approx(.0375, abs=1e-6)
    assert _brake_position(runner, base, .5, base + .2)[0] == pytest.approx(.05, abs=1e-6)
    assert _brake_position(runner, base, .5, base + .9)[0] == pytest.approx(.05, abs=1e-6)
    assert _brake_position(runner, base, 0., base + .9)[0] == pytest.approx(0., abs=1e-9)
