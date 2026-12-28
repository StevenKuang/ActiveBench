"""Declared embodiment dynamics (motion.dynamics, jerk_limited_bspline_v2) in the realtime runner: tau at every
run-time change of commanded motion, blended corners on the executed path, G2 joins or brake-then-start on a
supersession, stops within the limits, the look-ahead brake along the executed path and the hidden stop reason.
CPU fixtures: the x = 1.0 m wall of test_collision_runtime (a 0.155 m body touches it at x = 0.845)."""
import itertools
import json
import math
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from activebench.api import AgentAction, MethodInfo
from activebench.common.camera import CameraPose
from activebench.collision_motion import planned_pose
from activebench.episode import EpisodeSpec
from activebench.motion_dynamics import MotionDynamics, audit_segments, stop_time_distance
from activebench.realtime_protocol import embodiment_limits, validate_embodiment
from activebench.realtime_runner import RealtimeEpisodeRunner, run_realtime_episode
from activebench.runner import SegmentPath
from platform_fixture import Clock
from test_collision_runtime import CollisionSim, EndpointTransport, proxy_spec

P = CameraPose.from_xyz_yaw_pitch
DYN = MotionDynamics()
TAU = DYN.tau
STOP_S, STOP_M, _ = stop_time_distance(.5, DYN.A, DYN.J)          # 0.447 s, 0.1118 m from 0.5 m/s


def dyn_spec(tmp_path, *, wall=False, lookahead=True):
    spec = proxy_spec(tmp_path, wall=wall)
    spec.max_sim_time = 30.
    spec.motion.speed = .5
    spec.motion_dynamics = DYN
    if lookahead:
        spec.collision_response, spec.collision_lookahead_s = 'lookahead_stop_v1', 1.
        spec.collision_reaction_s, spec.collision_brake_decel_m_s2 = .3, DYN.A
    return spec


def dyn_runner(tmp_path, **kwargs):
    spec = dyn_spec(tmp_path, **kwargs)
    clock, sim = Clock(), CollisionSim()
    runner = RealtimeEpisodeRunner(spec, sim, tmp_path / 'manual', clock=clock, sleep=clock.sleep)
    runner._prepare_collision()
    runner.epoch, runner.deadline = clock(), clock() + spec.max_sim_time
    runner.capabilities = {}
    return runner, clock, sim


def start(runner, clock, legs, command_id='c', *, ttl=None, capture_each=False, stationary=.05):
    runner._start_stage(dict(command_id=command_id, capture_each=capture_each, remaining=legs,
                             valid_until_monotonic_s=runner.deadline if ttl is None else clock() + ttl,
                             stationary_duration=stationary), clock())


def advance(runner, clock, seconds, dt=.01):
    rows = []
    for _ in range(int(round(seconds / dt))):
        clock.sleep(dt)
        runner._advance(clock())
        rows.append((runner.elapsed, runner.pose.copy()))
    return rows


def events(runner, kind):
    return [e for e in runner.events if e['type'] == kind]


def fd(rows):
    t = np.array([r[0] for r in rows])
    x = np.array([r[1].position for r in rows])
    v = np.diff(x, axis=0) / np.diff(t)[:, None]
    a = np.diff(v, axis=0) / np.diff(t)[1:, None]
    return t, x, v, a


def clean_audit(runner):
    audit = audit_segments(runner.segments, runner.dynamics, runner.spec.motion, runner.elapsed)
    assert audit['violations'] == [], audit['violations']
    return audit


def test_a_start_from_rest_waits_tau_then_ends_at_rest_on_the_target(tmp_path):
    runner, clock, sim = dyn_runner(tmp_path)
    goal = P([1., 0., 0.], yaw=.5)
    start(runner, clock, [(SegmentPath(runner.pose, goal), 2.)])
    rows = advance(runner, clock, .1)
    # tau: the old (rest) motion continues
    assert all(r[1].as_list() == P([0., 0., 0.]).as_list() for r in rows if r[0] < TAU - 1e-9)
    assert np.abs(rows[-1][1].position).max() <= 1e-15
    rows += advance(runner, clock, 3.)
    assert runner.pose.as_list() == goal.as_list() and runner.active is None
    _, _, v, a = fd(rows)
    assert np.linalg.norm(v, axis=1).max() <= .5 + 1e-6 and np.linalg.norm(a, axis=1).max() <= DYN.A
    [info] = events(runner, 'command_dynamics')
    # v2: the 0.5 rad of yaw turns on its own axis within the translation's own 1 m from rest (2.447 s); v1 coupled the
    # speed ramps to the yaw acceleration (A_q = 30 deg/s^2 / 0.5 rad/m: 2.682 s)
    assert info['handover'] == 'rest' and info['rotation_sync_stretch_s'] == 0.
    assert info['executed_s'] == pytest.approx(TAU + 2. + STOP_S, abs=1e-6)
    clean_audit(runner)


def test_a_blended_corner_stays_within_the_declared_deviation_and_limits(tmp_path):
    runner, clock, sim = dyn_runner(tmp_path)
    a, b = runner.pose.copy(), P([1., 0., 0.])
    c = P([1. + math.cos(math.radians(45)), 0., math.sin(math.radians(45))], yaw=.4)
    start(runner, clock, [(SegmentPath(a, b), 2.), (SegmentPath(b, c), 2.)])
    rows = advance(runner, clock, 6.)
    [info] = events(runner, 'command_dynamics')
    assert info['blended_vertices'] == 1 and info['rest_vertices'] == 0
    assert 0. < info['max_deviation_m'] <= DYN.e_max + 1e-9
    x = np.array([r[1].position for r in rows])

    def distance(p):
        legs = [(np.zeros(3), b.position), (b.position, c.position)]
        return min(np.linalg.norm(p - (s + np.clip((p - s) @ (e - s) / ((e - s) @ (e - s)), 0, 1) * (e - s)))
                   for s, e in legs)
    assert max(distance(p) for p in x) <= DYN.e_max + 1e-9
    assert min(np.linalg.norm(p - b.position) for p in x) > .01          # the corner is cut (not visited)
    assert runner.pose.as_list() == c.as_list()
    # faster than resting at the vertex (v0): 2 x 2.447 s
    assert info['executed_s'] - TAU < 2 * 2.447
    clean_audit(runner)


def test_a_corner_sharper_than_the_declared_deflection_rests_at_the_vertex(tmp_path):
    runner, clock, sim = dyn_runner(tmp_path)
    a, b, c = runner.pose.copy(), P([.8, 0., 0.]), P([.8, 0., .8])
    start(runner, clock, [(SegmentPath(a, b), 1.6), (SegmentPath(b, c), 1.6)])
    rows = advance(runner, clock, 6.)
    [info] = events(runner, 'command_dynamics')
    assert info['rest_vertices'] == 1 and info['blended_vertices'] == 0
    # the first executed run after the tau carry (a dwell at the start pose)
    first = [s for s in runner.segments if s.command_id == 'c' and not isinstance(s.path, SegmentPath)][0]
    assert first.path.target.as_list() == b.as_list()                                  # exact geometry, rest at b
    assert min(np.linalg.norm(r[1].position - b.position) for r in rows) <= 1e-5
    clean_audit(runner)


def test_a_collinear_supersession_continues_in_motion(tmp_path):
    runner, clock, sim = dyn_runner(tmp_path)
    start(runner, clock, [(SegmentPath(runner.pose, P([1., 0., 0.])), 2.)], 'old')
    rows = advance(runner, clock, 1.)
    start(runner, clock, [(SegmentPath(runner.pose, P([2., 0., 0.])), 2.)], 'new')
    info = events(runner, 'command_dynamics')[-1]
    assert info['handover'] == 'join'
    rows += advance(runner, clock, 4.)
    t, x, v, a = fd(rows)
    moving = (t[1:] > .7) & (t[1:] < 3.)
    assert np.all(np.linalg.norm(v, axis=1)[moving] > .4)                  # never braked to rest
    assert runner.pose.position[0] == pytest.approx(2.)
    clean_audit(runner)


def test_a_small_deflection_supersession_joins_in_g2(tmp_path):
    runner, clock, sim = dyn_runner(tmp_path)
    start(runner, clock, [(SegmentPath(runner.pose, P([3., 0., 0.])), 6.)], 'old')
    advance(runner, clock, 1.5)
    # the vehicle is at x 0.638 at the handover (1.6 s, 0.5 m/s); the new leg deflects 10 deg, no rotation
    x_h = .1118 + .5 * (1.6 - TAU - STOP_S)
    target = P([x_h + math.cos(math.radians(10)), 0., math.sin(math.radians(10))])
    start(runner, clock, [(SegmentPath(runner.pose, target), 2.)], 'new')
    info = events(runner, 'command_dynamics')[-1]
    assert info['handover'] == 'join' and info['join_deflection_deg'] == pytest.approx(10., abs=1.)
    assert info['join_max_deviation_m'] > 0.
    [first] = [s for s in runner.segments if s.command_id == 'new'][:1]
    old = [s for s in runner.segments if s.command_id == 'old'][-1]
    assert first.start == pytest.approx(old.end) == pytest.approx(1.5 + TAU)
    ka = old.path.kinematics_t(old.end - old.start)
    kb = first.path.kinematics_t(0.)
    assert np.linalg.norm(ka['velocity'] - kb['velocity']) <= 1e-9
    assert np.linalg.norm(ka['acceleration'] - kb['acceleration']) <= 1e-9
    advance(runner, clock, 4.)
    assert runner.pose.as_list() == target.as_list()
    clean_audit(runner)


def executed_speeds(runner, dt=1e-3):
    from activebench.realtime_runner import _pose_on_segments
    t = np.arange(0., runner.elapsed, dt)
    x = np.array([_pose_on_segments(runner.segments, runner._initial_pose, s).position for s in t])
    return t[1:], np.linalg.norm(np.diff(x, axis=0), axis=1) / dt


@pytest.mark.parametrize('deg,t_sup', [(2., .25), (5., .3), (8., .2), (10., .3)])
def test_a_supersession_during_the_start_up_ramp_never_exceeds_the_declared_speed(tmp_path, deg, t_sup):
    """Review fix 3: these supersessions used to join from the accelerating state and fly at 0.57-0.65 m/s."""
    runner, clock, sim = dyn_runner(tmp_path, lookahead=False)
    start(runner, clock, [(SegmentPath(runner.pose, P([3., 0., 0.])), 6.)], 'old')
    advance(runner, clock, t_sup)
    r = math.radians(deg)
    target = P(list(runner.pose.position + np.array([math.cos(r), 0., math.sin(r)])))
    start(runner, clock, [(SegmentPath(runner.pose, target), 2.)], 'new')
    advance(runner, clock, 4.)
    _, speed = executed_speeds(runner)
    assert speed.max() <= runner.spec.motion.speed * (1. + 2e-3), speed.max()
    assert runner.pose.as_list() == target.as_list()
    clean_audit(runner)


@pytest.mark.parametrize('length', [.4, .6])
def test_a_join_onto_a_short_leg_ends_on_the_target_without_a_pose_jump(tmp_path, length):
    """Review fix 2: a 0.4 / 0.6 m leg (0.35 / 0.55 m from the handover) joined at cruise used to end about 1 cm off
    its target and snap to it in one tick (a finite-difference speed of several m/s) with a clean audit."""
    runner, clock, sim = dyn_runner(tmp_path, lookahead=False)
    start(runner, clock, [(SegmentPath(runner.pose, P([3., 0., 0.])), 6.)], 'old')
    advance(runner, clock, 1.5)
    r = math.radians(1.)
    target = P(list(runner.pose.position + length * np.array([math.cos(r), 0., math.sin(r)])))
    start(runner, clock, [(SegmentPath(runner.pose, target), 2. * length)], 'new')
    assert events(runner, 'command_dynamics')[-1]['handover'] == 'join'
    advance(runner, clock, 3.)
    _, speed = executed_speeds(runner)
    assert speed.max() <= runner.spec.motion.speed * (1. + 2e-3), speed.max()
    assert runner.pose.as_list() == target.as_list()
    audit = clean_audit(runner)
    assert 0. < audit['maxima']['join_deviation_m'] <= length * math.sin(r) / 4.


def test_a_sharp_supersession_brakes_along_the_old_path_then_starts(tmp_path):
    runner, clock, sim = dyn_runner(tmp_path)
    start(runner, clock, [(SegmentPath(runner.pose, P([3., 0., 0.])), 6.)], 'old')
    advance(runner, clock, 1.5)
    x0 = runner.pose.position[0]
    target = P([x0, 0., 1.])
    start(runner, clock, [(SegmentPath(runner.pose, target), 2.)], 'new')
    info = events(runner, 'command_dynamics')[-1]
    assert info['handover'] == 'brake_then_start'
    rows = advance(runner, clock, 4.)
    overshoot = max(r[1].position[0] for r in rows) - x0
    assert overshoot == pytest.approx(.5 * TAU + STOP_M, abs=1e-6)        # v tau + the jerk-limited stop
    _, _, v, _ = fd(rows)
    assert np.abs(np.diff(np.linalg.norm(v, axis=1))).max() < .05          # no velocity step
    assert runner.pose.as_list() == target.as_list()
    clean_audit(runner)


def test_hover_while_moving_decelerates_within_the_limits(tmp_path):
    runner, clock, sim = dyn_runner(tmp_path)
    start(runner, clock, [(SegmentPath(runner.pose, P([3., 0., 0.])), 6.)])
    advance(runner, clock, 1.5)
    x0 = runner.pose.position[0]
    start(runner, clock, [], 'hover', stationary=.2)
    info = events(runner, 'command_dynamics')[-1]
    assert info['handover'] == 'hover' and info['rest_s'] - 1.5 == pytest.approx(TAU + STOP_S, abs=1e-9)
    advance(runner, clock, 1.)
    assert runner.pose.position[0] - x0 == pytest.approx(.5 * TAU + STOP_M, abs=1e-9)
    assert runner._dyn_stats['hover_brakes'] == 1
    clean_audit(runner)


def test_ttl_expiry_continues_tau_then_stops_and_expires_at_rest(tmp_path):
    runner, clock, sim = dyn_runner(tmp_path)
    start(runner, clock, [(SegmentPath(runner.pose, P([3., 0., 0.])), 6.)], ttl=1.5)
    assert runner.active['end_monotonic_s'] - runner.epoch == pytest.approx(1.5 + TAU + STOP_S, abs=1e-9)
    advance(runner, clock, 3.)
    [expired] = events(runner, 'command_expired')
    assert expired['reason'] == 'action_ttl'
    assert expired['boundary_time_s'] == pytest.approx(1.5 + TAU + STOP_S, abs=1e-9)
    assert runner._dyn_stats['expiry_stops'] == 1
    clean_audit(runner)


def test_capture_each_rests_at_every_waypoint(tmp_path):
    runner, clock, sim = dyn_runner(tmp_path)
    a, b, c = runner.pose.copy(), P([.5, 0., 0.]), P([1., 0., .2])
    start(runner, clock, [(SegmentPath(a, b), 1.), (SegmentPath(b, c), 1.2)], capture_each=True)
    assert len(runner.active['remaining']) == 1
    advance(runner, clock, 2.5)
    assert runner.pose.as_list() == b.as_list() and runner._continuation is not None
    # resume: tau again from rest
    runner._continuation = None
    command = dict(command_id='c', capture_each=True, remaining=[(SegmentPath(b, c), 1.2)],
                   valid_until_monotonic_s=runner.deadline, stationary_duration=.05)
    runner._start_stage(command, clock())
    resumed = events(runner, 'command_dynamics')[-1]
    assert resumed['handover'] == 'rest' and resumed['motion_start_s'] == pytest.approx(runner.elapsed + TAU)
    advance(runner, clock, 3.)
    assert runner.pose.as_list() == c.as_list()
    clean_audit(runner)


def test_rotation_in_place_ramps_and_scan_run_takes_eight_seconds(tmp_path):
    from activebench.motion_execution import begin_profile
    from activebench.realtime_scan import ScanPath
    runner, clock, sim = dyn_runner(tmp_path)
    turn = P([0., 0., 0.], yaw=math.pi / 2)
    start(runner, clock, [(SegmentPath(runner.pose, turn), 1.5)])
    [info] = events(runner, 'command_dynamics')
    assert info['executed_s'] == pytest.approx(TAU + 2 * math.sqrt((math.pi / 2) / DYN.yaw_acceleration), abs=1e-6)
    advance(runner, clock, 4.)
    assert runner.pose.yaw == pytest.approx(math.pi / 2, abs=1e-12)
    planned = begin_profile(runner, 'scan', lambda pose: (ScanPath(pose, 2 * math.pi), 'rotation'), 6.,
                            runner.elapsed + 100.)
    assert planned['goal_s'] - planned['start_s'] == pytest.approx(8., abs=1e-9)
    clean_audit(runner)


def test_a_scan_lease_end_stops_the_rotation_after_tau(tmp_path):
    from activebench.motion_execution import apply_lease, begin_profile
    from activebench.realtime_scan import ScanPath
    runner, clock, sim = dyn_runner(tmp_path)
    planned = begin_profile(runner, 'scan', lambda pose: (ScanPath(pose, 2 * math.pi), 'rotation'), 6., 2.)
    # cruise at 60 deg/s from 2.1 s on: the stop takes 2 s and 60 deg
    assert planned['end_s'] == pytest.approx(2. + TAU + 2., abs=1e-9)
    before = [(s.start, s.end) for s in runner.segments]
    assert before[0] == (0., pytest.approx(TAU))           # the tau carry: a dwell at the start pose
    renewed = apply_lease(runner, 'scan', 4.)              # renewal before the old lease end: only the future changes
    assert renewed == pytest.approx(4. + TAU + 2., abs=1e-9)
    assert [(s.start, s.end) for s in runner.segments][:2] == [before[0], (before[1][0], 4. + TAU)]
    advance(runner, clock, 7.)
    # cut at 4.1 s: 2 s ramp (60 deg) + 2 s cruise (120 deg), then the 2 s stop (60 deg)
    assert runner.pose.yaw == pytest.approx(math.radians(240.), abs=1e-9)
    clean_audit(runner)


def test_every_catalog_takeoff_profile_is_admitted_and_a_lease_stop_is_within_the_limits(tmp_path):
    from activebench.motion_dynamics import profile_rejection
    from activebench.motion_execution import begin_profile
    from activebench.realtime_takeoff import ALL_PROFILE_IDS, TakeoffPath, get_profile
    for name in ALL_PROFILE_IDS:
        assert profile_rejection(get_profile(name), DYN) is None, name
    strict = MotionDynamics(max_yaw_acceleration_deg_s2=10.)
    assert profile_rejection(get_profile('takeoff_020m_4s_cw_v1'), strict) == 'takeoff_dynamics_incompatible'
    runner, clock, sim = dyn_runner(tmp_path, lookahead=False)
    planned = begin_profile(runner, 'takeoff', lambda pose: (TakeoffPath(pose, 'vertical_cycle_100_040_4s_cw_v1'),
                                                             'profile'), get_profile('vertical_cycle_100_040_4s_cw_v1').duration_s, 3.)
    assert planned['start_s'] == pytest.approx(TAU)
    assert planned['end_s'] > 3. + TAU and runner._dyn_stats['profile_stops'] == 1   # cut mid-lift, profile stop
    advance(runner, clock, planned['end_s'] + .5)
    clean_audit(runner)


def test_imu_specific_force_is_bounded_on_a_flight_with_turns_and_supersessions(tmp_path):
    runner, clock, sim = dyn_runner(tmp_path)
    rows = []
    start(runner, clock, [(SegmentPath(runner.pose, P([1., 0., 0.])), 2.), (SegmentPath(P([1., 0., 0.]), P([1.6, 0., .5], yaw=1.)), 2.)])
    rows += advance(runner, clock, 1.3)
    start(runner, clock, [(SegmentPath(runner.pose, P([1.2, 0., -.6], yaw=-.5)), 3.)], 'b')
    rows += advance(runner, clock, 1.)
    start(runner, clock, [], 'h', stationary=.3)
    rows += advance(runner, clock, 1.5)
    start(runner, clock, [(SegmentPath(runner.pose, P([0., 0., 0.], yaw=2.)), 3.)], 'c')
    rows += advance(runner, clock, 6.)
    _, _, v, a = fd(rows)
    assert np.linalg.norm(a, axis=1).max() <= DYN.A + 1e-6
    assert np.linalg.norm(np.diff(a, axis=0), axis=1).max() <= DYN.J * .01 + 1e-6      # consecutive 100 Hz samples
    yaw = np.unwrap([r[1].yaw for r in rows])
    assert np.abs(np.diff(yaw) / .01).max() <= math.pi / 3 + 1e-6
    clean_audit(runner)


def test_the_lookahead_brake_waits_tau_then_stops_jerk_limited_short_of_the_wall(tmp_path):
    runner, clock, sim = dyn_runner(tmp_path, wall=True)
    start(runner, clock, [(SegmentPath(runner.pose, P([1.5, 0., 0.])), 3.)])
    rows = advance(runner, clock, 3.)
    [stop] = events(runner, 'lookahead_stop')
    # stopped once the contact (x .845) came within d(v) = v T0 + v sqrt(v / J) = 0.262 m at 0.5 m/s
    x_stop = planned_pose(runner, stop['stop_time_s']).position[0]
    assert .845 - (.5 * .3 + STOP_M) - 1e-6 <= x_stop <= .845 - (.5 * .3 + STOP_M) + .5 * .05 + 1e-6
    assert stop['onset_delay_s'] == TAU and stop['brake_s'] == pytest.approx(STOP_S, abs=1e-9)
    assert stop['brake_distance_m'] == pytest.approx(STOP_M, abs=1e-9)
    assert stop['peak_decel_m_s2'] <= DYN.A and stop['profile'] == 'jerk_limited_piecewise_v1'
    assert stop['lookahead_s'] == pytest.approx(.3 + STOP_M / .5)
    assert runner.pose.position[0] == pytest.approx(x_stop + .5 * TAU + STOP_M, abs=1e-9)
    assert not events(runner, 'collision_contact') and not events(runner, 'motion_truncated')
    assert runner._collision_outcomes['c']['reason'] == 'lookahead_stop'
    clean_audit(runner)


def test_streaming_methods_never_receive_the_lookahead_stop_reason(tmp_path):
    runner, clock, sim = dyn_runner(tmp_path, wall=True)
    runner.streaming = True
    sent = []
    runner.command_sources['c'] = dict(request_id='r', anchor_id='a', reference_time_s=0., state_ref=None)
    runner._feedback = lambda event, request, **extra: sent.append(dict(extra, event=event))
    start(runner, clock, [(SegmentPath(runner.pose, P([1.5, 0., 0.])), 3.)])
    advance(runner, clock, 3.)
    assert events(runner, 'lookahead_stop')
    runner._resume_after_capture()
    [done] = [e for e in sent if e['event'] == 'command_completed']
    assert done['reason'] is None
    [completed] = events(runner, 'command_completed')
    assert completed['platform_stop_reason'] == 'lookahead_stop' and completed['reason'] is None


def test_a_supersession_during_the_brake_looks_like_an_ordinary_supersession(tmp_path):
    runner, clock, sim = dyn_runner(tmp_path, wall=True)
    runner.streaming = True
    goal = P([1.5, 0., 0.])
    start(runner, clock, [(SegmentPath(runner.pose, goal), 3.)], 'old')
    advance(runner, clock, 1.6)                      # stopped at about 1.5 s, braking until about 2.05 s
    assert events(runner, 'lookahead_stop') and runner.active['command_id'] == 'old'
    envelope = SimpleNamespace(command_id='new', created_monotonic_s=clock(), valid_until_monotonic_s=runner.deadline)
    envelope.to_dict = lambda: dict(command_id='new')
    with patch('activebench.realtime_runner.action_rejection', return_value=None), \
            patch.object(runner, '_feedback', lambda *a, **k: None):
        reason, _ = runner._commit(AgentAction.move_to(P([.5, 0., .5])), envelope,
                                   dict(request_id='new', anchor_id='a', reference_time_s=0., state_ref=None), clock())
    assert reason is None
    old = [e for e in runner.events if e.get('command_id') == 'old' and e['type'] in ('command_completed', 'command_expired')]
    assert [(e['type'], e.get('reason')) for e in old] == [('command_expired', 'superseded')]
    assert events(runner, 'lookahead_stop_superseded')


def crossing_actor(y_of_t, x=(-.1, .1), z=(-1., 1.)):
    def obstacles(left, right):
        (a0, a1), (b0, b1) = y_of_t(left), y_of_t(right)
        return [dict(id='actor', bounds_start=[[x[0], a0, z[0]], [x[1], a1, z[1]]],
                     bounds_end=[[x[0], b0, z[0]], [x[1], b1, z[1]]])]
    return obstacles


@pytest.mark.parametrize('kind', ['move', 'takeoff'])
def test_a_contact_during_the_control_delay_of_a_start_from_rest_is_an_impact(tmp_path, kind):
    """Review fix 5: the tau carry of a start from rest had no segment, so a contact there was a hover contact that
    marked the command truncated while its motion (appended from t_c + tau) continued, which turned the look-ahead
    off: the vehicle then flew into the wall. The carry is now a dwell segment, and the contact an impact on it."""
    from activebench.motion_execution import begin_profile
    from activebench.realtime_takeoff import TakeoffPath, get_profile
    runner, clock, sim = dyn_runner(tmp_path, wall=True)
    sim.obstacles = crossing_actor(lambda t: (.3 - 4. * t, .5 - 4. * t))      # crosses the parked vehicle 0.04-0.16 s
    if kind == 'move':
        start(runner, clock, [(SegmentPath(runner.pose, P([2., 0., 0.])), 4.)])
    else:
        name = 'vertical_cycle_040_020_4s_v1'
        begin_profile(runner, 'c', lambda pose: (TakeoffPath(pose, name), 'profile'), get_profile(name).duration_s,
                      runner.deadline - runner.epoch)
        runner.active = dict(command_id='c', remaining=[], valid_until_monotonic_s=runner.deadline,
                             end_monotonic_s=runner.deadline, nominal_end_monotonic_s=runner.deadline)
    [carry] = [s for s in runner.segments if s.command_id == 'c'][:1]
    assert (carry.start, carry.end) == (0., pytest.approx(TAU)) and carry.path.length == 0.
    advance(runner, clock, 3.)
    assert not events(runner, 'hover_contact')
    [cut] = events(runner, 'motion_truncated')
    assert cut['first_block_time_s'] < TAU and cut['rotation_policy'] == 'hold_whole_pose_impact'
    assert np.abs(runner.pose.position).max() <= 1e-12                         # held at the impact, never flew on
    assert runner._collision_outcomes['c']['status'] == 'truncated'
    assert all(s.start <= cut['first_block_time_s'] for s in runner.segments)   # the committed motion is cancelled
    clean_audit(runner)


def test_a_contact_cut_is_an_impact_reported_as_partial_collision(tmp_path):
    runner, clock, sim = dyn_runner(tmp_path, wall=False, lookahead=False)
    runner.streaming = True
    sent = []
    runner.command_sources['c'] = dict(request_id='r', anchor_id='a', reference_time_s=0., state_ref=None)
    runner._feedback = lambda event, request, **extra: sent.append(dict(extra, event=event))
    start(runner, clock, [(SegmentPath(runner.pose, P([1.5, 0., 0.])), 3.)])
    # an actor appears right in front of the vehicle: the elapsed sweep cuts the executed path
    sim.obstacles = lambda left, right: ([dict(id='actor', bounds_start=[[.5, -.2, -.2], [.7, .2, .2]],
                                               bounds_end=[[.5, -.2, -.2], [.7, .2, .2]])] if left >= .9 else [])
    advance(runner, clock, 2.)
    [cut] = events(runner, 'motion_truncated')
    assert cut['rotation_policy'] == 'hold_whole_pose_impact'
    runner._resume_after_capture()
    [done] = [e for e in sent if e['event'] == 'command_completed']
    assert done['reason'] == 'partial_collision'
    audit = clean_audit(runner)
    assert audit['contact_impacts_excluded'] >= 1


@pytest.mark.parametrize('model', ['jerk_limited_bspline_v2', 'jerk_limited_bspline_v3'])
def test_blocking_endpoint_tokens_carry_no_lookahead_outcome_and_the_manifest_audits(tmp_path, model):
    spec = dyn_spec(tmp_path, wall=True)
    spec.motion_dynamics = MotionDynamics(model=model)
    spec.max_sim_time = 5.
    clock, sim = Clock(), CollisionSim()
    action = AgentAction.move_to(P([1.5, 0., 0.], yaw=1.2))
    transport = EndpointTransport(clock, itertools.chain([action], itertools.repeat(AgentAction.hover(.2))),
        itertools.repeat(.0), info=MethodInfo('fixture', pose_access='gt'))
    result = run_realtime_episode(spec, transport, tmp_path / 'episode', sim, clock=clock, sleep=clock.sleep)
    assert result['failure'] is None
    manifest = json.loads((tmp_path / 'episode/manifest.json').read_text())
    tokens = manifest['runtime']['legacy_endpoint_tokens']
    assert tokens and not any('execution_outcome' in t['token'] and t['token']['execution_outcome'].get('reason') ==
                              'lookahead_stop' for t in tokens)
    assert manifest['collision_outcomes']                                     # the platform keeps it
    assert not any('lookahead_stop' in json.dumps(o.action_feedback) for o in transport.observations
                   if o.action_feedback is not None)
    motion = manifest['runtime']['motion_dynamics']
    assert motion['declaration']['model'] == model
    assert motion['audit']['violations'] == [] and motion['statistics']['commands'] >= 1
    assert manifest['collision_execution']['statistics']['lookahead']['stops'] == 1
    trace = json.loads((tmp_path / 'episode/runtime-events.json').read_text())['events']
    assert not any(e['type'] == 'feedback_submitted' and e['feedback'].get('reason') == 'lookahead_stop' for e in trace)


def test_episode_declaration_cross_checks_and_brake_default(tmp_path):
    spec = proxy_spec(tmp_path)
    base = dict(spec.__dict__)
    declaration = DYN.declaration()
    ok = EpisodeSpec(**dict(base, motion_dynamics=declaration, collision_response='lookahead_stop_v1',
                            collision_brake_decel_m_s2=5.))
    assert isinstance(ok.motion_dynamics, MotionDynamics)
    with pytest.raises(ValueError, match='must equal'):
        EpisodeSpec(**dict(base, motion_dynamics=declaration, collision_response='lookahead_stop_v1'))
    with pytest.raises(ValueError, match='control_delay_s'):
        EpisodeSpec(**dict(base, motion_dynamics=declaration, collision_response='lookahead_stop_v1',
                           collision_brake_decel_m_s2=5., collision_lookahead_s=1., collision_reaction_s=.1))
    with pytest.raises(ValueError, match='reject_whole_action_v1'):
        EpisodeSpec(**dict(base, motion_dynamics=declaration, collision_response='reject_whole_action_v1'))
    with pytest.raises(ValueError, match='realtime_wall_v1'):
        EpisodeSpec(**dict(base, motion_dynamics=declaration, clock_mode='sync_wall', realtime=None,
                           collision='none', collision_config=None))
    with pytest.raises(ValueError, match='navmesh'):
        EpisodeSpec(**dict(base, motion_dynamics=declaration, collision='navmesh', collision_config=None))
    payload = {'habitat': {'scene_path': '/tmp/fake.glb'}, 'motion': {'speed': .5, 'dynamics': declaration},
               'episode': {'clock_mode': 'realtime_wall_v1'}}
    parsed = EpisodeSpec.from_dict(payload)
    assert parsed.motion_dynamics == DYN and parsed.collision_brake_decel_m_s2 == DYN.A
    assert EpisodeSpec.from_dict(dict(payload, motion={'speed': .5})).motion_dynamics is None
    assert EpisodeSpec.from_dict(dict(payload, motion={'speed': .5})).collision_brake_decel_m_s2 == 2.5


def test_embodiment_limits_carry_the_dynamics_group_only_when_declared():
    pytest.importorskip('raum.ports')   # parity with the method's port; absent from the release
    from raum.ports import motion as port_motion, realtime_protocol as port
    from activebench.episode import AgentMotionModel
    plain = embodiment_limits(AgentMotionModel(body_radius=.15))
    assert plain == {k: v for k, v in embodiment_limits(AgentMotionModel(body_radius=.15)).items()}
    assert not set(plain) & port.DYNAMICS_FIELDS
    declared = embodiment_limits(AgentMotionModel(body_radius=.15), dynamics=DYN)
    assert set(declared) - set(plain) == port.DYNAMICS_FIELDS
    assert declared['max_yaw_acceleration_rad_s2'] == pytest.approx(math.radians(30.))
    assert declared['corner_max_deflection_rad'] == pytest.approx(math.radians(60.))
    for validator in (validate_embodiment, port.validate_embodiment):
        assert validator(dict(declared)) == declared
    assert port.embodiment_limits(port_motion.AgentMotionModel(body_radius=.15), dynamics=DYN.protocol_fields()) == declared
    broken = [dict(declared, motion_dynamics_model='jerk_limited_time_warp_v1'),
              {k: v for k, v in declared.items() if k != 'max_jerk_m_s3'},
              dict(declared, corner_geometric_budget_fraction=1.),
              dict(declared, corner_max_deflection_rad=3.),
              dict(declared, control_delay_s=-.1), dict(declared, max_jerk_m_s3=0.),
              dict(declared, max_acceleration_m_s2=True)]
    for value in broken:
        failures = []
        for validator in (validate_embodiment, port.validate_embodiment):
            with pytest.raises(ValueError) as error:
                validator(value)
            failures.append(str(error.value))
        assert failures[0] == failures[1]
    assert validate_embodiment(dict(declared, control_delay_s=0., corner_max_deflection_rad=0.))


def test_a_supersession_on_the_final_ramp_of_a_brake_never_backs_up_or_crashes(tmp_path):
    """Verify fix A (runner): c3 hands over on the final +J ramp of c2's brake (v 0.0125 m/s, a -0.5 m/s^2); the G2 join
    finished first but its curved first piece (J_t 7.59 < J) backed up along the path, and the next look-ahead check
    raised out of runner._advance. The join is now infeasible and the runner brakes first."""
    from activebench.motion_dynamics import ChainPath

    def legs(here, targets):
        out, prev = [], here
        for target, duration in targets:
            nxt = P(target[:3], yaw=target[3], pitch=target[4])
            out.append((SegmentPath(prev, nxt), duration))
            prev = nxt
        return out
    runner, clock, sim = dyn_runner(tmp_path, wall=True, lookahead=True)
    start(runner, clock, legs(runner.pose, [([.1869, .10003, -.03958, 0., 0.], .79625),
                                            ([.23381, .36089, .15456, .25053, 0.], .65708),
                                            ([.37757, .72905, .46251, .77036, 0.], 1.00209)]), 'c0', capture_each=True)
    advance(runner, clock, .1)
    start(runner, clock, legs(runner.pose, [([.05726, -.32243, .31232, -.85819, 0.], .90505)]), 'c1')
    advance(runner, clock, .2)
    start(runner, clock, legs(runner.pose, [([.23338, .06885, -.08344, -.58864, 0.], 1.37245)]), 'c2')
    advance(runner, clock, .05)
    start(runner, clock, legs(runner.pose, [([.42467, .23333, -.13501, -.06944, 0.], .97654),
                                            ([.73822, .42049, -.23402, -.17229, .23823], .75669),
                                            ([.95753, .36481, -.05523, -.33309, .23823], 1.19387),
                                            ([1.35221, .29431, .23439, -.33309, .24172], .98919)]), 'c3')
    for segment in runner.segments:
        if segment.command_id == 'c3' and isinstance(segment.path, ChainPath):
            path = segment.path
            assert min(path.s_state(t)[1] for t in np.arange(0., min(path.duration, .3), 1e-4)) >= -1e-12
    advance(runner, clock, 1.)
    audit = audit_segments(runner.segments, runner.dynamics, runner.spec.motion, runner.elapsed)
    assert audit['violations'] == []


def test_a_hover_on_the_final_ramp_into_a_blended_corner_audits_clean(tmp_path):
    """Verify fix B (runner): a 0.3 m + 0.3 m 40 deg blended corner with a hover committed at 0.49 s brakes on the final
    +J ramp into the straight -> curved junction; the audit reported a false |jerk| 10.19 > J there."""
    runner, clock, sim = dyn_runner(tmp_path, lookahead=False)
    L, t40 = .3, math.radians(40.)
    b, c = P([L, 0., 0.]), P([L + L * math.cos(t40), 0., L * math.sin(t40)])
    start(runner, clock, [(SegmentPath(runner.pose, b), .6), (SegmentPath(b, c), .6)], 'corner')
    advance(runner, clock, .49)
    start(runner, clock, [], 'hover', stationary=.3)
    advance(runner, clock, 1.5)
    audit = audit_segments(runner.segments, runner.dynamics, runner.spec.motion, runner.elapsed)
    assert audit['violations'] == []


def test_the_lookahead_window_reaches_the_rest_point_of_a_stop_longer_than_its_horizon(tmp_path):
    """A flight on apartment_1 at D0 (look-ahead v1) had a contact at 183.86 s: the static window ended at collision_lookahead_s, so a
    contact beyond it entered the window only when a brake could no longer stop short of it; the window reaches the
    contingency stop's rest point.

    Rewritten 2026-11-09 (v2 review): the v1 construction, a yaw-coupled path (10 rad / m) whose minimum stop lasted
    1.7 s, no longer has a long body stop under jerk_limited_bspline_v2 (heading on its own axis): the body stops in
    0.19 s and the static window ends 0.39 s after the stop, inside the horizon; the test passed only because brake_s
    then carried the 1.4 s yaw tail. Here the contingency rest itself lies beyond the horizon: 1 m/s straight at the
    wall under a 0.4 s horizon. The contingency rest is T0 + 2 sqrt(v / J) = 0.93 s ahead, the static window (the
    stopping distance v T0 + v sqrt(v / J) = 0.62 m) 0.62 s; a window capped at the horizon (0.4 m) would be shorter
    than the braking distance from the decision (tau v + v sqrt(v / J) = 0.42 m), so its stop would come too late."""
    runner, clock, sim = dyn_runner(tmp_path, wall=True)
    runner.spec.collision_lookahead_s, runner.spec.motion.speed = .4, 1.
    runner._initial_pose = P([-.6, 0., 0.])                                   # cruising at 1 m/s from x -0.28
    runner.pose = runner._initial_pose.copy()
    stop_s, stop_m, _ = stop_time_distance(1., DYN.A, DYN.J)                  # 0.632 s, 0.316 m
    start(runner, clock, [(SegmentPath(runner.pose, P([1.5, 0., 0.])), 2.1)])
    advance(runner, clock, 4.)
    assert not events(runner, 'collision_contact') and not events(runner, 'motion_truncated')
    [stop] = events(runner, 'lookahead_stop')
    assert stop['speed_m_s'] == pytest.approx(1., abs=1e-6)
    assert stop['static_window_end_s'] - stop['stop_time_s'] == pytest.approx(.3 + stop_m, abs=1e-3)
    assert stop['static_window_end_s'] - stop['stop_time_s'] > runner.spec.collision_lookahead_s + .2
    assert stop['dynamic_horizon_s'] == pytest.approx(.3 + stop_s, abs=1e-3)   # the horizon reaches C's rest
    assert DYN.tau + stop_m > runner.spec.collision_lookahead_s                # a capped window would be too late
    assert stop['brake_s'] == pytest.approx(stop_s, abs=1e-6) == stop['rotation_rest_s']
    assert stop['rest_pose'][0] < .845 and runner.pose.position[0] == pytest.approx(stop['rest_pose'][0], abs=1e-9)
    clean_audit(runner)


def test_a_heading_turn_on_millimetres_runs_at_the_angular_limits_and_brakes_on_its_own_axis(tmp_path):
    """v2: a 40 deg heading turn carrying 4 mm, commanded at 60 deg/s, executes in about the
    in-place turn's 2 sqrt(40 deg / 30 deg/s^2) = 2.31 s (v1: its translation crawled under the yaw-per-metre caps).
    A hover in the middle stops the 4 mm at once and the yaw at its own angular acceleration; the look-ahead's brake
    track rests where the body rests; every executed segment audits clean (rates continuous across the handovers)."""
    from activebench.motion_execution import BrakeTrack
    runner, clock, sim = dyn_runner(tmp_path)
    goal = P([.004, 0., 0.], yaw=math.radians(40.))
    start(runner, clock, [(SegmentPath(runner.pose, goal), math.radians(40.) / runner.spec.motion.yaw_rate)])
    [info] = events(runner, 'command_dynamics')
    bound = 2. * math.sqrt(math.radians(40.) / DYN.yaw_acceleration)
    assert TAU + bound <= info['executed_s'] <= TAU + 1.01 * bound
    advance(runner, clock, 1.2)
    segment = runner.segments[-1]
    state = segment.path.kinematics_t(runner.elapsed + TAU - segment.start)
    track = BrakeTrack(runner, runner.elapsed + TAU)
    assert track.stop is not None and track.rest_s == pytest.approx(track.t_b + track.stop.translation_duration)
    assert track.stop.duration == pytest.approx(abs(state['yaw_rate']) / DYN.yaw_acceleration, rel=1e-9)
    runner._start_stage(dict(command_id='h', capture_each=False, remaining=[], valid_until_monotonic_s=runner.deadline,
                             stationary_duration=.05), clock())
    advance(runner, clock, 3.)
    assert runner.active is None or runner.active['command_id'] == 'h'
    assert abs(runner.pose.yaw) < math.radians(40.) and np.abs(runner.pose.position).max() < .004
    clean_audit(runner)


def executed_attitude(runner, dt=1e-3):
    from activebench.realtime_runner import _pose_on_segments
    t = np.arange(0., runner.elapsed, dt)
    poses = [_pose_on_segments(runner.segments, runner._initial_pose, s) for s in t]
    return t, np.unwrap([p.yaw for p in poses]), np.array([p.pitch for p in poses])


@pytest.mark.parametrize('axis,first_deg,second_deg,t_sup', [
    ('pitch', -88., -88., 2.4), ('pitch', -88., -88., 3.0),      # down: v2 executed -107.5 / -98.0 deg (upside down)
    ('pitch', 23., 20., 1.0), ('pitch', 23., 23., 1.2),          # up: v2 38.7 / 35.7 deg (declared max 25 deg)
    ('yaw', 40., 40., 1.2)])                                     # v2 61.6 deg
def test_a_join_from_a_turning_state_never_turns_past_both_commands(tmp_path, axis, first_deg, second_deg, t_sup):
    """Review fix 1 (v2): command A turns one axis over 0.6 m; B, committed while that axis still turns toward A's
    value, holds its value (or one short of it) over a 2 m straight leg. The join's first rotation interval started at
    the inherited rate with the least-peak profile over B's whole leg (alpha* << alpha), so the axis kept turning
    w0^2 / (2 alpha*) past both commands, then reversed. It now brakes the inherited rate at the full angular
    acceleration first where that profile would leave the hull of {its start, the first waypoint, its minimum stop}:
    the executed axis stays within both commands and the declared pitch range, and audit v5 checks it."""
    runner, clock, sim = dyn_runner(tmp_path, lookahead=False)
    runner.spec.motion.pitch_range = (math.radians(-90.), math.radians(25.))
    a = runner.pose.copy()
    angle = dict(yaw=math.radians(first_deg)) if axis == 'yaw' else dict(pitch=math.radians(first_deg))
    b = P([.6, 0., 0.], **angle)
    start(runner, clock, [(SegmentPath(a, b), runner.spec.motion.travel_time_along(.6, a, b))], 'A')
    advance(runner, clock, t_sup)
    here = runner.pose.copy()
    angle = dict(yaw=math.radians(second_deg), pitch=here.pitch) if axis == 'yaw' else \
        dict(yaw=here.yaw, pitch=math.radians(second_deg))
    c = P([2.6, 0., 0.], **angle)
    start(runner, clock, [(SegmentPath(here, c), runner.spec.motion.travel_time_along(2.6 - here.position[0], here, c))],
          'B')
    info = events(runner, 'command_dynamics')[-1]
    advance(runner, clock, 9.)
    _, yaw, pitch = executed_attitude(runner)
    values = yaw if axis == 'yaw' else pitch
    extreme = math.radians(first_deg)
    tol = 1e-7
    if extreme < 0.:
        assert values.min() >= extreme - tol, math.degrees(values.min())
    else:
        assert values.max() <= extreme + tol, math.degrees(values.max())
    assert pitch.min() >= math.radians(-90.) - tol and pitch.max() <= math.radians(25.) + tol
    assert info['handover'] == 'join' and info['rotation_join_brakes'] == 1
    audit = clean_audit(runner)
    assert audit['schema'] == 'activebench_motion_dynamics_audit_v5'
    assert audit['maxima'][axis + '_overshoot_rad'] <= 1e-9 and audit['maxima']['pitch_range_excess_rad'] == 0.


def test_the_audit_reports_a_rotation_past_its_hull_and_the_declared_pitch_range(tmp_path):
    """Audit v5 against the v2 defect: the same downward join, its pitch axis replaced by the old least-peak profile
    over the whole first interval (-107.5 deg), is a pitch overshoot and a pitch-range violation with argmax context."""
    from activebench.motion_dynamics import Profile1D, _two_phase
    runner, clock, sim = dyn_runner(tmp_path, lookahead=False)
    runner.spec.motion.pitch_range = (math.radians(-90.), math.radians(25.))
    a = runner.pose.copy()
    b = P([.6, 0., 0.], pitch=math.radians(-88.))
    start(runner, clock, [(SegmentPath(a, b), runner.spec.motion.travel_time_along(.6, a, b))], 'A')
    advance(runner, clock, 2.4)
    here = runner.pose.copy()
    c = P([2.6, 0., 0.], pitch=math.radians(-88.))
    start(runner, clock, [(SegmentPath(here, c), runner.spec.motion.travel_time_along(2.6 - here.position[0], here, c))],
          'B')
    advance(runner, clock, 9.)
    [joined] = [s for s in runner.segments if s.command_id == 'B' and hasattr(s.path, 'pitch')]
    path = joined.path
    q0, w0 = path.pitch.state(0.)[:2]
    h = path.sync_t[1]
    alpha, x, a1, a2 = _two_phase(w0, 0., math.radians(-88.) - q0, h)
    old = Profile1D(q0, w0, 0.)
    old.append(x, 0., a1)
    old.append(h - x, 0., a2)
    path.pitch = old
    audit = audit_segments(runner.segments, runner.dynamics, runner.spec.motion, runner.elapsed)
    found = {v['quantity']: v for v in audit['violations']}
    assert math.degrees(found['pitch_overshoot_rad']['maximum']) == pytest.approx(19.5, abs=.3)
    assert math.degrees(audit['maxima']['pitch_range_excess_rad']) == pytest.approx(17.5, abs=.3)
    assert found['pitch_range_excess_beyond_command_rad']['argmax']['command_id'] == 'B'
    assert found['pitch_overshoot_rad']['argmax']['sync_interval'] == 0


def test_a_command_in_a_stops_rotation_tail_starts_from_rest_on_its_own_leg(tmp_path):
    """Review fix 2 (v2): after a hover the body rests (translation |v|, |a| <= REST_V) while its yaw still brakes
    (0.84 s here). A command in that tail got a G2 join from v = 0 along the stale tangent and curvature of the stopped
    path and left its own straight leg by 8.3 cm. It now starts as a rest start in translation (exact straight geometry
    from rest, no wait) with the rotation axes continuing from their angle and rate (rates continuous, audit clean)."""
    from activebench.motion_dynamics import ChainPath
    from activebench.realtime_runner import _pose_on_segments
    runner, clock, sim = dyn_runner(tmp_path, lookahead=False)
    goal = P([1., 0., 0.], yaw=3.)
    start(runner, clock, [(SegmentPath(runner.pose, goal), runner.spec.motion.travel_time_along(1., runner.pose, goal))],
          'A')
    advance(runner, clock, 1.6)
    start(runner, clock, [], 'H', stationary=.05)
    stop = [s for s in runner.segments if isinstance(s.path, ChainPath) and s.path.is_stop][-1]
    body_rest = stop.start + stop.path.translation_duration
    assert stop.start + stop.path.duration - body_rest > .5                  # the yaw brakes on after the body rests
    advance(runner, clock, round(body_rest - runner.elapsed, 2))
    here = runner.pose.copy()
    d = math.radians(30.)
    target = P(np.asarray(here.position) + [math.cos(d), 0., math.sin(d)], yaw=here.yaw)
    start(runner, clock, [(SegmentPath(here, target), 2.)], 'B')
    info = events(runner, 'command_dynamics')[-1]
    advance(runner, clock, 6.)
    p0, p1 = np.asarray(here.position, float), np.asarray(target.position, float)
    u = (p1 - p0) / np.linalg.norm(p1 - p0)
    deviation = 0.
    for s in np.arange(info['handover_s'], runner.elapsed, 2e-3):
        p = np.asarray(_pose_on_segments(runner.segments, runner._initial_pose, s).position) - p0
        deviation = max(deviation, float(np.linalg.norm(p - (p @ u) * u)))
    assert deviation <= 1e-9, deviation
    assert info['moving_at_handover'] and info['speed_at_handover'] == 0.
    assert info['handover'] == 'rest_rotating' and info['motion_start_s'] == pytest.approx(info['handover_s'])
    assert runner.pose.as_list() == target.as_list()
    clean_audit(runner)


def test_brake_then_start_is_planned_only_when_it_might_win_and_the_receipt_records_planning(tmp_path):
    """Review fix 4: a collinear supersession joins; the brake-then-start candidate is not planned because its lower
    bound (braking, then the rest-to-rest time of the chord) already finishes after the join (ties go to the join, so
    the executed motion is the one both plans would choose). The receipt records the planning wall time, the
    synchronisation work per candidate and whether the closed-form fallback was used."""
    runner, clock, sim = dyn_runner(tmp_path, lookahead=False)
    a, b = runner.pose.copy(), P([2., 0., 0.])
    start(runner, clock, [(SegmentPath(a, b), 4.)], 'A')
    advance(runner, clock, 1.)
    here = runner.pose.copy()
    start(runner, clock, [(SegmentPath(here, P([3., 0., 0.])), 6.)], 'B')
    info = events(runner, 'command_dynamics')[-1]
    assert info['handover'] == 'join' and set(info['candidates_finish_s']) == {'join'}
    assert info['skipped_candidates_lower_bound_s']['brake_then_start'] >= info['candidates_finish_s']['join']
    assert info['planning_fallback'] == [] and info['rotation_sync_work']['join'] >= 1
    assert 0. < info['planning_wall_s'] < 1.
    assert runner._dyn_stats['brake_then_start_skipped'] == 1
    advance(runner, clock, 8.)
    clean_audit(runner)


# --- second review of the fixes ---------------------------------------------------------------------------------------

def test_a_join_whose_rotation_never_synchronises_brakes_then_starts(tmp_path, monkeypatch):
    """Second review, fix 5: a join whose rotation axes cannot be synchronised (storm stream seed 103: its inherited
    speed fixes the first interval, so slowing legs never lengthens it; test_motion_dynamics replays the captured
    stage) raised out of begin_stage after the committed motion was clipped at t_h, whether plan_chain failed on the
    collapsed caps or the rounds ended unsynchronised. Here the first interval of every start with an inherited rotation
    rate is made to need 4x its time: the join is infeasible, the command brakes along the old path and starts from
    rest, and the receipt names the infeasible join."""
    from activebench import motion_dynamics as MD
    original = MD.axis_profile

    def pinned(times, values, w_start, rate_limit, acc_limit, info=None):
        prof, need = original(times, values, w_start, rate_limit, acc_limit, info=info)
        return prof, ([max(need[0], 4.)] + list(need[1:]) if w_start != 0. and need else need)
    monkeypatch.setattr(MD, 'axis_profile', pinned)
    runner, clock, sim = dyn_runner(tmp_path, lookahead=False)
    a, b = runner.pose.copy(), P([2., 0., 0.], yaw=1.2)
    start(runner, clock, [(SegmentPath(a, b), runner.spec.motion.travel_time_along(2., a, b))], 'A')
    advance(runner, clock, 1.5)
    here = runner.pose.copy()
    target = P([3., 0., 0.], yaw=.3)
    start(runner, clock, [(SegmentPath(here, target), 4.)], 'B')
    info = events(runner, 'command_dynamics')[-1]
    assert info['moving_at_handover'] and info['handover'] == 'brake_then_start'
    assert info['infeasible_candidates'] == ['join'] and set(info['candidates_finish_s']) == {'brake_then_start'}
    advance(runner, clock, 9.)
    assert runner.pose.as_list() == target.as_list()
    clean_audit(runner)


@pytest.mark.parametrize('case', ['hover', 'join'])
def test_the_minimum_stop_of_an_out_of_range_commanded_pitch_is_not_a_platform_pitch_violation(tmp_path, case):
    """Second review, fix 6: command A pitches 0 -> +40 deg (declared range max +25 deg: the runner executes it and
    reports attitude_limit_exceeded). Superseded at +30 deg by a hover (a stop) or by a 2 m leg holding the current
    pitch (a join, whose fix-1 brake stops the inherited rate), the axis carries on by the declared minimum stop
    w0 |w0| / (2 alpha) to 39.97 deg, inside its hull and below A's commanded 40 deg. Audit v5 counted the 7.6 deg
    beyond the stop's / join's own commanded pitches as a platform violation; that minimum stop is commanded motion
    (the overshoot hull), so it is reported as range excess only."""
    runner, clock, sim = dyn_runner(tmp_path, lookahead=False)
    runner.spec.motion.pitch_range = (math.radians(-90.), math.radians(25.))
    a = runner.pose.copy()
    b = P([.6, 0., 0.], pitch=math.radians(40.))
    start(runner, clock, [(SegmentPath(a, b), runner.spec.motion.travel_time_along(.6, a, b))], 'A')
    while runner.pose.pitch < math.radians(30.):
        advance(runner, clock, .01)
    here = runner.pose.copy()
    if case == 'hover':
        start(runner, clock, [], 'H', stationary=.05)
    else:
        c = P(np.asarray(here.position) + [2., 0., 0.], yaw=here.yaw, pitch=here.pitch)
        start(runner, clock, [(SegmentPath(here, c), runner.spec.motion.travel_time_along(2., here, c))], 'B')
    info = events(runner, 'command_dynamics')[-1]
    assert info['handover'] == case
    advance(runner, clock, 8.)
    _, _, pitch = executed_attitude(runner)
    assert math.radians(39.) < pitch.max() < math.radians(40.)
    audit = clean_audit(runner)
    assert math.degrees(audit['maxima']['pitch_range_excess_rad']) == pytest.approx(pitch.max() * 180. / math.pi - 25.,
                                                                                   abs=1e-3)
    assert audit['maxima']['pitch_overshoot_rad'] <= 1e-9
    assert audit['maxima']['pitch_range_excess_beyond_command_rad'] <= 1e-9


def test_a_profile_stop_past_the_pitch_range_follows_its_commanded_profile(tmp_path):
    """Second review, fix 6: a profile stop moves along its base profile's commanded pose path, so its pitch is one the
    profile commanded. A pitch-excitation takeoff (+10 deg offset) from a +20 deg start, stopped while it pitches up
    past +25 deg, is range excess (reported), never a pitch violation beyond the command (audit v5 compared it with the
    range alone). The same profile stop with its pitch pushed 5 deg past the profile's is still a violation."""
    from activebench.motion_dynamics import ProfileStopPath, profile_stop
    from activebench.realtime_runner import _Segment
    from activebench.realtime_takeoff import PITCH_EXCITATION_PROFILE_ID, TakeoffPath
    motion = SimpleNamespace(speed=.5, yaw_rate=math.pi / 3, pitch_rate=math.pi / 3,
                             pitch_range=(math.radians(-90.), math.radians(25.)))
    base = TakeoffPath(P([0., 0., 0.], pitch=math.radians(20.)), PITCH_EXCITATION_PROFILE_ID)
    stop_path, _ = profile_stop(base, 11.2, DYN)
    assert isinstance(stop_path, ProfileStopPath)
    segments = [_Segment(0., stop_path.duration, stop_path.duration, stop_path, 'L')]
    audit = audit_segments(segments, DYN, motion, stop_path.duration + 1.)
    assert audit['violations'] == [], audit['violations']
    assert math.degrees(audit['maxima']['pitch_range_excess_rad']) > 1.
    assert audit['maxima']['pitch_range_excess_beyond_command_rad'] == 0.

    class Pushed(ProfileStopPath):
        def pose_at(self, fraction):
            pose = super().pose_at(fraction)
            return P(pose.position, yaw=pose.yaw, pitch=pose.pitch + math.radians(5.) * min(max(fraction, 0.), 1.))
    pushed = Pushed(base, stop_path.sprof, mode=stop_path.mode)
    audit = audit_segments([_Segment(0., pushed.duration, pushed.duration, pushed, 'L')], DYN, motion,
                           pushed.duration + 1.)
    assert [v['quantity'] for v in audit['violations']] == ['pitch_range_excess_beyond_command_rad']
