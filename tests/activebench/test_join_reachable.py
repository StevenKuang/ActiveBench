"""Q1 of jerk_limited_bspline_v3: a superseding command whose leading waypoints lie behind the vehicle or inside its
stopping distance joins at the first reachable kept waypoint instead of braking and restarting; v2 keeps
braking. CPU fixtures as test_embodiment_dynamics (fake clock, no wall)."""
import math

import numpy as np
import pytest

from activebench.common.camera import CameraPose
from activebench.motion_dynamics import (MODEL, MODEL_V2, MODEL_V3, Leg, MotionDynamics, audit_segments, first_projection,
                                         reachable_join_candidates, stop_time_distance)
from activebench.realtime_protocol import embodiment_limits
from activebench.realtime_runner import RealtimeEpisodeRunner
from activebench.runner import SegmentPath
from platform_fixture import Clock
from test_collision_runtime import CollisionSim, proxy_spec

P = CameraPose.from_xyz_yaw_pitch
V3, V2 = MotionDynamics(model=MODEL_V3), MotionDynamics(model=MODEL_V2)
_, STOP_M, _ = stop_time_distance(.5, V3.A, V3.J)          # 0.1118 m from 0.5 m/s


def make_runner(tmp_path, dynamics, name='r'):
    folder = tmp_path / name
    folder.mkdir()
    spec = proxy_spec(folder, wall=False)
    spec.max_sim_time, spec.motion.speed, spec.motion_dynamics = 40., .5, dynamics
    spec.collision_response, spec.collision_lookahead_s = 'lookahead_stop_v1', 1.
    spec.collision_reaction_s, spec.collision_brake_decel_m_s2 = .3, dynamics.A
    clock = Clock()
    runner = RealtimeEpisodeRunner(spec, CollisionSim(), folder / 'manual', clock=clock, sleep=clock.sleep)
    runner._prepare_collision()
    runner.epoch, runner.deadline = clock(), clock() + spec.max_sim_time
    runner.capabilities = {}
    return runner, clock


def start(runner, clock, legs, command_id, *, capture_each=False):
    runner._start_stage(dict(command_id=command_id, capture_each=capture_each, remaining=legs,
                             valid_until_monotonic_s=runner.deadline, stationary_duration=.05), clock())
    return [e for e in runner.events if e['type'] == 'command_dynamics'][-1]


def advance(runner, clock, seconds, dt=.01):
    rows = []
    for _ in range(int(round(seconds / dt))):
        clock.sleep(dt)
        runner._advance(clock())
        rows.append((runner.elapsed, runner.pose.copy()))
    return rows


def polyline(runner, points, *, speed=.5):
    """Prepared legs from the current pose (the runner's preparation rule: never faster than the limits)."""
    legs, a = [], runner.pose.copy()
    for b in points:
        path = SegmentPath(a, b)
        legs.append((path, max(runner.spec.motion.travel_time_along(path.length, a, b), path.length / speed,
                               runner.spec.minimum_action_time_s)))
        a = b
    return legs


def cruise(runner, clock, seconds=1.5):
    start(runner, clock, [(SegmentPath(runner.pose, P([6., 0., 0.])), 12.)], 'cruise')
    advance(runner, clock, seconds)


def dense_ahead(runner, lead, *, leg=.05, n=12, offset=(0., 0.), yaw=None):
    x0 = runner.pose.position[0]
    return [P([x0 + lead + k * leg, offset[0], offset[1]], yaw=0. if yaw is None else yaw[k]) for k in range(n)]


def clean_audit(runner):
    audit = audit_segments(runner.segments, runner.dynamics, runner.spec.motion, runner.elapsed)
    assert audit['violations'] == [], audit['violations']
    return audit


def speeds(runner, t0, t1, dt=1e-3):
    t = np.arange(t0, t1, dt)
    x = np.array([np.asarray(runner._pose_at(s).position) for s in t])
    return t[1:], np.linalg.norm(np.diff(x, axis=0), axis=1) / dt


# --- the measured finding (conformance plan finding 1) ---------------------------------------------------------------

def test_a_short_lead_joins_at_the_next_waypoint_and_finishes_no_later_than_brake_then_start(tmp_path):
    """A 0.075 m lead (first waypoint 0.025 m ahead at the handover, inside the 0.112 m stopping distance) braked and
    restarted under v2 (4.25 s, the conformance kit's union-tree measurement); v3 skips that waypoint and joins the
    next one in motion, never slower (the finish comparison), and keeps moving."""
    finish = {}
    for dynamics in (V2, V3):
        runner, clock = make_runner(tmp_path, dynamics, dynamics.model)
        cruise(runner, clock)
        points = dense_ahead(runner, .075)
        info = start(runner, clock, polyline(runner, points), 'new')
        commit = runner.elapsed
        advance(runner, clock, 4.)
        assert runner.pose.as_list() == points[-1].as_list() and runner.active is None
        clean_audit(runner)
        finish[dynamics.model] = info['end_s']
        if dynamics is V2:
            assert info['handover'] == 'brake_then_start' and info['join_reachable'] is None
            continue
        assert info['handover'] == 'join_reachable' and info['infeasible_candidates'] == ['join']
        reach = info['join_reachable']
        assert reach['chosen'] and reach['skipped_waypoints'] == 1 and reach['join_waypoint_index'] == 1
        assert reach['join_point'] == pytest.approx(list(points[1].position))
        assert reach['stop_distance_m'] == pytest.approx(STOP_M, abs=1e-9)
        assert reach['skipped_arc_m'] == pytest.approx(.05) and reach['join_lead_m'] == pytest.approx(.075)
        assert runner._dyn_stats['reachable_joins'] == 1 and runner._dyn_stats['brake_then_start'] == 0
        _, v = speeds(runner, commit, info['end_s'] - .5)
        assert v.min() > .49                                             # no stop-and-go: cruise continues
    assert finish[MODEL_V3] <= finish[MODEL_V2] - 1.
    assert finish[MODEL_V2] == pytest.approx(4.247, abs=1e-3)             # the measured v2 brake-then-start


def test_v2_and_v3_agree_wherever_the_stage_s_own_join_is_feasible(tmp_path):
    """A 0.175 m lead joins under both models (Q1 is only tried where the v2 join is infeasible): same handover, same
    executed path."""
    paths = {}
    for dynamics in (V2, V3):
        runner, clock = make_runner(tmp_path, dynamics, dynamics.model)
        cruise(runner, clock)
        info = start(runner, clock, polyline(runner, dense_ahead(runner, .175)), 'new')
        assert info['handover'] == 'join' and info['join_reachable'] is None
        advance(runner, clock, 3.)
        paths[dynamics.model] = [runner._pose_at(t).as_list() for t in np.arange(0., runner.elapsed, .01)]
        clean_audit(runner)
    assert paths[MODEL] == paths[MODEL_V2]


@pytest.mark.parametrize('lag', [0., .1, .2])
def test_a_dense_straight_ahead_stream_keeps_moving_within_the_limits(tmp_path, lag):
    """Dense 5 cm legs at 0.5 m/s superseded every 0.1 s, each planned from the pose `lag` s before the commit (method
    latency): its first waypoints lie inside the stopping distance or behind the vehicle. v2 brakes and restarts on
    every supersession (stop-and-go); v3 joins each one in motion within all limits and the audit."""
    result = {}
    for dynamics in (V2, V3):
        runner, clock = make_runner(tmp_path, dynamics, dynamics.model)
        cruise(runner, clock)
        kinds = []
        stream_start = runner.elapsed
        for k in range(30):
            anchor = runner._pose_at(max(runner.elapsed - lag, 0.)).position[0]
            points = [P([anchor + .005 + .05 * (i + 1), 0., 0.]) for i in range(12)]
            kinds.append(start(runner, clock, polyline(runner, points), 'stream-%d' % k)['handover'])
            advance(runner, clock, .1)
        stream_end = runner.elapsed
        advance(runner, clock, 3.)
        clean_audit(runner)
        _, v = speeds(runner, stream_start, stream_end)
        result[dynamics.model] = (kinds, v.min(), runner.pose.position[0])
    kinds, v_min, x_end = result[MODEL_V3]
    assert 'brake_then_start' not in kinds and v_min > .45, (kinds, v_min)
    v2_kinds, v2_min, v2_end = result[MODEL_V2]
    assert v2_kinds.count('brake_then_start') >= 10 and v2_min < .25, (v2_kinds, v2_min)
    assert x_end > v2_end + .3                                           # stop-and-go loses distance


def test_a_lateral_path_is_joined_and_followed(tmp_path):
    """A parallel dense path 5 cm to the side whose first waypoints lie behind the vehicle: v3 joins it ahead and ends
    on its target within every limit (the join's deviation is reported, not bounded)."""
    runner, clock = make_runner(tmp_path, V3)
    cruise(runner, clock)
    points = dense_ahead(runner, -.1, n=40, offset=(.05, 0.))
    info = start(runner, clock, polyline(runner, points), 'side')
    assert info['handover'] == 'join_reachable', info['candidates_finish_s']
    reach = info['join_reachable']
    assert reach['skipped_waypoints'] >= 3 and reach['projection_distance_m'] == pytest.approx(.05, abs=1e-6)
    rows = advance(runner, clock, 5.)
    assert runner.pose.as_list() == points[-1].as_list()
    audit = clean_audit(runner)
    assert 0. < audit['maxima']['join_deviation_m'] <= .05
    # the G2 join (v2's: momentum, reported) converges onto the commanded line and ends on it
    late = [r[1].position for r in rows if r[1].position[0] > reach['join_point'][0] + .65]
    tail = [r[1].position for r in rows if r[1].position[0] > points[-1].position[0] - .2]
    assert max(abs(p[1] - .05) for p in late) <= .005 and max(abs(p[1] - .05) for p in tail) <= 1e-6


def test_a_reversal_has_no_reachable_point_and_brakes_then_starts(tmp_path):
    runner, clock = make_runner(tmp_path, V3)
    cruise(runner, clock)
    x0 = runner.pose.position[0]
    points = [P([x0 - .05 * (i + 1), 0., 0.]) for i in range(12)]
    info = start(runner, clock, polyline(runner, points), 'back')
    assert info['handover'] == 'brake_then_start' and info['infeasible_candidates'] == ['join']
    reach = info['join_reachable']
    assert not reach['feasible'] and reach['plans'] == 0 and reach['candidates'] == 0
    advance(runner, clock, 6.)
    assert runner.pose.as_list() == points[-1].as_list()
    clean_audit(runner)


def test_capture_each_commands_never_skip(tmp_path):
    """capture_each rests at every waypoint (one waypoint per stage): no Q1 candidate, v2's brake-then-start."""
    runner, clock = make_runner(tmp_path, V3)
    cruise(runner, clock)
    info = start(runner, clock, polyline(runner, dense_ahead(runner, .075)), 'capture', capture_each=True)
    assert info['handover'] == 'brake_then_start' and info['join_reachable'] is None


def test_skipped_headings_are_never_chased(tmp_path):
    """The skipped waypoints command +80 / +60 / +40 deg of yaw, the kept ones 0: the axes synchronise to the first
    kept waypoint, so the executed yaw stays inside the first interval's hull (the handover heading, the kept heading
    and the minimum stop from the inherited rate) and never turns toward a skipped heading (audit v5's hull check)."""
    runner, clock = make_runner(tmp_path, V3)
    cruise(runner, clock)
    yaw = [math.radians(a) for a in (80., 60., 40.)] + [0.] * 9
    points = dense_ahead(runner, -.05, yaw=yaw)
    info = start(runner, clock, polyline(runner, points), 'turn')
    assert info['handover'] == 'join_reachable'
    assert info['join_reachable']['skipped_waypoints'] >= 3
    advance(runner, clock, 4.)
    assert runner.pose.as_list() == points[-1].as_list()
    audit = clean_audit(runner)
    assert audit['maxima']['yaw_overshoot_rad'] <= 1e-9
    executed = max(abs(runner._pose_at(t).yaw) for t in np.arange(info['handover_s'], runner.elapsed, .005))
    assert executed <= 1e-9                                              # held 0: no turn toward the skipped 40-80 deg


def test_the_planned_candidates_are_bounded(tmp_path, monkeypatch):
    """5 mm legs ahead of a turning 0.5 m/s cruise whose inherited yaw rate is made unsynchronisable (every first
    interval with a start rate needs 4x its time, as test_a_join_whose_rotation_never_synchronises_brakes_then_starts):
    each of the 20+ candidates inside the stopping distance passes the cheap checks and fails in planning, so the search
    plans at most JOIN_REACHABLE_PLANS of them and brakes."""
    from activebench import motion_dynamics as MD
    original = MD.axis_profile

    def pinned(times, values, w_start, rate_limit, acc_limit, info=None):
        prof, need = original(times, values, w_start, rate_limit, acc_limit, info=info)
        return prof, ([max(need[0], 4.)] + list(need[1:]) if w_start != 0. and need else need)
    monkeypatch.setattr(MD, 'axis_profile', pinned)
    runner, clock = make_runner(tmp_path, V3)
    start(runner, clock, [(SegmentPath(runner.pose, P([6., 0., 0.], yaw=1.2)), 12.)], 'turning')
    advance(runner, clock, 1.5)
    points = dense_ahead(runner, .055, leg=.005, n=40, yaw=[1.2] * 40)
    info = start(runner, clock, polyline(runner, points), 'dense')
    reach = info['join_reachable']
    assert reach['candidates'] > MD.JOIN_REACHABLE_PLANS
    assert 0 < reach['plans'] <= MD.JOIN_REACHABLE_PLANS
    assert reach['budget_exhausted'] and reach['leg_work'] <= MD.JOIN_REACHABLE_LEG_WORK
    assert info['handover'] == 'brake_then_start' and info['infeasible_candidates'] == ['join', 'join_reachable']


def test_a_rotating_rest_preserves_waypoints_without_translation_direction(tmp_path, monkeypatch):
    """Without a translation tangent there is no evidence that a waypoint has been passed."""
    from activebench import motion_execution as ME
    runner, clock = make_runner(tmp_path, V3)
    a = runner.pose.copy()
    start(runner, clock, [(SegmentPath(a, P([.4, 0., 0.], yaw=1.)), 1.)], 'turning')
    advance(runner, clock, .6)
    start(runner, clock, [], 'hover')                                     # the stop: yaw brakes after the body rests
    while True:
        advance(runner, clock, .01)
        state = ME.motion_state(runner, runner.elapsed + V3.tau)
        if state.kind == 'chain' and abs(state.v) <= 1e-9 and state.path.rotating_at(state.local):
            break
    x0 = runner.pose.position[0]
    points = [P([x0 - .02 + .05 * i, 0., 0.], yaw=.5) for i in range(8)]
    original = ME._plan

    def refuse_own_start(runner_, stage, *, join=None, rotation=None):
        if rotation is not None and stage[0][0].target.as_list() == points[0].as_list():
            return None
        return original(runner_, stage, join=join, rotation=rotation)
    monkeypatch.setattr(ME, '_plan', refuse_own_start)
    info = start(runner, clock, polyline(runner, points), 'new')
    assert info['handover'] == 'brake_then_start', info['candidates_finish_s']
    assert info['join_reachable'] is None
    advance(runner, clock, 4.)
    assert runner.pose.as_list() == points[-1].as_list()
    clean_audit(runner)


# --- the candidate geometry (pure) -----------------------------------------------------------------------------------

def legs_of(points, start=None, duration=.1):
    start = points[0] if start is None else start
    out, a = [], start
    for b in points:
        out.append(Leg(SegmentPath(a, b), duration))
        a = b
    return out


def test_the_first_projection_never_takes_a_later_return_of_the_polyline():
    out_and_back = [np.array(p, float) for p in ([0., 0., 0.], [.3, 0., 0.], [.3, .3, 0.], [0., .3, 0.], [0., .01, 0.])]
    station, distance = first_projection([.05, 0., 0.], out_and_back)
    assert station == pytest.approx(.05) and distance == pytest.approx(0.)
    # the polyline starts moving away from (0, 0.02): its first local minimum is its start, not the return leg that
    # passes through the point (the global minimum, 0.97 m further along)
    station, distance = first_projection([0., .02, 0.], out_and_back)
    assert station == 0. and distance == pytest.approx(.02)


def test_candidates_stop_at_rest_corners_rotations_far_waypoints_and_before_the_goal():
    X, T = np.zeros(3), np.array([1., 0., 0.])
    behind = [P([-.2 + .05 * i, 0., 0.]) for i in range(10)]
    candidates, info = reachable_join_candidates(legs_of(behind, P([-.25, 0., 0.])), X, T, STOP_M, V3)
    # w_0..w_6 (stations up to 0.3 m = the projection 0.2 + 0.1 <= 0.312) are skippable; w_1..w_3 lie behind or at X
    assert info['skippable'] == 7 and candidates == [5, 6, 7]
    assert info['projection_station_m'] == pytest.approx(.2) and info['dropped'] == 4
    # the final waypoint is never skipped
    short = [P([-.05, 0., 0.]), P([-.02, 0., 0.])]
    assert reachable_join_candidates(legs_of(short, P([-.1, 0., 0.])), X, T, STOP_M, V3)[0] == []
    # a 90 deg corner ahead of the projection rests: the region ends there
    corner = [P([.02, 0., 0.]), P([.05, 0., 0.]), P([.05, .05, 0.]), P([.05, .1, 0.])]
    candidates, info = reachable_join_candidates(legs_of(corner, P([-.05, 0., 0.])), X, T, STOP_M, V3)
    assert info['skippable'] == 1 and candidates == [1]
    # waypoints beyond the declared cut distance d_max of the vehicle are never skipped (a far detour stays)
    detour = [P([0., .6, 0.]), P([.5, 0., 0.]), P([1., 0., 0.])]
    assert reachable_join_candidates(legs_of(detour, P([0., 0., 0.])), X, T, STOP_M, V3)[1]['skippable'] == 0
    # an in-place rotation leg rests at its waypoint: never skipped
    turn = [P([.02, 0., 0.]), P([.02, 0., 0.], yaw=1.), P([.07, 0., 0.], yaw=1.)]
    assert reachable_join_candidates(legs_of(turn, P([-.05, 0., 0.])), X, T, STOP_M, V3)[0] == []


def test_both_models_cross_the_protocol_boundary():
    from activebench.episode import AgentMotionModel
    for dynamics in (V2, V3):
        limits = embodiment_limits(AgentMotionModel(body_radius=.15), dynamics=dynamics)
        assert limits['motion_dynamics_model'] == dynamics.model


@pytest.mark.parametrize('relative', [
    [(.35, .15), (.65, 0.), (.70, 0.), (.75, 0.)],
    [(.25, .25), (.50, 0.), (.55, 0.), (.60, 0.)],
    [(.30, .30), (.55, .10), (.60, .10), (.65, .10)],
])
def test_forward_sidestep_and_rest_corner_are_executed(tmp_path, relative):
    """Reviewer sidestep probe: w0 is forward beyond stopping distance, although the old projection clamps to zero.
    Check the actual excursion, rather than merely a dynamics-limit audit (which missed the prototype defect)."""
    outcomes = []
    for dynamics in (V2, V3):
        runner, clock = make_runner(tmp_path, dynamics, dynamics.model)
        cruise(runner, clock)
        x = runner.pose.position[0]
        points = [P([x + dx, dy, 0.], yaw=.8 if i == 0 else 0.) for i, (dx, dy) in enumerate(relative)]
        info = start(runner, clock, polyline(runner, points), 'sidestep')
        rows = advance(runner, clock, 12.)
        reach = info['join_reachable']
        assert reach is None or not reach['chosen']
        assert max(p.position[1] for _, p in rows) >= relative[0][1] - .025
        assert max(p.yaw for _, p in rows) >= .78
        assert runner.pose.as_list() == points[-1].as_list()
        outcomes.append([(t, p.as_list()) for t, p in rows])
        clean_audit(runner)
    assert outcomes[0] == outcomes[1]


def test_explicit_leg_zero_rotation_finishes_before_translation(tmp_path):
    """Reviewer rotate_first: inherited rotation tail must not erase a commanded turn-in-place."""
    from activebench import motion_execution as ME
    outcomes = []
    for dynamics in (V2, V3):
        runner, clock = make_runner(tmp_path, dynamics, dynamics.model)
        start(runner, clock, [(SegmentPath(runner.pose, P([.4, 0., 0.], yaw=1.)), 1.)], 'turning')
        advance(runner, clock, .6)
        start(runner, clock, [], 'hover')
        for _ in range(400):
            advance(runner, clock, .01)
            now = ME.motion_state(runner, runner.elapsed)
            later = ME.motion_state(runner, runner.elapsed + dynamics.tau)
            if (later.kind == 'chain' and abs(later.v) <= 1e-12 and later.path.rotating_at(later.local)
                    and now.kind == 'chain' and abs(now.v) <= 1e-12
                    and np.allclose(now.pose.position, later.pose.position, atol=0., rtol=0.)):
                break
        else:
            pytest.fail('fixture did not reach rotation tail')
        pos = np.asarray(runner.pose.position)
        yaw = -.6
        points = [P(list(pos), yaw=yaw)] + [P([pos[0], pos[1] - .05 * i, 0.], yaw=yaw) for i in range(1, 9)]
        legs = polyline(runner, points)
        assert Leg(*legs[0]).kind == 'rotation'
        info = start(runner, clock, legs, 'rotate-first')
        rows = advance(runner, clock, 8.)
        moved = next(p for _, p in rows if np.linalg.norm(np.asarray(p.position) - pos) > 1e-3)
        assert moved.yaw == pytest.approx(yaw, abs=1e-6)
        assert info['join_reachable'] is None
        outcomes.append([(t, p.as_list()) for t, p in rows])
        clean_audit(runner)
    assert outcomes[0] == outcomes[1]


@pytest.mark.parametrize('yaw', [0., .7, 2.4])
def test_candidate_geometry_is_rigid_transform_equivariant(yaw):
    """The executed tangent, not world X or camera heading, defines signed lead."""
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    shift = np.array([3., -5., 2.])
    def transform(x):
        return rotation @ np.asarray(x) + shift
    for raw, expected in (([[-.1, 0., 0.], [-.05, 0., 0.], [.05, 0., 0.], [.15, 0., 0.]], True),
                          ([[.3, .2, 0.], [.5, 0., 0.], [.6, 0., 0.]], False)):
        points = [P(transform(x)) for x in raw]
        legs = legs_of(points, P(transform([-.15, 0., 0.])))
        candidates, _ = reachable_join_candidates(legs, shift, rotation @ np.array([1., 0., 0.]), STOP_M, V3)
        assert bool(candidates) is expected


def test_nontranslation_first_leg_and_forward_rest_corner_are_never_skipped():
    X, T = np.zeros(3), np.array([1., 0., 0.])
    for first in (P([0., 0., 0.]), P([0., 0., 0.], yaw=1.), P([.00005, 0., 0.])):
        points = [first, P([.05, 0., 0.]), P([.1, 0., 0.])]
        assert reachable_join_candidates(legs_of(points, P([0., 0., 0.])), X, T, STOP_M, V3)[0] == []
    # A forward mandatory corner stays even when its signed lead is within the stopping distance.
    points = [P([.02, 0., 0.]), P([.02, .1, 0.]), P([.1, .1, 0.])]
    assert reachable_join_candidates(legs_of(points, P([-.1, 0., 0.])), X, T, STOP_M, V3)[0] == []


def test_long_tail_is_refused_before_candidate_geometry_or_planning(tmp_path, monkeypatch):
    from activebench import motion_execution as ME
    from activebench.motion_dynamics import JOIN_REACHABLE_LEG_WORK
    runner, clock = make_runner(tmp_path, V3)
    cruise(runner, clock)
    state = ME.motion_state(runner, runner.elapsed)
    stage = polyline(runner, dense_ahead(runner, .025, n=JOIN_REACHABLE_LEG_WORK + 1))
    def forbidden(*args, **kwargs):
        pytest.fail('over-budget Q1 must not inspect or plan the tail')
    monkeypatch.setattr(ME, '_legs', forbidden)
    record, planned, _ = ME._join_reachable(runner, state, stage, join={'pose': state.pose})
    assert planned is None and record['plans'] == 0
    assert record['budget_exhausted'] and record['reason'] == 'geometry_work_budget'


def test_v2_remains_the_default_and_only_explicit_v3_enables_q1():
    assert MODEL == MODEL_V2 and MotionDynamics().model == MODEL_V2
    assert not MotionDynamics().join_reachable and V3.join_reachable
