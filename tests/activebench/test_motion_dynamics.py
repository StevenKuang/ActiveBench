"""motion.dynamics (jerk_limited_bspline_v2) primitives, pure numpy: the declaration, vertex classes, the B-spline
control polygon and its executed geometry, the per-piece speed planner, the rotation axes synchronised at the waypoints,
stops, G2 joins, profile admission, and the campaign / editor / episode declarations."""
import copy
import math
import time

import numpy as np
import pytest

from activebench.common.camera import CameraPose
from activebench.motion_dynamics import (CORNER_POLICY, MODEL, ChainPath, Leg, MotionDynamics, Profile1D, _stations,
                                         _two_phase, audit_segments, build_chain, chain_stop, change_distance,
                                         join_state, plan_chain, plan_items, profile_rejection, profile_stop, stop,
                                         stop_time_distance, velocity_change, vertex_class, waypoint_rates, within)
from activebench.runner import SegmentPath

P = CameraPose.from_xyz_yaw_pitch
DYN = MotionDynamics()


class Motion:
    speed, yaw_rate, pitch_rate = .5, math.pi / 3, math.pi / 3


M = Motion()
LIMITS = dict(v=.5, a=DYN.A, j=DYN.J, w=math.pi / 3, al=DYN.yaw_acceleration, wp=math.pi / 3,
              alp=DYN.pitch_acceleration)


def legs_of(points, yaws=None, pitches=None, speed=.5):
    legs = []
    for i, (a, b) in enumerate(zip(points, points[1:])):
        ya, yb = (0., 0.) if yaws is None else (yaws[i], yaws[i + 1])
        pa, pb = (0., 0.) if pitches is None else (pitches[i], pitches[i + 1])
        A, B = P(a, yaw=ya, pitch=pa), P(b, yaw=yb, pitch=pb)
        path = SegmentPath(A, B)
        dyaw = abs((yb - ya + math.pi) % (2 * math.pi) - math.pi)
        legs.append(Leg(path, max(path.length / speed, dyaw / M.yaw_rate, abs(pb - pa) / M.pitch_rate)))
    return legs


def corner(deg, L=1.):
    t = math.radians(deg)
    return legs_of([[0., 0., 0.], [L, 0., 0.], [L + L * math.cos(t), 0., L * math.sin(t)]])


def maxima(path, dt=1e-3):
    rows = [path.kinematics_t(t) for t in np.arange(0., path.duration, dt)]
    return dict(v=max(np.linalg.norm(r['velocity']) for r in rows), a=max(np.linalg.norm(r['acceleration']) for r in rows),
                j=max(np.linalg.norm(r['jerk']) for r in rows), w=max(abs(r['yaw_rate']) for r in rows),
                al=max(abs(r['yaw_acceleration']) for r in rows), wp=max(abs(r['pitch_rate']) for r in rows),
                alp=max(abs(r['pitch_acceleration']) for r in rows))


def assert_within_limits(path):
    found = maxima(path)
    over = {k: found[k] / LIMITS[k] for k in LIMITS if found[k] > LIMITS[k] * (1. + 1e-6)}
    assert not over, over


# --- declaration ------------------------------------------------------------------------------------------------

def test_declaration_defaults_exact_keys_and_ranges():
    block = DYN.declaration()
    assert block['model'] == MODEL and block['corner']['policy'] == CORNER_POLICY
    assert MotionDynamics.from_dict(block) == DYN
    assert (DYN.A, DYN.J, DYN.tau, DYN.e_max, DYN.d_max, DYN.beta) == (5., 10., .1, .03, .5, .5)
    assert DYN.delta_max == pytest.approx(math.radians(60.))
    bad = [dict(block, extra=1), {k: v for k, v in block.items() if k != 'model'}, dict(block, model='jerk_limited_time_warp_v1'),
           {k: v for k, v in block.items() if k != 'corner'}, dict(block, corner=dict(block['corner'], policy='circle')),
           dict(block, corner={k: v for k, v in block['corner'].items() if k != 'policy'}),
           dict(block, corner=dict(block['corner'], radius=.1)), dict(block, max_jerk_m_s3=True),
           dict(block, max_acceleration_m_s2=float('nan')), dict(block, max_acceleration_m_s2=.1),
           dict(block, control_delay_s=-.01), dict(block, corner=dict(block['corner'], max_deviation_m=0.)),
           dict(block, corner=dict(block['corner'], max_cut_distance_m=6.)),
           dict(block, corner=dict(block['corner'], max_deflection_deg=121.)),
           dict(block, corner=dict(block['corner'], geometric_budget_fraction=1.))]
    for payload in bad:
        with pytest.raises(ValueError):
            MotionDynamics.from_dict(payload)
    assert MotionDynamics.from_dict(dict(block, corner=dict(policy=CORNER_POLICY))) == DYN   # corner defaults
    assert MODEL == 'jerk_limited_bspline_v2'
    with pytest.raises(ValueError, match='jerk_limited_bspline_v1 is retired.*declare jerk_limited_bspline_v2'):
        MotionDynamics.from_dict(dict(block, model='jerk_limited_bspline_v1'))


def test_derived_receipt_values():
    receipt = DYN.to_dict(speed=.5, yaw_rate=math.pi / 3)
    stop_ = receipt['stop_from_max_speed']
    assert stop_['time_s'] == pytest.approx(.547214, abs=1e-6) and stop_['distance_m'] == pytest.approx(.161803, abs=1e-6)
    angular = receipt['angular_stop_from_max_rate']
    assert angular['time_s'] == pytest.approx(2.1) and angular['angle_deg'] == pytest.approx(66.)
    caps = receipt['corner_caps_two_1m_legs']
    assert caps['30_deg']['corner_cap_m_s'] == pytest.approx(.5) and caps['45_deg']['corner_cap_m_s'] == pytest.approx(.5)
    assert caps['60_deg']['corner_cap_m_s'] == pytest.approx(.3404, abs=1e-3)
    assert caps['30_deg']['duration_s'] == pytest.approx(4.431, abs=2e-3)


# --- vertex classes ----------------------------------------------------------------------------------------------

def test_vertex_classes():
    straight = legs_of([[0, 0, 0], [1, 0, 0], [2, 0, 0]])
    assert vertex_class(*straight, DYN) == 'merge'
    assert vertex_class(*corner(45), DYN) == 'blend'
    assert vertex_class(*corner(61), DYN) == 'rest'
    sloped = legs_of([[0, 0, 0], [1, 0, 0], [2, 0, 0]], yaws=[0., 0., .5])
    assert vertex_class(*sloped, DYN) == 'blend'                     # a rotation-only transition blends
    turn = Leg(SegmentPath(P([1, 0, 0]), P([1, 0, 0], yaw=1.)), 1.)
    assert turn.kind == 'rotation' and vertex_class(straight[0], turn, DYN) == 'rest'
    nudge = Leg(SegmentPath(P([1, 0, 0]), P([1 + 5e-5, 0, 0])), .05)
    assert nudge.kind == 'micro' and vertex_class(straight[0], nudge, DYN) == 'rest'
    dwell = Leg(SegmentPath(P([1, 0, 0]), P([1, 0, 0])), .05)
    assert dwell.kind == 'zero'
    no_blend = MotionDynamics(corner_max_deflection_deg=0.)
    assert vertex_class(*corner(10), no_blend) == 'rest' and vertex_class(*straight, no_blend) == 'merge'


# --- control polygon and geometry --------------------------------------------------------------------------------

def test_insertion_cases():
    assert _stations(1., .2, .2) == [.2, .4, .6, .8]
    assert _stations(1., .3, .4) == pytest.approx([.3, .6])
    assert _stations(1., .6, .5) == [.5]
    assert _stations(.05, .05, .05) == []                    # dense: no insertion
    assert _stations(.05, .045, .05) == []                   # within the dense tolerance (0.25 L)


def test_phantom_ends_rest_exactly_with_zero_curvature():
    geometry = build_chain(corner(45), DYN, M)
    start, target = geometry.pose_s(0.), geometry.pose_s(geometry.S)
    assert start.as_list() == P([0, 0, 0]).as_list()
    assert target.as_list() == corner(45)[-1].path.target.as_list()
    T, p_ss, *_ = geometry.derivatives_s(0.)
    assert np.allclose(T, [1, 0, 0]) and np.allclose(p_ss, 0.)


def test_straight_parts_are_exact_with_the_commanded_rotation_and_the_corner_stays_within_e_max():
    legs = legs_of([[0, 0, 0], [1, 0, 0], [1 + math.cos(math.radians(45)), 0, math.sin(math.radians(45))]],
                   yaws=[0., .6, 1.])
    geometry = build_chain(legs, DYN, M)
    g = geometry.vertex_g[1]
    for s in np.linspace(0., 1. - 2 * g - 1e-6, 50):
        pose = geometry.pose_s(s)
        exact = legs[0].path.pose_at(s / 1.)
        assert np.allclose(pose.position, exact.position, atol=1e-12)
        assert pose.yaw == pytest.approx(exact.yaw, abs=1e-12) and pose.pitch == pytest.approx(exact.pitch, abs=1e-12)
    samples = np.array([geometry.pose_s(s).position for s in np.linspace(0., geometry.S, 2001)])
    lines = [(legs[0].path.start.position, legs[0].path.target.position), (legs[1].path.start.position, legs[1].path.target.position)]

    def distance(p):
        return min(np.linalg.norm(p - (a + np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1) * (b - a))) for a, b in lines)
    assert max(distance(p) for p in samples) <= DYN.e_max + 1e-9
    assert geometry.max_deviation() == pytest.approx(max(distance(p) for p in samples), abs=2e-4)


def test_random_polylines_keep_e_max_and_every_limit():
    rng = np.random.default_rng(7)
    for _ in range(8):
        points = np.cumsum(rng.uniform(-.5, .5, (6, 3)), axis=0)
        legs = legs_of(list(points), yaws=list(rng.uniform(-3, 3, 6)), pitches=list(rng.uniform(-.6, .3, 6)))
        items, stats = plan_items(legs, DYN, M)
        assert stats['deviation_m'] <= DYN.e_max + 1e-9
        for kind, path, _ in items:
            if kind != 'dwell':
                assert_within_limits(path)
        assert items[-1][1].target.as_list() == legs[-1].path.target.as_list()


def test_dense_polylines_get_no_insertions_and_stay_smooth():
    R = .57
    dpsi = .05 / R
    ang = np.arange(int(round((math.pi / 2) / dpsi)) + 1) * dpsi
    legs = legs_of(list(np.stack([R * np.sin(ang), 0 * ang, R * (1 - np.cos(ang))], 1)))
    geometry = build_chain(legs, DYN, M)
    assert geometry.max_deviation() < 2e-3
    curved = [seg for seg in geometry.segs if seg[0] == 'curved']
    assert len(curved) == len(legs) and len(geometry.pieces) <= 4      # vertices are the control points; merged
    items, _ = plan_items(legs, DYN, M)
    assert items[0][2] == pytest.approx(3.008, abs=.02)                # design calculation: 2.999 s


def test_rotation_axes_are_c1_and_pass_every_waypoint_when_the_translation_does():
    """v2: yaw and pitch are their own axes, C1 in executed time (angular jerk is not declared, so the acceleration may
    step), each reaching its commanded waypoint value exactly when the translation passes that waypoint's sync station
    (on the commanded line there: a straight segment), within the angular limits; the translation stays G2."""
    legs = legs_of([[0, 0, 0], [1, 0, 0], [1.7, 0, .7], [2.3, .2, 1.2]], yaws=[0., .5, 1.2, .9],
                   pitches=[0., .2, -.1, .1])
    items, _ = plan_items(legs, DYN, M)
    [(kind, path, _)] = items
    assert kind == 'chain' and len(path.sync_t) == len(legs) + 1
    yaw, pitch = 0., 0.
    for k, t in enumerate(path.sync_t):
        if k:
            yaw, pitch = yaw + legs[k - 1].dyaw, pitch + legs[k - 1].dpitch
        state = path.kinematics_t(t)
        assert state['yaw'] == pytest.approx(yaw, abs=1e-12) and state['pitch'] == pytest.approx(pitch, abs=1e-12)
        assert state['s'] == pytest.approx(path.geometry.sync_s[k], abs=1e-9)
        if 0 < k < len(legs):
            a, b = path.kinematics_t(t - 1e-9), path.kinematics_t(t + 1e-9)
            assert abs(a['yaw_rate'] - b['yaw_rate']) < 1e-6 and abs(a['pitch_rate'] - b['pitch_rate']) < 1e-6
    for knot in path.knot_times():
        a, b = path.kinematics_t(knot - 1e-7), path.kinematics_t(knot + 1e-7)
        assert np.linalg.norm(a['acceleration'] - b['acceleration']) < 1e-4
        assert abs(a['yaw_rate'] - b['yaw_rate']) < 1e-5 and abs(a['pitch_rate'] - b['pitch_rate']) < 1e-5
    assert _audit_one(path)['violations'] == []
    assert path.target.as_list() == legs[-1].path.target.as_list()


def test_waypoint_rates_and_the_two_phase_interval():
    """The interval profile of least peak acceleration covers d in h from w0 to w1 (integrated), and the waypoint rates
    reproduce samples of a constant-acceleration profile, vanish at a reversal and never reverse inside an interval."""
    rng = np.random.default_rng(11)
    for _ in range(300):
        w0, w1, h = float(rng.uniform(-1, 1)), float(rng.uniform(-1, 1)), float(rng.uniform(.01, 2.))
        d = float(rng.uniform(-1, 1))
        alpha, x, a1, a2 = _two_phase(w0, w1, d, h)
        prof = Profile1D(0., w0, 0.)
        prof.append(x, 0., a1)
        prof.append(h - x, 0., a2)
        q, v, _ = prof.end
        assert q == pytest.approx(d, abs=1e-12 * max(1., abs(d))) and v == pytest.approx(w1, abs=1e-12)
        assert abs(a1) == pytest.approx(alpha) and max(abs(a1), abs(a2)) <= alpha * (1. + 1e-12)
        assert alpha >= abs(w1 - w0) / h * (1. - 1e-12)
    times = [0., .1, .25, .3, .5]
    values = [.5 * .7 * t * t for t in times]                       # constant acceleration 0.7 from rest
    assert waypoint_rates(times, values, 0.)[1:-1] == pytest.approx([.7 * t for t in times[1:-1]], abs=1e-12)
    w = waypoint_rates([0., 1., 2., 3.], [0., 1., .5, 2.], 0.)
    assert w[1] == 0. and w[2] == 0.                                # extrema of the commanded values
    w = waypoint_rates([0., 1., 2., 3.], [0., 1., 1.01, 2.], 0.)
    assert 0. < w[1] <= .02 + 1e-12 and 0. < w[2] <= .02 + 1e-12     # never more than twice the slower mean rate


# --- speed planner -----------------------------------------------------------------------------------------------

def test_plan_chain_property_grid():
    rng = np.random.default_rng(3)
    for _ in range(60):
        n = rng.integers(1, 5)
        pieces = [(float(rng.uniform(.05, 1.)), float(rng.uniform(.1, .5)), float(rng.uniform(.5, 5.)),
                   float(rng.uniform(2., 10.))) for _ in range(n)]
        v_in = float(rng.uniform(0., pieces[0][1]))
        prof = plan_chain(pieces, v_in, 0.)
        if prof is None:
            continue
        assert prof.end[0] == pytest.approx(sum(p[0] for p in pieces), abs=1e-9) and prof.end[1] == 0.
        t = np.linspace(0., prof.duration, 400)
        q = [prof.state(x)[0] for x in t]
        assert np.all(np.diff(q) >= -1e-12)
        bounds = np.cumsum([0.] + [p[0] for p in pieces])
        for x in t:
            s, v, a, j = prof.state(x)
            k = min(int(np.searchsorted(bounds, s, side='right')) - 1, n - 1)
            Q, c, A, J = pieces[k]
            assert v <= max(c, v_in) * (1. + 1e-9) + 1e-12 and abs(a) <= A * (1. + 1e-9) + 1e-12
            assert abs(j) <= J * (1. + 1e-9) + 1e-12


def test_reference_times():
    straight = plan_items(legs_of([[0, 0, 0], [1, 0, 0]]), DYN, M)[0]
    assert straight[0][2] == pytest.approx(2.447214, abs=1e-6)
    assert plan_items(legs_of([[0, 0, 0], [2, 0, 0]]), DYN, M)[0][0][2] == pytest.approx(4.447214, abs=1e-6)
    durations = {deg: sum(i[2] for i in plan_items(corner(deg), DYN, M)[0]) for deg in (30, 45, 60, 75, 90)}
    assert durations[30] == pytest.approx(4.431, abs=3e-3) and durations[45] == pytest.approx(4.414, abs=3e-3)
    assert durations[60] < 2 * 2.447214 and durations[75] == durations[90] == pytest.approx(2 * 2.447214, abs=1e-6)
    turn = plan_items([Leg(SegmentPath(P([0, 0, 0]), P([0, 0, 0], yaw=math.pi / 2)), 1.5)], DYN, M)[0]
    assert turn[0][0] == 'rotation' and turn[0][2] == pytest.approx(2 * math.sqrt((math.pi / 2) / DYN.yaw_acceleration))


def test_stop_primitives():
    t, d, peak = stop_time_distance(.5, DYN.A, DYN.J)
    assert (t, d, peak) == pytest.approx((.447214, .111803, 2.236068), abs=1e-6)
    pieces = stop(.5, 0., DYN.A, DYN.J)
    prof = Profile1D(0., .5, 0.)
    prof.extend(pieces)
    assert prof.end[0] == pytest.approx(d) and prof.end[1] == pytest.approx(0., abs=1e-12)
    assert change_distance(.1, .4, DYN.A, DYN.J) == change_distance(.4, .1, DYN.A, DYN.J)


def test_chain_stops_respect_each_piece_and_end_at_rest_on_the_path():
    path = plan_items(corner(45), DYN, M)[0][0][1]
    for t in np.linspace(0., path.duration, 41)[1:-1]:
        stop_path = path.stop_from(t, DYN)
        if stop_path is None:
            continue
        assert stop_path.prof.end[1] == 0. and stop_path.prof.end[0] <= path.geometry.S + 1e-12
        s_now = path.s_state(t)[0]
        assert stop_path.prof.end[0] <= path.prof.end[0] + 1e-12 and stop_path.prof.end[0] >= s_now
        if stop_path.duration > 2e-3:
            assert_within_limits(stop_path)
    # straight: the closed form
    straight = plan_items(legs_of([[0, 0, 0], [3, 0, 0]]), DYN, M)[0][0][1]
    t = straight.prof.time_at(1.5)
    assert straight.stop_from(t, DYN).length == pytest.approx(stop_time_distance(.5, DYN.A, DYN.J)[1], abs=1e-9)


def test_stops_from_every_state_of_a_deceleration_into_a_curved_piece():
    """Review fix 1: on the last jerk ramp of a deceleration into a piece junction the extent that only zeroes the
    acceleration equals the remaining piece length up to the plan's settle drift (~1e-9 m); every such stop plans
    (it used to raise 'stop cannot zero its acceleration inside the committed piece') and stays within the limits."""
    t50 = math.radians(50)
    n, R = 30, .57
    arc = [[R * math.sin(k * math.pi / 2 / n), 0., R - R * math.cos(k * math.pi / 2 / n)] for k in range(n + 1)]
    paths = [plan_items(legs_of([[0, 0, 0], [1, 0, 0], [1 + math.cos(t50), 0, math.sin(t50)]], yaws=[0, 0, .6]),
                        DYN, M)[0][0][1],
             plan_items(corner(47.5), DYN, M)[0][0][1], plan_items(corner(60.), DYN, M)[0][0][1],
             plan_items(legs_of(arc, yaws=[k * .05 for k in range(n + 1)]), DYN, M)[0][0][1]]
    states = 0
    for path in paths:
        geometry = path.geometry
        for k in range(1, len(geometry.pieces)):
            t_junction = path.prof.time_at(geometry.pieces[k][0])
            for t in np.arange(max(0., t_junction - .12), t_junction, 2e-4):
                _, v, a, j = path.s_state(t)
                if not (a < 0. and j > 0.):        # the final +J ramp that brings a to 0 at the junction
                    continue
                states += 1
                stop_path = path.stop_from(t, DYN)
                assert stop_path.prof.end[1] == 0. and stop_path.prof.end[0] <= geometry.S + 1e-12
                if states % 25 == 0 and stop_path.duration > 2e-3:
                    assert_within_limits(stop_path)
    assert states > 500


def test_g2_joins_and_their_feasibility():
    base = plan_items(legs_of([[-3, 0, 0], [3, 0, 0]]), DYN, M)[0][0][1]
    t_h = base.prof.time_at(3.)
    state = join_state(base, t_h)

    def join(deg, cap_time=2.):
        target = P([math.cos(math.radians(deg)), 0., math.sin(math.radians(deg))])
        return plan_items([Leg(SegmentPath(state['pose'], target), cap_time)], DYN, M, join=state)
    collinear = join(0.)
    path = collinear[0][0][1]
    assert not any(p[5] for p in path.geometry.pieces)                       # straight continuation
    joined = join(15.)
    path = joined[0][0][1]
    k0, kb = path.kinematics_t(0.), base.kinematics_t(t_h)
    assert np.linalg.norm(k0['velocity'] - kb['velocity']) < 1e-12
    assert np.linalg.norm(k0['acceleration'] - kb['acceleration']) < 1e-12
    assert 0. < joined[1]['join_max_deviation_m'] < .1
    assert_within_limits(path)
    assert join(45.) is None                                                 # 0.5 m/s is above that join's cap
    assert join(61.) is None                                                 # beyond the declared deflection


@pytest.mark.parametrize('split', [False, True])
def test_a_join_onto_a_short_run_ends_exactly_on_its_target(split):
    """Review fix 2: the join filter drops control points up to run station 2.5 g0; on a short run (1/3 < S < 2/3 m)
    that included the point the end phantom was reflected from, so B(1) missed V_n by up to 1.3 cm and the executed
    pose jumped to the target at the command end."""
    base = plan_items(legs_of([[-3, 0, 0], [3, 0, 0]]), DYN, M)[0][0][1]
    state = join_state(base, base.prof.time_at(3.))                      # cruising at 0.5 m/s
    here = state['pose'].position
    u = np.array([math.cos(math.radians(3.)), 0., math.sin(math.radians(3.))])
    for L in (.34, .4, .45, .55, .6, .66):
        target = P(list(here + L * u))
        if split:                                                         # two collinear legs (one merged line)
            mid = P(list(here + .5 * L * u))
            legs = [Leg(SegmentPath(state['pose'], mid), L), Leg(SegmentPath(mid, target), L)]
        else:
            legs = [Leg(SegmentPath(state['pose'], target), 2. * L)]
        items, stats = plan_items(legs, DYN, M, join=state)
        path = items[0][1]
        geometry = path.geometry
        assert np.linalg.norm(geometry.pose_s(geometry.S - 1e-9).position - target.position) <= 1e-6, L
        assert np.linalg.norm(path.pose_at(1. - 1e-7).position - path.pose_at(1.).position) <= 1e-6, L
        assert stats['join_max_deviation_m'] <= L * math.sin(math.radians(3.)) / 4., L     # momentum only
        assert_within_limits(path)


def test_the_audit_reports_a_pose_jump_inside_a_segment():
    from activebench.realtime_runner import _Segment

    class Jumping:
        start, target, length = P([0., 0., 0.]), P([.2, 0., 0.]), .2

        def pose_at(self, fraction):
            return P([.1 * fraction if fraction < 1. else .2, 0., 0.])
    audit = audit_segments([_Segment(0., 1., 1., Jumping(), 'c')], DYN, M, 2.)
    [jump] = [v for v in audit['violations'] if v['quantity'] == 'endpoint_continuity']
    assert jump['time_s'] == 1. and jump['position_jump_m'] == pytest.approx(.1, abs=1e-6)
    assert audit['schema'] == 'activebench_motion_dynamics_audit_v5'
    for key in ('corner_deviation_m', 'join_deviation_m', 'join_deviation_beyond_first_leg_m'):
        assert audit['maxima'][key] == 0.


def test_a_join_from_an_accelerating_state_never_exceeds_the_speed_limit_or_the_curved_cap():
    """Review fix 3: a G2 join's first (curved) piece ramps a_in to zero at its own tangential jerk J_t < J, so the
    speed peaks at v_in + a_in |a_in| / (2 J_t); a join whose peak exceeds the piece's dynamic cap (here the 0.5 m/s
    speed limit) is infeasible (the runner then brakes first)."""
    base = plan_items(legs_of([[0, 0, 0], [3, 0, 0]]), DYN, M)[0][0][1]
    feasible = 0
    for t in np.arange(.05, .9, .05):
        state = join_state(base, float(t))
        here = state['pose'].position
        for deg in (2., 5., 8., 10., 15., 20.):
            r = math.radians(deg)
            target = P(list(here + np.array([math.cos(r), 0., math.sin(r)])))
            joined = plan_items([Leg(SegmentPath(state['pose'], target), 2.)], DYN, M, join=state)
            if joined is None:
                continue
            feasible += 1
            path = joined[0][0][1]
            first = path.geometry.plan_pieces()[0]
            peak = max(np.linalg.norm(path.kinematics_t(tt)['velocity']) for tt in np.arange(0., path.duration, 2e-3))
            assert peak <= M.speed * (1. + 1e-6), (t, deg, peak)
            if first[4]:
                assert peak <= first[5] * (1. + 1e-6), (t, deg, peak, first[5])
    assert feasible >= 30          # gentle joins at cruise (a = 0) and late in the ramp stay feasible


def test_takeoff_catalog_admission_and_profile_stops():
    from activebench.realtime_takeoff import ALL_PROFILE_IDS, TakeoffPath, get_profile
    for name in ALL_PROFILE_IDS:
        assert profile_rejection(get_profile(name), DYN) is None, name
    assert profile_rejection(get_profile('takeoff_020m_4s_cw_v1'),
                             MotionDynamics(max_yaw_acceleration_deg_s2=10.)) == 'takeoff_dynamics_incompatible'
    base = TakeoffPath(P([0, 0, 0]), 'vertical_cycle_100_040_4s_cw_v1')
    for sigma in np.arange(2.05, 8., .35):
        stop_path, rest = profile_stop(base, sigma, DYN)
        if stop_path is None:
            continue
        rows = [stop_path.kinematics_t(t) for t in np.arange(0., stop_path.duration, 2e-3)]
        assert max(np.linalg.norm(r['acceleration']) for r in rows) <= DYN.A
        assert max(abs(r['yaw_acceleration']) for r in rows) <= DYN.yaw_acceleration * (1. + 1e-6)
        assert stop_path.sprof.end[1] == pytest.approx(0., abs=1e-9) or stop_path.mode == 'follow_profile_to_rest'


def test_stops_during_vertical_strokes_are_rate_stops_within_the_limits():
    """Review fix 4: at low stroke speed the largest A_sigma = (A - lin2) / lin1 left a negative jerk budget
    (J - lin3 - 3 lin2 A_sigma) / lin1, so lease ends, cancels and look-ahead stops during lift strokes followed the
    profile for up to 4 s; the split budget makes the rate stop feasible wherever the profile has jerk headroom."""
    from activebench.realtime_takeoff import (VERTICAL_ONLY_PROFILE_ID, VERTICAL_X4_PROFILE_ID, TakeoffPath,
                                              TakeoffReturnPath, TakeoffReturnProfile)
    bases = [TakeoffPath(P([0, 0, 0]), VERTICAL_ONLY_PROFILE_ID), TakeoffPath(P([0, 0, 0]), VERTICAL_X4_PROFILE_ID),
             TakeoffReturnPath(P([0, 0, 0]), TakeoffReturnProfile.for_delta(-.4, .5)),
             TakeoffReturnPath(P([0, 0, 0]), TakeoffReturnProfile.for_delta(-1., .5))]
    stops = 0
    for base in bases:
        for sigma in np.arange(.05, base.profile.duration_s, .05):
            stop_path, _ = profile_stop(base, float(sigma), DYN)
            if stop_path is None:
                continue
            stops += 1
            # following the profile is only left where its next rest is nearer than the rate stop (<= 0.05 s here)
            assert stop_path.mode == 'jerk_limited_rate_stop' or stop_path.duration <= .1, \
                (base.profile, sigma, stop_path.duration)
            assert stop_path.duration <= 1.
            dt = 1e-3
            rows = [stop_path.kinematics_t(t) for t in np.arange(0., stop_path.duration, dt)]
            acc = np.array([r['acceleration'] for r in rows])
            assert np.linalg.norm(acc, axis=1).max() <= DYN.A
            if len(acc) > 2:
                assert (np.linalg.norm(np.diff(acc, axis=0), axis=1) / dt).max() <= DYN.J * 1.02
    assert stops > 300


def test_performance_budgets():
    legs = legs_of([[0.1 * i, 0., 0.05 * math.sin(i)] for i in range(21)])
    started = time.perf_counter()
    items, _ = plan_items(legs, DYN, M)
    build = time.perf_counter() - started
    path = items[0][1]
    times = np.linspace(0., path.duration, 400)
    started = time.perf_counter()
    for t in times:
        path.pose_at(t / path.duration)
    pose = (time.perf_counter() - started) / len(times)
    # generous CPU-test ceilings
    assert build < .1 and pose < 5e-4


# --- campaign, editor and episode declarations ---------------------------------------------------------------------

def test_campaign_scenes_episodes_and_editor_declare_the_dynamics(tmp_path):
    from pathlib import Path
    import yaml
    from activebench.episode import EpisodeSpec
    from campaign_editor.backends.activebench.document import DYNAMICS_CONSTRAINTS, _dynamics_declaration
    root = Path(__file__).resolve().parents[2]
    project = yaml.safe_load((root / 'configs/campaign/default.yaml').read_text())
    # The default campaign is the constant-rate platform since 2026-11-10: no dynamics constraints, no
    # motion.dynamics, whole-action rejection, anchored motion for every method. The editor still declares the
    # dynamics for a document that carries the constraints.
    for scene in project['scenes']:
        assert not DYNAMICS_CONSTRAINTS & set(scene['constraints'])
        assert 'dynamics' not in scene['config']['motion']
        assert _dynamics_declaration(dict(scene['constraints'], max_acceleration_m_s2=5.0, max_jerk_m_s3=10.0,
            control_delay_s=0.1, max_yaw_acceleration_deg_s2=30.0, max_pitch_acceleration_deg_s2=30.0,
            corner_max_deviation_m=0.03, corner_max_cut_distance_m=0.5, corner_max_deflection_deg=60.0,
            corner_geometric_budget_fraction=0.5)) == DYN.declaration()
    episodes = sorted(root.glob('scenes/*/episodes/*__s0.yaml'))
    assert len(episodes) == 24   # six packaged scenes (four default, two extension) x D0-D3
    for path in episodes + [root / 'configs/activebench/apartment_dynamic.yaml',
                            root / 'configs/activebench/apartment_1_d0_anchored.yaml']:
        payload = yaml.safe_load(path.read_text())
        assert 'dynamics' not in payload['motion'], path
        assert payload['episode']['collision_response'] == 'reject_whole_action_v1', path
        assert payload['episode']['realtime']['anchor_motion_policy'] == 'anchored', path
        assert payload['motion']['pitch_enforcement'] == 'saturate_v1', path    # executes to the declared bounds
        assert not {'collision_lookahead_s', 'collision_reaction_s', 'collision_brake_decel_m_s2'} & set(payload['episode']), path
        EpisodeSpec.from_dict(payload)


def test_editor_dynamics_group_is_all_or_none_and_exports(tmp_path):
    from activebench.editor.document import compile_scene, new_project, validate_project
    from campaign_editor.backends.activebench.document import DYNAMICS_CONSTRAINTS
    stage = tmp_path / 'stage.glb'
    stage.write_bytes(b'fixture')
    config = dict(habitat=dict(scene_path=str(stage), width=64, height=48, hfov=75.),
                  campaign=dict(scene='room', difficulty='d0', protocol='p'), seed=0, trajectory_seed=0,
                  start_pose=[0., 1., 0., 0., 0.], motion=dict(speed=.5, yaw_rate_deg=60., pitch_rate_deg=60.),
                  episode=dict(clock_mode='realtime_wall_v1', max_sim_time=2., capture_cost=0., reconstruction_interval=.1,
                               stream_observations=True, collision='none', realtime=dict(scheduling='overlap')),
                  imu=dict(frequency=100.), distractors=[], humans=[])
    project = new_project([config])
    scene = project['scenes'][0]
    assert DYNAMICS_CONSTRAINTS <= set(scene['constraints'])                  # new imports declare the defaults
    payload = compile_scene(project, scene['id'], 'd0', tmp_path / 'tracks')
    assert payload['motion']['dynamics'] == DYN.declaration()
    partial = copy.deepcopy(project)
    partial['scenes'][0]['constraints'].pop('max_jerk_m_s3')
    with pytest.raises(ValueError, match='all or none'):
        validate_project(partial)
    bad = copy.deepcopy(project)
    bad['scenes'][0]['constraints']['corner_geometric_budget_fraction'] = 1.
    with pytest.raises(ValueError):
        validate_project(bad)
    old = copy.deepcopy(project)
    for key in DYNAMICS_CONSTRAINTS:
        old['scenes'][0]['constraints'].pop(key)
    assert 'dynamics' not in compile_scene(old, scene['id'], 'd0', tmp_path / 'tracks2')['motion']


def test_editor_declares_dynamics_only_for_scenes_that_can_execute_them(tmp_path):
    """Review fix 9: an import of a sync_wall / navmesh config got the dynamics defaults, validated, and then failed at
    export ('motion.dynamics requires realtime_wall_v1'); such imports now get no group (unless the config already
    declares one), and validate_project names the conflict before export."""
    from activebench.editor.document import compile_scene, new_project, validate_project
    from campaign_editor.backends.activebench.document import DYNAMICS_CONSTRAINTS
    stage = tmp_path / 'stage.glb'
    stage.write_bytes(b'fixture')

    def config(**episode):
        return dict(habitat=dict(scene_path=str(stage), width=64, height=48, hfov=75.),
                    campaign=dict(scene='room', difficulty='d0', protocol='p'), seed=0, trajectory_seed=0,
                    start_pose=[0., 1., 0., 0., 0.], motion=dict(speed=.5, yaw_rate_deg=60., pitch_rate_deg=60.),
                    episode=dict(dict(max_sim_time=2., capture_cost=0., reconstruction_interval=.1, collision='none'),
                                 **episode),
                    imu=dict(frequency=100.), distractors=[], humans=[])
    realtime = dict(clock_mode='realtime_wall_v1', stream_observations=True, realtime=dict(scheduling='overlap'))
    for source in (config(), config(clock_mode='sync_wall'), config(clock_mode='motion_only'),
                   config(**dict(realtime, collision='navmesh'))):
        project = new_project([source])
        scene = project['scenes'][0]
        assert not DYNAMICS_CONSTRAINTS & set(scene['constraints'])
        assert 'dynamics' not in compile_scene(project, scene['id'], 'd0', tmp_path / 'plain')['motion']
        ticked = copy.deepcopy(project)
        ticked['scenes'][0]['constraints'].update(new_project([config(**realtime)])['scenes'][0]['constraints'])
        assert DYNAMICS_CONSTRAINTS <= set(ticked['scenes'][0]['constraints'])
        with pytest.raises(ValueError, match='motion dynamics constraints (require clock_mode realtime_wall_v1|do not '
                                             'support navmesh)'):
            validate_project(ticked)
    declared = config(clock_mode='sync_wall')
    declared['motion']['dynamics'] = DYN.declaration()          # an imported block is kept, and named as the conflict
    with pytest.raises(ValueError, match='require clock_mode realtime_wall_v1 .this scene uses sync_wall'):
        new_project([declared])
    assert DYNAMICS_CONSTRAINTS <= set(new_project([config(**realtime)])['scenes'][0]['constraints'])


def test_campaign_plan_refuses_cells_the_dynamics_episode_would_refuse(tmp_path):
    """Review fix 7: plan_campaign froze reject_whole_action_v1 / navmesh / brake != A cells over dynamics episodes,
    and every cell then failed at runner start (EpisodeSpec cross-checks); the effective cells are now validated."""
    from pathlib import Path
    import yaml
    from activebench.realtime_campaign import plan_campaign
    root = Path(__file__).resolve().parents[2]
    path = root / 'scenes/apartment_1/episodes/apartment_1__d0__s0.yaml'
    payload = yaml.safe_load(path.read_text())
    # the default campaign is constant-rate since 2026-11-10: declare the dynamics on the packaged episode here
    assert 'dynamics' not in payload['motion'] and payload['episode']['collision_response'] == 'reject_whole_action_v1'
    payload['motion']['dynamics'] = DYN.declaration()
    payload['motion'].pop('pitch_enforcement')   # saturate_v1 belongs to the constant-rate executor (or v4)
    payload['episode'].update(collision_response='lookahead_stop_v1', collision_lookahead_s=1., collision_reaction_s=.3,
                              collision_brake_decel_m_s2=DYN.A)
    assert payload['episode']['collision'] == 'swept3d_v1'

    def plan(source, response):
        return plan_campaign([('apartment_1__d0__s0', path, source)],
                             {'random': dict(agent='random', options={}, environment='inline')}, tmp_path / 'campaign',
                             habitat_python='/usr/bin/python3', ros_python='/usr/bin/python3', sources={'stub': 1},
                             collision_response=response)
    assert plan(payload, 'lookahead_stop_v1')['motion_dynamics']['model'] == MODEL
    assert plan(payload, 'prefix_cutoff_v1')['cells'][0]['config']['episode']['collision_response'] == 'prefix_cutoff_v1'
    with pytest.raises(ValueError, match='apartment_1__d0__s0__random.*reject_whole_action_v1'):
        plan(payload, 'reject_whole_action_v1')
    navmesh = copy.deepcopy(payload)
    navmesh['episode'].update(collision='navmesh', collision_response='prefix_cutoff_v1')
    for key in ('collision_config', 'collision_lookahead_s', 'collision_reaction_s', 'collision_brake_decel_m_s2'):
        navmesh['episode'].pop(key, None)
    with pytest.raises(ValueError, match='navmesh'):
        plan(navmesh, None)
    brake = copy.deepcopy(payload)
    brake['episode'].update(collision_response='prefix_cutoff_v1', collision_brake_decel_m_s2=2.5)
    assert plan(brake, None)                                  # prefix cut-off ignores the brake deceleration
    with pytest.raises(ValueError, match='must equal'):
        plan(brake, 'lookahead_stop_v1')                      # the forced look-ahead would keep the 2.5 brake


def test_campaign_plan_declares_one_dynamics_block():
    from activebench.realtime_campaign import (LOOKAHEAD_DYNAMICS_PROTOCOL, LOOKAHEAD_PROTOCOL,
                                               lookahead_parameter_defaults)
    assert lookahead_parameter_defaults()['collision_brake_decel_m_s2'] == 2.5
    assert lookahead_parameter_defaults(dict(dynamics=DYN.declaration()))['collision_brake_decel_m_s2'] == 5.
    assert 'none' in LOOKAHEAD_DYNAMICS_PROTOCOL['method_feedback']
    assert LOOKAHEAD_PROTOCOL['method_feedback'] != LOOKAHEAD_DYNAMICS_PROTOCOL['method_feedback']


def test_a_join_from_the_final_ramp_of_a_stop_never_backs_up():
    """Verify fix A: on the final +J ramp of a run's end v = a^2 / (2 J); a G2 join whose curved first piece has J_t < J
    would zero a through v - a^2 / (2 J_t) < 0 (the vehicle backs up along the path) and the next stop on it raised
    'stop from a state that would reverse'. Such a join is infeasible (the runner brakes first)."""
    base = plan_items(legs_of([[0, 0, 0], [1, 0, 0]]), DYN, M)[0][0][1]
    joins = rejected = 0
    for t in np.arange(base.duration - .3, base.duration - .002, .004):
        state = join_state(base, float(t))
        here = state['pose'].position
        for deg in (5., 12., 18., 24.):
            r = math.radians(deg)
            target = P(list(here + np.array([math.cos(r), 0., math.sin(r)])))
            joined = plan_items([Leg(SegmentPath(state['pose'], target), 2.)], DYN, M, join=state)
            if joined is None:
                rejected += 1
                continue
            joins += 1
            path = joined[0][0][1]
            grid = np.arange(0., min(path.duration, .4), 1e-4)
            assert min(path.s_state(tt)[1] for tt in grid) >= -1e-12, (t, deg)
            assert min(path.s_state(tt)[0] for tt in grid) >= -1e-12, (t, deg)
            for tt in (.005, .01, .05):
                path.stop_from(tt, DYN)
    assert joins and rejected


def test_a_stop_whose_zero_acceleration_extent_misses_the_junction_by_rounding_is_the_exact_ramp():
    """Verify fix B: when the zero-acceleration extent is below the committed piece's remaining length only by rounding,
    the bisection leaves the exit at vb; the exit is then the exact single jerk ramp, not velocity_change's square-root
    path (a spurious ~1e-9 s ramp that put a straight jerk on curved geometry, |jerk| 10.19 > J in the audit)."""
    from activebench.motion_dynamics import _integrate, _lowest_exit, _zero_acceleration
    v, a = .428474, -.63
    zero = _zero_acceleration(v, a, DYN.A, DYN.J)
    extent = _integrate(v, a, zero)[1]
    for Q in (extent, math.nextafter(extent, 0.), extent * (1. - 4e-16)):
        vb, pieces = _lowest_exit(v, a, Q, DYN.A, DYN.J)
        assert pieces == zero and vb == pytest.approx(v + a * abs(a) / (2. * DYN.J), abs=1e-15), Q


def test_campaign_cells_with_one_declaration_written_as_int_and_float_plan_together(tmp_path):
    """Compat verify 1: the campaign compares the parsed dynamics declaration, not the raw YAML block (5 == 5.0)."""
    from pathlib import Path
    import yaml
    from activebench.realtime_campaign import plan_campaign
    root = Path(__file__).resolve().parents[2]
    a_path = root / 'scenes/apartment_1/episodes/apartment_1__d0__s0.yaml'
    b_path = root / 'scenes/apartment_1/episodes/apartment_1__d3__s0.yaml'
    a, b = yaml.safe_load(a_path.read_text()), yaml.safe_load(b_path.read_text())
    for payload in (a, b):   # the default campaign is constant-rate since 2026-11-10: declare the dynamics here
        payload['motion']['dynamics'] = DYN.declaration()
        payload['motion'].pop('pitch_enforcement')   # saturate_v1 belongs to the constant-rate executor (or v4)
        payload['episode'].update(collision_response='lookahead_stop_v1', collision_lookahead_s=1.,
                                  collision_reaction_s=.3, collision_brake_decel_m_s2=DYN.A)
    b['motion']['dynamics']['max_acceleration_m_s2'] = 5
    cells = [('apartment_1__d0__s0', a_path, a), ('apartment_1__d3__s0', b_path, b)]
    methods = {'random': dict(agent='random', options={}, environment='inline')}

    def plan(name, items):
        return plan_campaign(items, methods, tmp_path / name, habitat_python='/usr/bin/python3',
                             ros_python='/usr/bin/python3', sources={'stub': 1})
    assert plan('same', cells)['motion_dynamics']['max_acceleration_m_s2'] == 5.
    other = copy.deepcopy(b)
    other['motion']['dynamics']['max_acceleration_m_s2'] = 4.
    other['episode']['collision_brake_decel_m_s2'] = 4.
    with pytest.raises(ValueError, match='different motion dynamics'):
        plan('different', [cells[0], ('apartment_1__d3__s0', b_path, other)])


def _audit_one(path):
    from activebench.realtime_runner import _Segment
    return audit_segments([_Segment(0., path.duration, path.duration, path, 'c')], DYN, M, path.duration + 1.)


def test_a_rotation_run_and_its_stops_hold_every_legs_linear_bounds():
    """A flight on apartment_1 at D0, audit jerk 24.7 m/s^3: a 25-leg camera turn whose waypoints carried 1e-10 m
    translations was one rotation run (same_run compares the direction of dp/dq, not its magnitude) planned with the
    first leg's J_q = J / |dp/dq|, so legs with a 2.46x larger |dp/dq| executed 2.46 J. Runs and their stops are
    planned with the tightest bounds of the legs they cover."""
    a = P([0., 0., 0.])
    b = P([.1 * 5e-4, 0., 0.], yaw=.1)
    c = P([.1 * 5e-4 + .06 * 1.25e-3, 0., 0.], yaw=.16)
    legs = [Leg(SegmentPath(a, b), .1 / M.yaw_rate), Leg(SegmentPath(b, c), .06 / M.yaw_rate)]
    [(kind, path, _)], _ = plan_items(legs, DYN, M)
    assert kind == 'rotation' and len(path.legs) == 2      # one run: 0.5 and 1.25 mm of translation per radian
    audit = _audit_one(path)
    assert audit['violations'] == [] and audit['maxima']['jerk_m_s3'] == pytest.approx(DYN.J)
    where = audit['argmax']['jerk_m_s3']
    assert (where['path'], where['mode'], where['leg'], where['command_id']) == ('RunPath', 'rotation_plan', 1, 'c')
    for q in (.06, .07, .08):                               # stops from the first leg that cross into the second
        stop_path = path.stop_from(path.prof.time_at(q), DYN)
        assert stop_path.prof.end[0] > .1
        assert _audit_one(stop_path)['violations'] == [], q


def test_profile_pieces_are_evaluated_within_their_planned_durations():
    """A flight on apartment_1 at D0, audit yaw acceleration 1.08e-5 above the limit: a rotation leg with a 2.6e-11 m
    translation has J_q = J / |dp/dq| = 1.1e11 rad/s^3 and jerk ramps of ~5e-12 s; Profile1D re-derived a piece's
    duration from the next start time (off by half an ulp of t0) and evaluated the ramp end 5.7e-6 rad/s^2 above the
    planned bound. A piece is evaluated on its planned duration only."""
    for offset in np.linspace(.1, 3., 30):
        for J in (1e9, 1e11):
            prof = Profile1D(0., 0., 0.)
            prof.append(float(offset), 0., 0.)
            prof.extend(velocity_change(0., 0., 1., 1., J) + velocity_change(1., 0., 0., 1., J))
            assert prof.maxima()[1] <= 1. + 1e-12, (offset, J)
            assert max(abs(prof.state(t0 + dt * f)[2]) for t0, dt, *_ in prof.pieces()
                       for f in (0., .5, 1.)) <= 1. + 1e-12, (offset, J)
    for rot in np.linspace(.05, .6, 12):
        rot = float(rot)
        leg = Leg(SegmentPath(P([0., 0., 0.]), P([2e-11, 1e-11, 0.], yaw=-rot, pitch=.55 * rot)), rot / M.yaw_rate)
        [(_, path, _)], _ = plan_items([leg], DYN, M)
        assert _audit_one(path)['violations'] == [], rot


# --- v2: rotation axes synchronised at the waypoints ---------------------------------------------------------------

def _timed_legs(start, waypoints, times):
    """Prepared legs of a timed world-frame trajectory as the runner builds them (duration = max(commanded interval,
    travel time at the declared rates, minimum_action_time_s))."""
    legs, here, previous = [], start, 0.
    for w, t in zip(waypoints, times):
        target = P(w[:3], yaw=w[3], pitch=w[4])
        path = SegmentPath(here, target)
        dyaw = abs((target.yaw - here.yaw + math.pi) % (2 * math.pi) - math.pi)
        travel = max(path.length / M.speed, dyaw / M.yaw_rate, abs(target.pitch - here.pitch) / M.pitch_rate)
        legs.append(Leg(path, max(t - previous, travel, .05)))
        here, previous = target, t
    return legs


def _audit_items(items):
    from activebench.realtime_runner import _Segment
    t, segments = 0., []
    for _, path, duration in items:
        segments.append(_Segment(t, t + duration, duration, path, 'c'))
        t += duration
    return audit_segments(segments, DYN, M, t + 1.)


def test_the_recorded_heading_turn_executes_within_twice_its_nominal_time():
    """A recorded command of a flight on apartment_1 at D0 (heading_turn_fixture): its last 1.7 s is a +38 deg heading
    turn carrying 3.7 mm per 0.1 s, after a -40 deg turn. v1 planned it in 58.9 s (nominal 4.36 s): a curved piece took
    the 0.14 mm final leg's 1.6 mm/s timing cap over 8.3 cm, and yaw / pitch were functions of arc length.

    Bound: 2 x nominal. The command itself exceeds the angular limits (its yaw rate steps from 0 to 4.5 deg/s at the
    start and reverses from -28.5 to +28.5 deg/s within 0.3 s), so following it at 30 deg/s^2 needs at least the
    rest-to-rest times of its two monotone yaw sections (2 sqrt(39.6 / 30) + 2 sqrt(38.6 / 30) = 4.57 s) plus the
    translation-only first run (0.97 s): 5.5 s = 1.27 x nominal; the waypoint synchronisation is a local heuristic,
    not the optimum, and 2 x leaves it 0.7 x of nominal."""
    import heading_turn_fixture as F
    legs = _timed_legs(P(F.START[:3], yaw=F.START[3], pitch=F.START[4]), F.WAYPOINTS, F.TIMES)
    nominal = sum(leg.duration for leg in legs)
    assert nominal == pytest.approx(4.3616, abs=1e-4)
    items, stats = plan_items(legs, DYN, M)
    total = sum(duration for _, _, duration in items)
    assert [kind for kind, _, _ in items] == ['chain', 'chain'] and stats['rest_reasons'] == {'deflection': 1}
    assert 1.27 * nominal < total < 2. * nominal, total
    assert _audit_items(items)['violations'] == []
    # each heading is reached when the translation passes its waypoint
    turn = items[1][1]
    yaw = legs[1].path.start.yaw
    for k, t in enumerate(turn.sync_t[1:], 1):
        yaw += turn.geometry.legs[k - 1].dyaw
        assert turn.kinematics_t(t)['yaw'] == pytest.approx(yaw, abs=1e-12)
    assert items[-1][1].target.as_list() == legs[-1].path.target.as_list()


def test_a_heading_turn_carrying_millimetres_runs_at_the_angular_limits():
    """A 25 deg turn carrying 3 mm, commanded at 60 deg/s (0.42 s): an in-place turn takes 2 sqrt(25 deg / 30 deg/s^2)
    = 1.826 s; the same turn on a translation leg now takes it within 1 % (the leg's own speed ramps), not the time
    its 3 mm would allow nor a crawl."""
    bound = 2. * math.sqrt(math.radians(25.) / DYN.yaw_acceleration)
    for dp in ([.003, 0., 0.], [.002, .001, .002], [3e-4, 0., 0.]):
        a, b = P([0., 0., 0.]), P(dp, yaw=math.radians(25.))
        legs = [Leg(SegmentPath(a, b), math.radians(25.) / M.yaw_rate)]
        [(kind, path, duration)], _ = plan_items(legs, DYN, M)
        assert kind == 'chain' and bound <= duration <= 1.01 * bound, (dp, duration)
        assert _audit_one(path)['violations'] == []
        assert _audit_one(path)['maxima']['yaw_acceleration_rad_s2'] <= DYN.yaw_acceleration * (1. + 1e-9)


def test_a_sparse_leg_with_a_large_heading_change_keeps_its_translation_timing():
    """2 m with a 90 deg heading change: v1 limited the translation's acceleration to alpha / |k| = 0.67 m/s^2 (4.82 s);
    the yaw now turns on its own axis within the translation-only 4.447 s."""
    for yaw, duration in ((math.pi / 2, 4.), (.5, 2.)):
        a, b = P([0., 0., 0.]), P([2. if duration == 4. else 1., 0., 0.], yaw=yaw)
        [(_, path, executed)], stats = plan_items([Leg(SegmentPath(a, b), duration)], DYN, M)
        assert executed == pytest.approx(duration + .447214, abs=1e-6) and stats['sync_stretch_s'] == 0.
        assert _audit_one(path)['violations'] == []


def test_a_curved_piece_keeps_each_legs_own_timing_cap():
    """A 30 deg corner whose second line ends with a 1 mm leg commanded in 0.1 s (10 mm/s). v1 gave
    the whole curved tail (0.54 m) the slowest control point's cap and planned 56.2 s; each leg now keeps its own cap,
    the 10 mm/s only on its own millimetre."""
    t30 = math.radians(30.)
    points = [[0., 0., 0.], [1., 0., 0.], [1. + .3 * math.cos(t30), 0., .3 * math.sin(t30)],
              [1. + .301 * math.cos(t30), 0., .301 * math.sin(t30)]]
    legs = [Leg(SegmentPath(P(a), P(b)), d) for a, b, d in zip(points, points[1:], (2., .6, .1))]
    [(kind, path, duration)], stats = plan_items(legs, DYN, M)
    assert kind == 'chain' and duration < 3.4 and stats['min_corner_cap_m_s'] == pytest.approx(.01)
    slow = [p for p in path.geometry.pieces if p[2] < .1]
    assert len(slow) == 1 and slow[0][1] - slow[0][0] == pytest.approx(path.geometry.leg_L[-1], abs=1e-12)
    assert path.geometry.leg_L[-1] == pytest.approx(.001, abs=1e-4)
    assert _audit_one(path)['violations'] == []


def test_stops_brake_the_translation_and_each_rotation_axis_on_their_own():
    """A stop from cruise on a 3 m leg turning 1.5 rad: the translation stops in its own stopping distance (v1: limited
    by alpha / |k|), the yaw brakes at its full angular acceleration for rate / alpha and may go on after the body is at
    rest; both end at rest and the stop audits clean."""
    a, b = P([0., 0., 0.]), P([3., 0., 0.], yaw=1.5)
    [(_, path, _)], _ = plan_items([Leg(SegmentPath(a, b), 6.)], DYN, M)
    for s in (1., 1.5, 2.):                                    # cruise: a = 0
        t = path.prof.time_at(s)
        state = path.kinematics_t(t)
        stop_path = path.stop_from(t, DYN)
        assert stop_path.length == pytest.approx(stop_time_distance(state['v'], DYN.A, DYN.J)[1], abs=1e-9)
        assert stop_path.duration == pytest.approx(max(stop_path.translation_duration,
                                                       abs(state['yaw_rate']) / DYN.yaw_acceleration), abs=1e-12)
        end = stop_path.kinematics_t(stop_path.duration)
        assert end['v'] == 0. and end['yaw_rate'] == 0. and end['pitch_rate'] == 0.
        assert stop_path.kinematics_t(0.)['yaw_rate'] == pytest.approx(state['yaw_rate'], abs=1e-12)
        assert _audit_one(stop_path)['violations'] == []
        rest = stop_path.translation_duration / stop_path.duration
        assert rest < 1. and stop_path.distance_between(rest, 1.) == 0. and stop_path.moves_between(rest, 1.)
        assert stop_path.translation_duration in stop_path.knot_times()


def test_a_join_keeps_the_rotation_rates_continuous():
    """A G2 join from a yawing cruise: the new run's yaw starts at the handover's angle and rate (the acceleration may
    step), and the joined run audits clean."""
    base = plan_items(legs_of([[-3, 0, 0], [3, 0, 0]], yaws=[0., 1.2]), DYN, M)[0][0][1]
    t_h = base.prof.time_at(3.)
    state = join_state(base, t_h)
    assert state['rotation'][0][1] == pytest.approx(base.kinematics_t(t_h)['yaw_rate'], abs=1e-15)
    target = P([math.cos(math.radians(15.)), 0., math.sin(math.radians(15.))], yaw=-.3)
    joined = plan_items([Leg(SegmentPath(state['pose'], target), 2.)], DYN, M, join=state)
    path = joined[0][0][1]
    k0, kb = path.kinematics_t(0.), base.kinematics_t(t_h)
    assert abs(k0['yaw_rate'] - kb['yaw_rate']) < 1e-12 and abs(k0['yaw'] - kb['yaw']) < 1e-12
    assert np.linalg.norm(k0['velocity'] - kb['velocity']) < 1e-12
    assert _audit_one(path)['violations'] == []
    assert path.target.as_list() == target.as_list()


# --- review fixes of jerk_limited_bspline_v2 -------------------------------------------------------------------------

def test_an_inherited_rate_never_carries_the_axis_past_its_first_interval_hull():
    """Review fix 1: a start rate w0 (a join, a rotating start) into a first interval of duration h. The least-peak
    two-phase profile over a long interval has alpha* << alpha and kept turning w0^2 / (2 alpha*) past both commands
    (q0 -69 deg at -30 deg/s into -88 deg over 4.2 s: -101.8 deg). axis_profile now stays within the hull of {q0, q1,
    q0 + w0 |w0| / (2 alpha)} on every interval, passes every waypoint, keeps the rate continuous at the start, and
    where it reports need <= 1 holds the rate and acceleration limits."""
    from activebench.motion_dynamics import axis_profile, first_interval_hull
    omega, alpha = math.pi / 3, DYN.pitch_acceleration
    prof, need = axis_profile([0., 4.2], [math.radians(-69.), math.radians(-88.)], math.radians(-30.), omega, alpha)
    (low, _), (high, _) = prof.extrema()
    assert math.degrees(low) == pytest.approx(-88., abs=1e-9) and high == pytest.approx(math.radians(-69.))
    assert need[0] <= 1.
    rng = np.random.default_rng(5)
    braked = 0
    for _ in range(400):
        n = int(rng.integers(1, 5))
        times = np.cumsum(np.r_[0., rng.uniform(.05, 4., n)]).tolist()
        values = np.cumsum(np.r_[rng.uniform(-1., 1.), rng.uniform(-.6, .6, n)]).tolist()
        w0 = float(rng.uniform(-1., 1.))
        info = {}
        prof, need = axis_profile(times, values, w0, omega, alpha, info=info)
        braked += info['brake_s'] > 0.
        assert prof.state(0.)[1] == pytest.approx(w0, abs=1e-15)
        for k, (t0, t1) in enumerate(zip(times, times[1:])):
            q0, q1 = prof.state(t0)[0], prof.state(t1)[0]
            assert q1 == pytest.approx(values[k + 1], abs=1e-12)
            hull = first_interval_hull(values[0], values[1], w0, alpha) if k == 0 else (min(q0, q1), max(q0, q1))
            (low, _), (high, _) = prof.extrema(t0, t1)
            assert hull[0] - 1e-9 <= low and high <= hull[1] + 1e-9, (k, times, values, w0)
        if max(need) <= 1. + 1e-9:
            rate, acceleration, _ = prof.maxima()
            assert rate <= omega * (1. + 1e-9) and acceleration <= alpha * (1. + 1e-9)
    assert braked > 50


def test_a_join_from_a_pitching_cruise_brakes_the_pitch_before_holding_the_commanded_value():
    """Review fix 1 at the planner: a join from a pitch-down cruise onto a 2 m straight leg holding -88 deg brakes the
    inherited pitch rate at the full angular acceleration (a phase point at rate 0), then reaches -88 deg at the leg's
    end; never below -88 deg, rates continuous, audit v5 clean (overshoot 0)."""
    base = plan_items(legs_of([[0, 0, 0], [.6, 0, 0]], pitches=[0., math.radians(-88.)]), DYN, M)[0][0][1]
    t_h = .55 * base.duration
    state = join_state(base, t_h)
    q0, w0 = state['rotation'][1]
    assert w0 < math.radians(-10.)
    target = P(np.asarray(state['pose'].position) + [2., 0., 0.], pitch=math.radians(-88.))
    [(_, path, _)], stats = plan_items([Leg(SegmentPath(state['pose'], target), 4.)], DYN, M, join=state)
    assert stats['rotation_brakes'] == 1
    assert path.rotation_brake_s[1] == pytest.approx(abs(w0) / DYN.pitch_acceleration, rel=1e-12)
    (low, _), (high, _) = path.pitch.extrema()
    assert low >= math.radians(-88.) - 1e-12 and high <= q0 + 1e-12
    assert path.kinematics_t(0.)['pitch_rate'] == pytest.approx(w0, abs=1e-12)
    audit = _audit_one(path)
    assert audit['violations'] == [] and audit['maxima']['pitch_overshoot_rad'] <= 1e-9


def _dense_heading_legs(n, pattern='staircase', start=None, bend=.3):
    rel, here = [], start or P([0., 0., 0.])
    legs = []
    for i in range(n):
        h = bend * math.sin(i / 7.)
        dyaw = math.radians(10.) * (1 if i % 2 == 0 else -1) if pattern == 'reversal' else \
            math.radians(6.) * (1 if (i // 5) % 2 == 0 else 0)
        dpitch = math.radians(3.) * (1 if (i // 3) % 2 == 0 else -1) if pattern == 'staircase' else 0.
        target = P(np.asarray(here.position) + [.05 * math.cos(h), 0., .05 * math.sin(h)],
                   yaw=float(math.remainder(here.yaw + dyaw, 2 * math.pi)), pitch=here.pitch + dpitch)
        legs.append(Leg(SegmentPath(here, target), .1))
        here = target
    return legs


def test_the_synchronisation_work_is_bounded_with_a_closed_form_fallback():
    """Review fix 4: a candidate's synchronisation work is bounded (leg-rounds; deterministic). A command whose rounds fit
    the budget plans exactly as without one; beyond it the fastest synchronised plan is kept, and without one a run from
    rest takes the closed-form uniform time scaling (t' = F t, F = sqrt(max need) SYNC_MARGIN), which holds every
    limit and still passes every waypoint at its sync time; a G2 join without a synchronised plan is infeasible."""
    from activebench import motion_dynamics as MD
    legs = _dense_heading_legs(60)
    unbounded, stats = plan_items(legs, DYN, M, budget=math.inf)
    assert stats['sync_work'] < MD.SYNC_WORK_BUDGET and stats['sync_fallback_runs'] == 0
    bounded, bounded_stats = plan_items(legs, DYN, M)
    assert [d for _, _, d in bounded] == [d for _, _, d in unbounded]
    assert bounded[0][1].prof.pieces() == unbounded[0][1].prof.pieces()
    tight, tight_stats = plan_items(legs, DYN, M, budget=len(legs))         # the first round only
    [(_, path, duration)] = tight
    assert tight_stats['sync_work'] == len(legs) and tight_stats['sync_fallback_runs'] == 1
    assert path.sync_fallback_scale > 1. and duration > unbounded[0][2] * .5
    assert _audit_one(path)['violations'] == []
    yaw = legs[0].path.start.yaw
    for k, t in enumerate(path.sync_t[1:], 1):
        yaw += legs[k - 1].dyaw
        assert path.kinematics_t(t)['yaw'] == pytest.approx(yaw, abs=1e-12)
    assert path.target.as_list() == legs[-1].path.target.as_list()
    # a join whose synchronisation does not fit: infeasible (brake-then-start plans from rest)
    base = plan_items(legs_of([[-3, 0, 0], [0, 0, 0]], yaws=[0., .3]), DYN, M)[0][0][1]
    state = join_state(base, base.prof.time_at(2.))
    lead = P(np.asarray(state['pose'].position) + [1., 0., 0.], yaw=state['pose'].yaw)
    joined = [Leg(SegmentPath(state['pose'], lead), 2.)] + _dense_heading_legs(60, start=lead, bend=0.)
    feasible, joined_stats = plan_items(joined, DYN, M, join=state, budget=math.inf)
    assert joined_stats['sync_rounds'] > 1 and feasible[0][1].sync_fallback_scale is None
    assert plan_items(joined, DYN, M, join=state, budget=len(joined)) is None


def test_the_rest_start_lower_bound_never_exceeds_the_plan():
    """Review fix 4: brake-then-start is planned only when its lower bound (dwells + the longest of the chord's
    rest-to-rest translation and each axis's rest-to-rest / total-variation rotation) does not exceed the in-motion
    candidate's finish. The bound holds on random stages (translation runs, corners, in-place turns, dwells)."""
    from activebench.motion_dynamics import rest_start_lower_bound
    rng = np.random.default_rng(3)
    for _ in range(60):
        here, legs = P([0., 0., 0.]), []
        for _ in range(int(rng.integers(1, 7))):
            kind = rng.uniform()
            step = [0., 0., 0.] if kind < .15 else rng.uniform(-1., 1., 3) * (.05 if kind < .4 else .8)
            target = P(np.asarray(here.position) + step, yaw=float(math.remainder(here.yaw + rng.uniform(-1, 1), 2 * math.pi)),
                       pitch=float(np.clip(here.pitch + rng.uniform(-.4, .4), -1.4, .4)))
            if kind < .05:
                target = here.copy()
            path = SegmentPath(here, target)
            dyaw = abs(math.remainder(target.yaw - here.yaw, 2 * math.pi))
            legs.append(Leg(path, max(path.length / .5, dyaw / M.yaw_rate, abs(target.pitch - here.pitch) / M.pitch_rate,
                                      float(rng.uniform(.05, 2.)))))
            here = target
        items, _ = plan_items(legs, DYN, M)
        assert rest_start_lower_bound(legs, DYN, M) <= sum(d for _, _, d in items) + 1e-9


# --- second review of the fixes ---------------------------------------------------------------------------------------

# storm stream (commands every 5-250 ms) seed 103: a join at 2.6 mm/s with yaw -0.079 rad/s and pitch +0.095 rad/s onto
# sub-millimetre legs carrying large turns; the join's first interval is pinned near 0.2 s by its inherited speed, so
# its yaw need stays between 298 and 72 while the synchroniser drives legs 1-2 to caps of 8.8e-13 m/s
STORM_103_STAGE = [
    ([0.46717993597318996, 0.0054498728155872355, -0.0226409116131618, -0.047812778322590344, 0.0016106925351274896],
     [0.46716644048657224, 0.005353493311327988, -0.022604858594029265, -0.7737863912112459, 0.00852556639745922],
     0.6983524455488463),
    ([0.46716644048657224, 0.005353493311327988, -0.022604858594029265, -0.7737863912112459, 0.00852556639745922],
     [0.4674026018009994, 0.004986294338491657, -0.02228771548999858, -2.9133616893156935, -0.4718754496988294],
     2.04314390886383),
    ([0.4674026018009994, 0.004986294338491657, -0.02228771548999858, -2.9133616893156935, -0.4718754496988294],
     [0.4677678691198054, 0.002733584437732187, -0.021810484562064546, 1.2282918529871631, -0.4718754496988294],
     2.0450121970106525),
    ([0.4677678691198054, 0.002733584437732187, -0.021810484562064546, 1.2282918529871631, -0.4718754496988294],
     [0.46930472423361663, 0.0021179186142811484, -0.022011885445904378, -2.30674620708875, -0.4718754496988294],
     2.624287312325604),
    ([0.46930472423361663, 0.0021179186142811484, -0.022011885445904378, -2.30674620708875, -0.4718754496988294],
     [0.46749117963090175, 1.157664798264943e-05, -0.023925414032064357, 0.6895831664512633, -0.25020831017404604],
     2.8612837855820117),
    ([0.46749117963090175, 1.157664798264943e-05, -0.023925414032064357, 0.6895831664512633, -0.25020831017404604],
     [0.4679494242019124, 0.0024012013381343863, -0.024697601835101043, -0.09119107329867138, -0.21836021378947362],
     0.7455844781701122)]
STORM_103_JOIN = dict(
    pose5=[0.46717993597318996, 0.0054498728155872355, -0.0226409116131618, -0.047812778322590344,
           0.0016106925351274896],
    d1=[0.6499696074034063, -0.749171968204917, -0.1275965184001219, 0., 0.], d2=[0., 0., 0., 0., 0.],
    v=0.002608436090401607, a=0.,
    rotation=((-0.04781277832259051, -0.07857845360563877), (0.0016106925351274896, 0.09481316838438522)))


def _storm_103():
    legs = [Leg(SegmentPath(P(s[:3], yaw=s[3], pitch=s[4]), P(t[:3], yaw=t[3], pitch=t[4])), d)
            for s, t, d in STORM_103_STAGE]
    join = dict(STORM_103_JOIN, **{k: np.asarray(STORM_103_JOIN[k], float) for k in ('pose5', 'd1', 'd2')})
    p = STORM_103_JOIN['pose5']
    join['pose'] = P(p[:3], yaw=p[3], pitch=p[4])
    return legs, join


def test_a_join_whose_rotation_cannot_be_synchronised_is_infeasible_instead_of_raising():
    """Second review, fix 5: the captured storm join (seed 103). Slowing legs cannot lengthen a join's first interval
    (its inherited speed fixes it), so the synchroniser never converges; on round 27 plan_chain raised on a cap of
    8.8e-13 m/s inside begin_stage (after the committed motion was clipped), and without that raise the loop ended
    with RuntimeError('rotation axes could not be synchronised'), budget or none. A join that cannot be synchronised
    is infeasible (None: brake-then-start), and the rest start of the same stage plans within every limit."""
    legs, join = _storm_103()
    for budget in (None, math.inf):
        assert plan_items(legs, DYN, M, join=join, budget=budget) is None, budget
    items, stats = plan_items(legs, DYN, M)
    assert stats['sync_stalled_runs'] == 0
    audit = _audit_items(items)
    assert audit['violations'] == [], audit['violations']
    assert items[-1][1].target.as_list() == legs[-1].path.target.as_list()


def test_a_synchroniser_round_that_cannot_be_planned_ends_the_rounds(monkeypatch):
    """Second review, fix 5: once the synchroniser's caps collapse, a later round's plan_chain may fail (None, or a
    RuntimeError on a piece it cannot plan). That ends the rounds: the fastest synchronised plan so far is kept;
    without one a G2 join is infeasible (None) and a run from rest takes the closed-form uniform time scaling of the
    cheapest plan so far (the path and the statistics record the stall). A failure of the first round is not the
    synchroniser's and still raises."""
    from activebench import motion_dynamics as MD
    original, calls = MD.plan_chain, []

    def failing(after, error=True):
        def plan(*args, **kwargs):
            calls.append(1)
            if len(calls) > after:
                if error:
                    raise RuntimeError('motion plan piece 1 of 2 could not be planned (test)')
                return None
            return original(*args, **kwargs)
        return plan
    legs = _dense_heading_legs(60)
    _, stats = plan_items(legs, DYN, M, budget=math.inf)
    assert stats['sync_rounds'] > 2 and stats['sync_fallback_runs'] == 0
    for error in (True, False):
        calls.clear()
        monkeypatch.setattr(MD, 'plan_chain', failing(1, error))
        [(_, path, _)], stalled_stats = plan_items(legs, DYN, M, budget=math.inf)
        assert stalled_stats['sync_stalled_runs'] == 1 and stalled_stats['sync_fallback_runs'] == 1
        assert path.sync_rounds == 2 and path.sync_fallback_scale > 1.
        assert ('(test)' in path.sync_stalled) == error and path.sync_stalled
        assert _audit_one(path)['violations'] == []
        assert path.target.as_list() == legs[-1].path.target.as_list()
    assert stats['sync_stalled_runs'] == 0
    # a join without a synchronised plan when its rounds stall: infeasible
    monkeypatch.setattr(MD, 'plan_chain', original)
    base = plan_items(legs_of([[-3, 0, 0], [0, 0, 0]], yaws=[0., .3]), DYN, M)[0][0][1]
    state = join_state(base, base.prof.time_at(2.))
    lead = P(np.asarray(state['pose'].position) + [1., 0., 0.], yaw=state['pose'].yaw)
    joined = [Leg(SegmentPath(state['pose'], lead), 2.)] + _dense_heading_legs(60, start=lead, bend=0.)
    assert plan_items(joined, DYN, M, join=state, budget=math.inf)[1]['sync_rounds'] > 2
    calls.clear()
    monkeypatch.setattr(MD, 'plan_chain', failing(1))
    assert plan_items(joined, DYN, M, join=state, budget=math.inf) is None
    calls.clear()
    monkeypatch.setattr(MD, 'plan_chain', failing(0))
    with pytest.raises(RuntimeError, match='test'):
        plan_items(legs, DYN, M)
