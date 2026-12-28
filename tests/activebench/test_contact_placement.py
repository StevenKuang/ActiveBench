"""Contact placement fixes (2026-11-09, v2 review group 2): under lookahead_stop_v1 a vehicle never comes to rest
inside or touching the static proxy, and a start from rest stopped at its first control instant never moves.

1. Without dynamics a contact during the look-ahead brake (BrakePath) was cut where the elapsed chord fraction was
   mapped linearly onto the brake's decelerating clock: the held pose lay up to a dt^2 / 8 (31 um at 2.5 m/s^2 and
   10 ms) past the chord's 1 um retreat, inside the contact sphere; a 10 ms chord across a committed corner inside the
   brake could miss the corner's contact. The cut now bisects the executed position (BrakePath declares a non-uniform
   clock), committed vertices are knots, and every lookahead_stop_v1 cut backs off along the executed path until the
   held pose is clear (collider.clearpose).
2. With dynamics a cut on a curved executed piece is placed by chord progress; the executed pose there lies up to the
   chord sagitta toward the obstacle on an outer bend: the same back-off holds it clear.
3. Without dynamics a stop at the first control instant of a start from rest braked from the committed speed, 5 cm
   along the committed path at 0.5 m/s, so each re-command into an obstacle crept 5 cm closer until contact. It now
   holds the vehicle; a re-contact at an unchanged held pose is not a new contact onset.
4. The dynamics lookahead_stop receipt's brake_s is the body's brake; rotation_rest_s the whole pose's rest.
5. Static contact onsets follow contact continuity, not the identity of the first voxel.
6. The lookahead round's run.sh / eval.sh take a LOOKAHEAD_ROOT override.

CPU fixtures: the x = 1.0 m wall of test_collision_runtime (moved by shifting the proxy origin; a 0.155 m body touches
it at wall_x - 0.155), with and without motion.dynamics."""
import math
import os
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from activebench import collision_motion
from activebench.collision import ESCAPE_TOLERANCE_M, FrozenVoxelCollider
from activebench.collision_motion import BrakePath, _cut_fraction, _lookahead_elapsed, new_lookahead_stats, planned_pose
from activebench.common.camera import CameraPose
from activebench.configuration import file_digest
from activebench.motion_dynamics import ChainPath, MotionDynamics
from activebench.realtime_runner import RealtimeEpisodeRunner, _Segment
from activebench.runner import SegmentPath
from platform_fixture import Clock
from test_collision_runtime import CollisionSim, proxy_spec

P = CameraPose.from_xyz_yaw_pitch
R = .155
REPO = Path(__file__).resolve().parents[2]


def wall_runner(tmp_path, wall_x=1., *, dynamics=False):
    """lookahead_stop_v1 (campaign settings: 1 s horizon, T0 0.3 s; brake 2.5 m/s^2, or the declared A) with the
    fixture wall's face at x = wall_x (the 0.1 m voxel slab 20, the proxy origin shifted)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    spec = proxy_spec(tmp_path)
    proxy = tmp_path / 'proxy.npz'
    data = dict(np.load(proxy))
    data['origin'] = np.array([wall_x - 2., -1., -1.])
    np.savez_compressed(proxy, **data)
    spec.collision_config['proxy_sha256'] = file_digest(proxy)
    spec.max_sim_time, spec.motion.speed = 60., .5
    if dynamics:
        spec.motion_dynamics = MotionDynamics()
    spec.collision_response, spec.collision_lookahead_s, spec.collision_reaction_s = 'lookahead_stop_v1', 1., .3
    spec.collision_brake_decel_m_s2 = MotionDynamics().A if dynamics else 2.5
    clock, sim = Clock(), CollisionSim()
    runner = RealtimeEpisodeRunner(spec, sim, tmp_path / 'manual', clock=clock, sleep=clock.sleep)
    runner._prepare_collision()
    runner.epoch, runner.deadline = clock(), clock() + spec.max_sim_time
    runner.capabilities = {}
    return runner, clock, sim


def place(runner, xyz):
    """Start the episode at rest at xyz (clear of the proxy)."""
    runner._initial_pose = P(xyz)
    runner.pose = runner._initial_pose.copy()
    assert runner.collider.clearpose(runner.pose.position)


def command(runner, clock, waypoints, command_id):
    poses = [runner.pose.copy()] + list(waypoints)
    legs = [(SegmentPath(a, b), max(runner.spec.motion.travel_time_along(float(np.linalg.norm(b.position - a.position)),
                                                                       a, b), runner.spec.minimum_action_time_s))
            for a, b in zip(poses, poses[1:])]
    runner._start_stage(dict(command_id=command_id, capture_each=False, remaining=legs,
                             valid_until_monotonic_s=runner.deadline, stationary_duration=.05), clock())


def supersede(runner, clock, waypoints, command_id):
    """A streaming supersession without dynamics as RealtimeEpisodeRunner._commit applies it: the moving command's
    segments end now and the new command starts here at once (no time passes on the fixture clock)."""
    runner.segments = [s for s in runner.segments if s.start < runner.elapsed]
    for segment in runner.segments:
        segment.end = min(segment.end, runner.elapsed)
    runner.active = None
    command(runner, clock, waypoints, command_id)


def tight(runner):
    """The proxy with the contact radius less the static escape's roundoff tolerance: its clearpose fails where the
    body is inside the contact radius by more than ESCAPE_TOLERANCE_M (1e-12 m, by which the escape lets tangent or
    sub-picometre motion approach a touched obstacle)."""
    collider = runner.collider
    if getattr(runner, '_tight_collider', None) is None:
        runner._tight_collider = FrozenVoxelCollider(collider.states, collider.origin, collider.voxel_size,
                                                     body_radius=collider.body_radius,
                                                     margin=collider.margin - ESCAPE_TOLERANCE_M)
    return runner._tight_collider


def fly(runner, clock, seconds, *, until_idle=False, dt=.01):
    """Advance in 10 ms control ticks; returns the ticks (s, x) at which the vehicle is inside the contact radius of
    the static proxy (beyond the escape's 1e-12 m roundoff tolerance)."""
    inside = []
    for _ in range(int(round(seconds / dt))):
        clock.sleep(dt)
        runner._advance(clock())
        if not tight(runner).clearpose(runner.pose.position):
            inside.append((round(runner.elapsed, 4), float(runner.pose.position[0])))
        if until_idle and runner.active is None:
            break
    return inside


def events(runner, kind):
    return [e for e in runner.events if e['type'] == kind]


def moves_away(runner, clock, goal, seconds=4.):
    """Not frozen: a command away from the wall executes to its goal."""
    command(runner, clock, [P(goal)], 'away-%d' % len(runner.events))
    assert fly(runner, clock, seconds) == []
    return np.linalg.norm(runner.pose.position - np.asarray(goal)) <= 1e-9


# ---- 1. no dynamics: the look-ahead brake (BrakePath) ----

@pytest.mark.parametrize('fraction', [.25, .5, .75])
def test_a_brake_cut_lies_at_the_executed_position_of_the_chord_fraction(fraction):
    """A 10 ms chord of a 0.5 m/s brake at 2.5 m/s^2: the cut pose is the chord point (before: up to 31 um ahead)."""
    committed = [_Segment(0., 3., 3., SegmentPath(P([0., 0., 0.]), P([1.5, 0., 0.])), 'c')]
    brake = BrakePath(committed, P([0., 0., 0.]), .5, .2)
    segment = _Segment(.5, .7, .2, brake, 'c')
    left, right = .6, .61
    p0, p1 = segment.pose_at(left).position, segment.pose_at(right).position
    cut = _cut_fraction(segment, left, right, dict(fraction=fraction))
    assert np.linalg.norm(brake.pose_at(cut).position - (p0 + fraction * (p1 - p0))) <= 1e-12


@pytest.mark.parametrize('x0', [.80, .81, .815, .82, .825, .83, .835, .84])
def test_a_contact_in_a_lookahead_brake_holds_the_vehicle_clear_of_the_proxy(tmp_path, x0):
    """Flying parallel to the wall at x0, a superseding command into it is stopped at once in motion and braked from
    0.5 m/s (5 cm): the brake meets the wall (contact at x 0.845) and is cut 1 um short of it, never inside."""
    runner, clock, sim = wall_runner(tmp_path)
    place(runner, [x0, -.6, 0.])
    command(runner, clock, [P([x0, .6, 0.])], 'along')
    inside = fly(runner, clock, .5)
    supersede(runner, clock, [P([1.5, runner.pose.position[1], 0.])], 'into')
    inside += fly(runner, clock, 1.)
    assert inside == [] and runner.pose.position[0] == pytest.approx(.845 - 1e-6, abs=1e-9)
    [stop] = events(runner, 'lookahead_stop')
    assert stop['command_id'] == 'into' and not stop['start_from_rest'] and stop['brake_s'] == pytest.approx(.2)
    [cut] = events(runner, 'motion_truncated')
    assert cut['command_id'] == 'into' and cut['cut_placement']['backoff_m'] == 0.
    assert len(events(runner, 'collision_contact')) == 1
    assert moves_away(runner, clock, [.3, runner.pose.position[1], 0.])


def test_a_brake_over_a_committed_corner_is_swept_up_to_the_vertex(tmp_path):
    """The brake passes a committed vertex 10 um inside the contact plane, then turns 150 deg away. The 10 ms chord
    across the corner stays outside the contact sphere, so the contact went unrecorded; the vertex is a knot of the
    brake, the chord ends at it and the contact is cut 1 um short of the plane."""
    runner, clock, sim = wall_runner(tmp_path)
    place(runner, [.8, -.6, 0.])
    command(runner, clock, [P([.8, .6, 0.])], 'along')
    fly(runner, clock, .5)
    y = runner.pose.position[1]
    vertex = np.array([.845 + 1e-5, y, 0.])
    after = vertex + .3 * np.array([-math.cos(math.radians(30.)), math.sin(math.radians(30.)), 0.])
    supersede(runner, clock, [P(vertex), P(after)], 'corner')
    inside = fly(runner, clock, .01)                       # the look-ahead stops it at its first control instant
    [stop] = events(runner, 'lookahead_stop')
    brake, path = runner.segments[-1], runner.segments[-1].path
    assert isinstance(path, BrakePath)
    inside += fly(runner, clock, 1.)
    [cut] = events(runner, 'motion_truncated')
    assert inside == [] and runner.pose.position[0] == pytest.approx(.845 - 1e-6, abs=1e-9)
    [knot] = path.knot_times()                                             # the vertex, on the brake's own clock
    assert np.linalg.norm(path.pose_at(knot / brake.duration).position - vertex) <= 1e-12 and path.nonuniform_clock
    assert any(abs(right - (brake.start + knot)) <= 1e-12 for _, right in sim.obstacle_queries)
    assert cut['command_id'] == 'corner' and cut['first_block_time_s'] < brake.start + knot
    assert not stop['start_from_rest'] and stop['collision']['kind'] == 'static_occupied'
    assert moves_away(runner, clock, [.3, y, 0.])


# ---- 2. dynamics: a cut on a curved executed piece ----

ARC = [P([.3 + .4 * math.cos(math.radians(phi)), 0., .4 * math.sin(math.radians(phi))]) for phi in range(-60, 61, 10)]


def _arc(tmp_path, wall_x):
    runner, clock, sim = wall_runner(tmp_path, wall_x, dynamics=True)
    command(runner, clock, [ARC[0]], 'approach')
    assert fly(runner, clock, 10., until_idle=True) == []
    command(runner, clock, ARC[1:], 'arc')
    return runner, clock


def _apex(segments, axis=0):
    return max(s.path.pose_at(f).position[axis] for s in segments for f in np.linspace(0., 1., 4001))


def test_with_dynamics_a_cut_on_a_curved_executed_piece_holds_the_vehicle_clear(tmp_path):
    """A dense 0.4 m arc (10 deg legs, 0.5 m/s) whose executed apex enters the contact plane by delta: the look-ahead's
    12.5 ms chords miss a few-um window the 10 ms elapsed chords catch (repro_curved_cut, v2 review). The cut by chord
    progress held the body up to the sagitta inside (0.99 / 2.5 um at 2 / 3 um); it now backs off along the curve."""
    runner, clock = _arc(tmp_path / 'dry', 1.4)
    apex = _apex([s for s in runner.segments if s.command_id == 'arc'])
    cuts = 0
    for k, delta in enumerate((2e-6, 2.5e-6, 3e-6, 3.5e-6)):
        runner, clock = _arc(tmp_path / str(k), apex - delta + R)
        inside = fly(runner, clock, 6., until_idle=True)
        cut = events(runner, 'motion_truncated')
        assert inside == [] and tight(runner).clearpose(runner.pose.position), (delta, inside)
        if cut:
            cuts += 1
            assert cut[0]['rotation_policy'] == 'hold_whole_pose_impact' and cut[0]['cut_placement']['backoff_m'] > 0.
        assert moves_away(runner, clock, [0., 0., 0.]), delta
    assert cuts >= 1          # the construction still reaches the window where only the elapsed sweep sees the contact


def test_a_backed_off_cut_holds_the_body_a_micrometre_clear_so_in_place_turns_complete(tmp_path):
    """The back-off once stopped at the latest strictly clear pose (clearance ~1e-16 m), inside the static escape's
    1e-12 m touched band: an in-place turn whose waypoint drifted nanometres toward the wall (camera-frame rounding) was
    then a push deeper, cut at once as an impact (yaw turned 0.0001 of 0.6 rad, partial_collision; collision-fixes
    review, t4_turn_at_backoff). It now holds the body HOLD_CLEARANCE_M (the straight cut's 1 um retreat) clear."""
    runner, clock = _arc(tmp_path / 'dry', 1.4)
    apex = _apex([s for s in runner.segments if s.command_id == 'arc'])
    runner, clock = _arc(tmp_path / 'cut', apex - 2e-6 + R)
    assert fly(runner, clock, 6., until_idle=True) == []
    cut = events(runner, 'motion_truncated')
    assert cut and cut[0]['cut_placement']['hold_margin_m'] == collision_motion.HOLD_CLEARANCE_M
    assert runner.collider.clear_by(runner.pose.position, .99 * collision_motion.HOLD_CLEARANCE_M)
    for k, drift in enumerate((5e-9, 5e-10, 5e-9)):
        here = runner.pose.copy()
        target = P(list(here.position + np.array([drift, 0., 0.])), yaw=here.yaw + .6, pitch=here.pitch)
        truncated = len(events(runner, 'motion_truncated'))
        command(runner, clock, [target], 'turn%d' % k)
        assert fly(runner, clock, 4., until_idle=True) == [], drift
        assert len(events(runner, 'motion_truncated')) == truncated, drift
        assert abs(math.remainder(runner.pose.yaw - (here.yaw + .6), 2 * math.pi)) < 1e-6, drift


CORNER_V = np.array([.6, 0., .5])
_U1 = np.array([math.sin(math.radians(25.)), 0., math.cos(math.radians(25.))])
_U2 = np.array([-math.sin(math.radians(25.)), 0., math.cos(math.radians(25.))])
CORNER = [P(CORNER_V - .6 * _U1), P(CORNER_V), P(CORNER_V + .6 * _U2)]


def _corner(tmp_path, wall_x):
    runner, clock, sim = wall_runner(tmp_path, wall_x, dynamics=True)
    place(runner, CORNER[0].position)
    command(runner, clock, CORNER[1:], 'corner')
    return runner, clock


def test_with_dynamics_a_late_lookahead_brake_into_a_grazed_corner_holds_the_vehicle_clear(tmp_path):
    """A 50 deg blended corner whose executed apex grazes the wall by 20-100 um; the look-ahead first checks 0.15 s
    before the apex (later than it would), so its brake (tau, then the stop along the curve) runs into the wall and the
    elapsed sweep cuts it on the curved piece. The held pose is clear and the vehicle moves away."""
    runner, clock = _corner(tmp_path / 'dry', 1.6)
    corner = [s for s in runner.segments if s.command_id == 'corner']
    apex = _apex(corner)
    times = [(s.start + f * s.duration, s.path.pose_at(f).position[0]) for s in corner for f in np.linspace(0., 1., 4001)]
    t_apex = max(times, key=lambda row: row[1])[0]
    real = collision_motion.lookahead_stop
    late = lambda runner, cursor: False if cursor < t_apex - .15 else real(runner, cursor)
    for k, offset in enumerate((2e-5, 6e-5, 1e-4)):
        runner, clock = _corner(tmp_path / str(k), apex - offset + R)
        with patch('activebench.collision_motion.lookahead_stop', late):
            inside = fly(runner, clock, 6., until_idle=True)
        assert events(runner, 'lookahead_stop') and events(runner, 'motion_truncated'), offset
        assert inside == [] and tight(runner).clearpose(runner.pose.position), (offset, inside)
        assert moves_away(runner, clock, [0., 0., .5]), offset


def test_with_dynamics_the_elapsed_sweep_alone_cuts_a_grazed_corner_clear(tmp_path):
    """The look-ahead skipped: every apex graze (20-100 um) is cut on the curve with the held pose clear (component
    reproduction perf/s_trap.py, v2 review: held -1.3 to -11.7 um). A graze shallower than the 10 ms chord's sagitta
    near the apex (about 10 um here) passes between the elapsed chords unrecorded; the vehicle never rests there."""
    runner, clock = _corner(tmp_path / 'dry', 1.6)
    apex = _apex([s for s in runner.segments if s.command_id == 'corner'])
    with patch('activebench.collision_motion.lookahead_stop', return_value=False):
        for k, offset in enumerate((2e-5, 6e-5, 1e-4)):
            runner, clock = _corner(tmp_path / str(k), apex - offset + R)
            inside = fly(runner, clock, 6., until_idle=True)
            [cut] = events(runner, 'motion_truncated')
            assert inside == [] and tight(runner).clearpose(runner.pose.position), (offset, inside)
            assert moves_away(runner, clock, [0., 0., .5]), offset


# ---- 3. a start from rest stopped at its first control instant; re-contacts at a held pose ----

@pytest.mark.parametrize('dynamics', [False, True])
def test_re_commands_into_a_wall_from_rest_never_creep_into_contact(tmp_path, dynamics):
    """A method that does not see the proxy re-plans the same route into the wall: the first command from 0.5 m is
    stopped in motion, every later one at its first instant from rest. Without dynamics each of those braked from the
    committed 0.5 m/s, 5 cm closer every time (0.700, 0.750, 0.800, then contact and a cut per command); they now hold,
    as the dynamics path does within its control delay."""
    runner, clock, sim = wall_runner(tmp_path, dynamics=dynamics)
    command(runner, clock, [P([.5, 0., 0.])], 'approach')
    inside = fly(runner, clock, 5., until_idle=True)
    rests = []
    for k in range(6):
        command(runner, clock, [P([1.5, 0., .05 * (-1) ** k])], 'into-%d' % k)
        inside += fly(runner, clock, 5., until_idle=True)
        rests.append(float(runner.pose.position[0]))
    assert inside == [] and rests[0] < .845 - .05 and len(set(rests)) == 1, rests
    assert not events(runner, 'collision_contact') and not events(runner, 'motion_truncated')
    stops = events(runner, 'lookahead_stop')
    assert len(stops) == 6
    if not dynamics:
        assert not stops[0]['start_from_rest'] and stops[0]['brake_s'] == pytest.approx(.2)
        assert all(s['start_from_rest'] and s['brake_s'] == 0. and s['speed_m_s'] == 0. for s in stops[1:])
        assert all(s['committed_speed_m_s'] == pytest.approx(.5) for s in stops)
    assert moves_away(runner, clock, [0., 0., 0.])


@pytest.mark.parametrize('dynamics', [False, True])
def test_re_contacts_at_an_unchanged_held_pose_are_one_contact_onset(tmp_path, dynamics):
    """The elapsed sweep alone (look-ahead skipped): a command into the wall is cut 1 um short of it; four re-commands
    from that held pose are each cut at once without moving. One physical contact: one collision_contact onset (before
    one per command), each re-contact counted in static_recontacts_at_hold. Leaving and coming back is a new onset."""
    runner, clock, sim = wall_runner(tmp_path, dynamics=dynamics)
    place(runner, [.6003, 0., 0.])   # no 10 ms tick lands within 1e-12 m of the contact distance
    with patch('activebench.collision_motion.lookahead_stop', return_value=False):
        inside = []
        for k in range(5):
            command(runner, clock, [P([1.5, 0., 0.])], 'into-%d' % k)
            inside += fly(runner, clock, 3., until_idle=True)
            if k == 0:
                held = runner.pose.position.copy()
            assert np.linalg.norm(runner.pose.position - held) <= 1e-6
        assert inside == [] and len(events(runner, 'motion_truncated')) == 5
        assert len(events(runner, 'collision_contact')) == 1
        assert runner._lookahead_stats['static_recontacts_at_hold'] == 4
        assert moves_away(runner, clock, [.6003, 0., 0.])
        command(runner, clock, [P([1.5, 0., 0.])], 'again')
        assert fly(runner, clock, 3., until_idle=True) == []
    assert len(events(runner, 'collision_contact')) == 2 and len(events(runner, 'motion_truncated')) == 6


def test_with_dynamics_a_vehicle_resting_deep_in_the_proxy_moves_away_without_a_contact(tmp_path):
    """physics/contact_trap.py (v2 review): from an injected 5.5 cm overlap three 0.5 m commands straight away all
    execute without a contact or a cut (the static escape; a cut never moves the held pose before its interval start,
    and the jerk-limited start's sub-ulp motion is within the escape's roundoff tolerance)."""
    runner, clock, sim = wall_runner(tmp_path, dynamics=True)
    runner._initial_pose = P([.9, 0., 0.])
    runner.pose = runner._initial_pose.copy()
    for k in range(3):
        here = runner.pose.copy()
        runner._start_stage(dict(command_id='away%d' % k, capture_each=False, valid_until_monotonic_s=runner.deadline,
                                 remaining=[(SegmentPath(here, P(here.position - [.5, 0., 0.])), 1.)],
                                 stationary_duration=.05), clock())
        fly(runner, clock, 2.)
    assert runner.pose.position[0] == pytest.approx(-.6, abs=1e-9)
    assert not events(runner, 'collision_contact') and not events(runner, 'motion_truncated')


# ---- 4. the dynamics brake receipt ----

def test_the_dynamics_brake_receipt_reports_the_body_brake_and_the_rotation_rest_apart(tmp_path):
    """A yaw-carrying approach (10 rad / m) toward the wall: the body stops in about 0.19 s, the yaw brakes on its own
    axis for about 1.6 s. brake_s (with brake_distance_m, speed_at_brake_m_s, peak_decel_m_s2) is the body's brake;
    rotation_rest_s is the brake start to the whole pose's rest (rest_time_s, the command's end)."""
    runner, clock, sim = wall_runner(tmp_path, dynamics=True)
    poses = [runner.pose.copy()] + [P([.3 * (i + 1), 0., 0.], yaw=3. * (i + 1)) for i in range(4)]
    legs = [(SegmentPath(a, b), runner.spec.motion.travel_time_along(.3, a, b)) for a, b in zip(poses, poses[1:])]
    runner._start_stage(dict(command_id='c', capture_each=False, remaining=legs, valid_until_monotonic_s=runner.deadline,
                             stationary_duration=.05), clock())
    assert fly(runner, clock, 13.) == []
    [stop] = events(runner, 'lookahead_stop')
    [segment] = [s for s in runner.segments if isinstance(s.path, ChainPath) and s.path.is_stop
                 and abs(s.start - stop['brake_start_s']) <= 1e-12]
    assert stop['brake_s'] == pytest.approx(segment.path.translation_duration, abs=1e-12)
    assert stop['rotation_rest_s'] == pytest.approx(segment.path.duration, abs=1e-12)
    assert stop['brake_s'] < .3 and stop['rotation_rest_s'] > stop['brake_s'] + 1.
    assert stop['body_rest_time_s'] == pytest.approx(stop['brake_start_s'] + stop['brake_s'], abs=1e-12)
    assert stop['rest_time_s'] == pytest.approx(stop['brake_start_s'] + stop['rotation_rest_s'], abs=1e-12)
    body = planned_pose(runner, stop['body_rest_time_s']).position
    assert np.linalg.norm(body - np.asarray(stop['rest_pose'][:3])) <= 1e-9     # the body is at rest by then


# ---- 5. static contact onsets by continuity ----

def _elapsed(previous, result, hold=None):
    emitted = []
    runner = SimpleNamespace(_collision_contacts=set(previous), _static_contact_hold=hold,
                             _lookahead_stats=new_lookahead_stats(), _emit=lambda kind, **kw: emitted.append(kw))
    here = SimpleNamespace(position=np.zeros(3))
    _lookahead_elapsed(runner, 0., .01, here, here, [], result, 'c', .01)
    return emitted, runner


def _static(voxel, at=.5):
    return dict(blocked=True, kind='static_occupied', obstacle_id='voxel:' + voxel, fraction=max(at - 1e-4, 0.),
                contact_fraction=at)


def test_a_static_contact_continued_on_another_voxel_is_not_a_new_onset():
    """repro_onsets (v2 review): the moving chord met voxel 20,9,10; the next interval reported voxel 20,9,9 (its
    tie-break changed at the cut), counted as a second onset of the same contact. The contacts here lie inside their
    intervals; a push deeper at the interval start (contact fraction 0) is never an onset (static escape)."""
    emitted, runner = _elapsed({('static_occupied', 'voxel:20,9,10')}, _static('20,9,9'))
    assert emitted == [] and runner._collision_contacts == {('static_occupied', 'voxel:20,9,9')}
    emitted, _ = _elapsed({('outside', None)}, _static('20,9,9'))              # world box, then a voxel: one contact
    assert emitted == []
    assert len(_elapsed(set(), _static('20,9,9'))[0]) == 1                       # a new contact
    assert len(_elapsed({('dynamic', 'actor')}, _static('20,9,9'))[0]) == 1     # an actor before is another contact
    assert _elapsed(set(), _static('20,9,9', at=0.))[0] == []                    # a push deeper from rest in contact
    emitted, runner = _elapsed(set(), _static('20,9,9'), hold=np.zeros(3))      # at the held pose of the last one
    assert emitted == [] and runner._lookahead_stats['static_recontacts_at_hold'] == 1
    emitted, runner = _elapsed(set(), _static('20,9,9'), hold=np.array([2e-6, 0., 0.]))   # moved since: new
    assert len(emitted) == 1 and runner._static_contact_hold is None
