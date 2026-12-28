"""lookahead_stop_v1 static escape (2026-11-09): static geometry the vehicle already touches at the start of a motion
cuts it only where it would bring the vehicle closer to it than at the start; every other obstacle cuts as before.

Before, a vehicle at rest touching or overlapping the proxy (a grazing cut, a curved-chord sagitta, a brake that only
postponed a contact) was cut at t = 0 by every later motion, also straight away from the wall, and the episode froze.
Collider units on a 0.05 m wall; runner scenarios on the x = 1.0 m wall of test_collision_runtime (a 0.155 m body
touches it at x = 0.845), with and without motion.dynamics, and the unchanged historical prefix_cutoff_v1 trap.
CPU fixtures only."""
from unittest.mock import patch

import numpy as np
import pytest

from activebench.collision import FREE, OCCUPIED, UNKNOWN, FrozenVoxelCollider
from activebench.common.camera import CameraPose
from activebench.runner import SegmentPath
from test_collision_runtime import manual_runner
from test_embodiment_dynamics import advance, clean_audit, dyn_runner
from test_lookahead_stop import events, lookahead_runner, start

P = CameraPose.from_xyz_yaw_pitch


# ---- collider ----

def wall(kind=OCCUPIED, *extra):
    """A 0.05 m grid over [0, 1.5]^3 with a wall at x 0.75-0.80 (and further occupied x-slabs ``extra``)."""
    states = np.full((30, 30, 30), FREE, np.uint8)
    states[15] = kind
    for index in extra:
        states[index] = OCCUPIED
    return FrozenVoxelCollider(states, [0., 0., 0.], .05)


def touching(world, x=.75, y=.72, z=.72):
    """The centre in front of the wall face at x where the sphere touches it: d0 = radius in floating point (the
    zero-length sweep reports a contact)."""
    position = np.array([x - world.radius, y, z])
    while not world.sweep(position, position)['blocked']:
        position[0] = np.nextafter(position[0], x)
    return position


STARTS = dict(touching=touching, overlapping=lambda world: np.array([.75 - .145, .72, .72]))   # 1 cm into the wall
AWAY, INTO, DIAGONAL = np.array([-.2, 0., 0.]), np.array([.2, 0., 0.]), np.array([-.1, .1, .05])


@pytest.mark.parametrize('kind', [OCCUPIED, UNKNOWN])
@pytest.mark.parametrize('state', sorted(STARTS))
def test_a_sphere_in_contact_moves_out_or_holds_but_never_deeper(state, kind):
    world = wall(kind)
    start_xyz = STARTS[state](world)
    label = 'static_occupied' if kind == OCCUPIED else 'unknown'
    for motion in (AWAY, DIAGONAL, np.zeros(3), INTO):    # the historical sweep cuts every motion at its start
        old = world.sweep(start_xyz, start_xyz + motion)
        assert old['blocked'] and old['contact_fraction'] == 0. and old['fraction'] == 0.
    for motion in (AWAY, DIAGONAL, np.zeros(3)):          # out, away-and-along, holding: not cut, no contact flag
        result = world.sweep(start_xyz, start_xyz + motion, static_escape=True, classify=True)
        assert not result['blocked'] and result['fraction'] == 1.
        assert not (result['static_collision'] or result['unknown_or_outside'])
    deeper = world.sweep(start_xyz, start_xyz + INTO, static_escape=True)
    assert deeper['blocked'] and deeper['contact_fraction'] == 0. and deeper['fraction'] == 0.
    assert deeper['kind'] == label and deeper['obstacle_id'].startswith('voxel:15,')


def test_another_obstacle_on_the_escape_path_still_cuts_at_its_own_contact():
    world = wall(OCCUPIED, 4)                            # a second wall at x 0.20-0.25: contact at centre x 0.405
    start_xyz = touching(world)
    result = world.sweep(start_xyz, [.3, .72, .72], static_escape=True)
    assert result['blocked'] and result['kind'] == 'static_occupied' and result['obstacle_id'].startswith('voxel:4,')
    assert result['contact_fraction'] == pytest.approx((start_xyz[0] - .405) / (start_xyz[0] - .3), abs=1e-12)
    clear = start_xyz + (np.array([.3, .72, .72]) - start_xyz) * result['fraction']
    assert world.sweep(clear, clear, static_escape=True)['blocked'] is False
    # Sliding exactly along a wall it touches, the sphere meets the next voxel column at its own contact (closed
    # contact: d <= radius) where that column begins; 1 cm into the wall the next column is already touched and
    # approached, so sliding is a push deeper into it. Leaving the wall is never cut.
    along = world.sweep(start_xyz, start_xyz + [0., .1, 0.], static_escape=True)
    assert along['blocked'] and along['contact_fraction'] == pytest.approx(.3) and along['obstacle_id'] == 'voxel:15,15,14'
    overlap = STARTS['overlapping'](world)
    assert world.sweep(overlap, overlap + [0., .1, 0.], static_escape=True)['contact_fraction'] == 0.


@pytest.mark.parametrize('x', [.155, .15])                  # on the shrunk world-box face, and beyond it
def test_the_world_box_lets_a_start_on_or_beyond_a_face_move_back_in_but_not_further_out(x):
    world = wall(FREE)
    start_xyz = np.array([x, .7, .7])
    assert start_xyz[0] <= world.origin[0] + world.radius
    for motion in ([.2, 0., 0.], [0., .2, 0.], [.1, -.1, .1], [0., 0., 0.]):   # inward, along, inward diagonal, hold
        assert world.sweep(start_xyz, start_xyz + motion)['kind'] == 'outside'         # historical: cut at 0
        assert not world.sweep(start_xyz, start_xyz + motion, static_escape=True)['blocked']
    outward = world.sweep(start_xyz, start_xyz + [-.1, .1, 0.], static_escape=True, classify=True)
    assert outward['blocked'] and outward['kind'] == 'outside' and outward['contact_fraction'] == 0.
    assert outward['unknown_or_outside']
    # every other face cuts where the sphere reaches it (upper y face at 1.5 - 0.155)
    across = world.sweep(start_xyz, [x, 1.5, .7], static_escape=True)
    assert across['kind'] == 'outside' and across['contact_fraction'] == pytest.approx((1.345 - .7) / .8)


def test_a_centre_inside_a_voxel_may_leave_through_its_nearest_face_only():
    """Signed distance inside the box (unreachable from a clear start, defined for completeness)."""
    states = np.full((30, 30, 30), FREE, np.uint8)
    states[15, 15, 15] = OCCUPIED                          # [0.75, 0.80]^3; the centre 1 cm inside the x = 0.75 face
    world = FrozenVoxelCollider(states, [0., 0., 0.], .05)
    inside = np.array([.76, .775, .775])
    assert not world.sweep(inside, inside + [-.1, 0., 0.], static_escape=True)['blocked']   # out through the face
    assert not world.sweep(inside, inside + [0., .01, 0.], static_escape=True)['blocked']   # along it
    assert world.sweep(inside, inside + [.01, 0., 0.], static_escape=True)['contact_fraction'] == 0.   # deeper


def _box_distance(points, lower, upper):
    offset = points - np.clip(points, lower, upper)
    return np.sqrt(np.einsum('ij,ij->i', offset, offset))


def test_the_escape_is_exact_on_random_segments_and_changes_nothing_from_a_clear_start():
    """Random clutter: from a clear start the escape sweep equals the historical one; from a start in contact, every
    voxel touched at the start stays at least as far as it was up to the cut, and every other voxel beyond the
    radius (checked on 200 samples per segment)."""
    rng = np.random.default_rng(7)
    states = np.where(rng.random((16, 16, 16)) < .04, OCCUPIED, FREE).astype(np.uint8)
    world = FrozenVoxelCollider(states, [0., 0., 0.], .05, body_radius=.05, margin=.005)
    lower = np.argwhere(states == OCCUPIED) * .05
    upper, radius = lower + .05, world.radius
    clear = touched = deeper = 0
    for _ in range(600):
        start_xyz = rng.uniform(.1, .7, 3)                  # inside the world box (its faces at 0.055 and 0.745)
        end_xyz = np.clip(start_xyz + rng.normal(0., .08, 3), .1, .7)
        historical, escape = world.sweep(start_xyz, end_xyz), world.sweep(start_xyz, end_xyz, static_escape=True)
        if world.clearpose(start_xyz):
            clear += 1
            assert escape == historical
            continue
        touched += 1
        deeper += escape['blocked'] and escape['contact_fraction'] == 0.
        reach = escape['contact_fraction'] if escape['blocked'] else 1.
        if reach == 0.:
            continue
        # up to the cut (exclusive) or the whole segment (inclusive)
        fractions = np.linspace(0., reach, 200, endpoint=not escape['blocked'])
        samples = start_xyz + fractions[:, None] * (end_xyz - start_xyz)
        d0 = _box_distance(start_xyz[None], lower, upper)
        for k in range(len(lower)):
            distance = _box_distance(samples, lower[k], upper[k])
            if d0[k] ** 2 <= radius * radius:
                assert distance.min() >= d0[k] - 1e-12
            else:
                assert distance.min() > radius - 1e-12
    assert clear > 100 and touched > 20 and deeper > 0


# ---- runner: the frozen-in-contact state ----

def place(runner, xyz):
    """Put the vehicle at rest at xyz: the state an earlier cut left it in, touching or overlapping the proxy."""
    pose = P(xyz)
    runner._initial_pose, runner.pose = pose, pose.copy()


def in_contact(runner, state):
    """The x = 1.0 wall: touching (d0 = radius in floating point) or 1 cm into it."""
    if state == 'overlapping':
        return [1. - .145, 0., 0.]
    return touching(runner.collider, x=1., y=0., z=0.).tolist()


def walk(runner, clock, seconds, dt=.01):
    xs = []
    for _ in range(int(round(seconds / dt))):
        clock.sleep(dt)
        runner._advance(clock())
        xs.append(runner.pose.position[0])
    return xs


@pytest.mark.parametrize('state', sorted(STARTS))
def test_lookahead_a_vehicle_frozen_in_contact_moves_away_and_a_push_deeper_is_cut_at_once(tmp_path, state):
    runner, clock, sim = lookahead_runner(tmp_path, reaction_s=.3)
    place(runner, in_contact(runner, state))
    x0 = runner.pose.position[0]
    walk(runner, clock, .2)                               # resting against the wall is not a contact
    assert not events(runner, 'collision_contact') and not events(runner, 'hover_contact')
    start(runner, clock, [(SegmentPath(runner.pose, P([1.5, 0., 0.])), 1.)], 'into')
    xs = walk(runner, clock, 1.)
    assert max(xs) <= x0 and runner.active is None        # never deeper; the command ended at once
    [stop] = events(runner, 'lookahead_stop')             # the look-ahead sees the contact at the stop time
    assert stop['time_to_contact_s'] == 0. and stop['collision']['kind'] == 'static_occupied'
    # A start from rest stopped at its first control instant holds (contact placement fix, 2026-11-09); before, its
    # brake from the committed speed ran into the wall and was cut at its start (an impact).
    assert stop['start_from_rest'] and stop['brake_s'] == 0. and runner.pose.position[0] == x0
    assert not events(runner, 'motion_truncated') and not events(runner, 'collision_contact')
    assert runner._collision_outcomes['into']['reason'] == 'lookahead_stop'
    away = [.3, .2, 0.]
    start(runner, clock, [(SegmentPath(runner.pose, P(away, yaw=.5)), 1.5)], 'away')
    walk(runner, clock, 2.)
    assert runner.pose.as_list() == pytest.approx(P(away, yaw=.5).as_list())   # not frozen: the whole move executed
    assert not events(runner, 'motion_truncated') and not events(runner, 'collision_contact')
    assert len(events(runner, 'lookahead_stop')) == 1


@pytest.mark.parametrize('state', sorted(STARTS))
def test_lookahead_the_elapsed_sweep_alone_lets_the_vehicle_out_and_cuts_a_push_deeper(tmp_path, state):
    """The look-ahead skipped: the elapsed-interval sweep applies the same rule to executed motion."""
    runner, clock, sim = lookahead_runner(tmp_path, reaction_s=.3)
    place(runner, in_contact(runner, state))
    x0 = runner.pose.position[0]
    with patch('activebench.collision_motion.lookahead_stop', return_value=False):
        start(runner, clock, [(SegmentPath(runner.pose, P([1.5, 0., 0.])), 1.)], 'into')
        walk(runner, clock, .2)
        [cut] = events(runner, 'motion_truncated')
        assert cut['first_block_time_s'] == 0. and runner.pose.position[0] == x0
        walk(runner, clock, .9)
        start(runner, clock, [(SegmentPath(runner.pose, P([.3, 0., 0.])), 1.)], 'away')
        walk(runner, clock, 1.2)
    assert runner.pose.position[0] == pytest.approx(.3) and len(events(runner, 'motion_truncated')) == 1


@pytest.mark.parametrize('state', sorted(STARTS))
def test_lookahead_with_dynamics_a_vehicle_frozen_in_contact_moves_away_and_never_deeper(tmp_path, state):
    runner, clock, sim = dyn_runner(tmp_path, wall=True)
    place(runner, in_contact(runner, state))
    x0 = runner.pose.position[0]
    start(runner, clock, [(SegmentPath(runner.pose, P([1.5, 0., 0.])), 3.)], 'into')
    rows = advance(runner, clock, 1.)
    # the look-ahead predicts the contact where the motion would begin after tau; the stop from rest never moves
    assert max(r[1].position[0] for r in rows) <= x0 and runner.active is None
    [stop] = events(runner, 'lookahead_stop')
    assert stop['collision']['kind'] == 'static_occupied' and stop['brake_distance_m'] == 0.
    assert not events(runner, 'motion_truncated') and not events(runner, 'collision_contact')
    start(runner, clock, [(SegmentPath(runner.pose, P([.3, .2, 0.])), 2.)], 'away')
    advance(runner, clock, 3.)
    assert runner.pose.position == pytest.approx([.3, .2, 0.], abs=1e-9)        # not frozen
    assert not events(runner, 'motion_truncated') and not events(runner, 'collision_contact')
    clean_audit(runner)


@pytest.mark.parametrize('state', sorted(STARTS))
def test_lookahead_with_dynamics_the_elapsed_sweep_alone_cuts_a_push_deeper_as_an_impact(tmp_path, state):
    runner, clock, sim = dyn_runner(tmp_path, wall=True)
    place(runner, in_contact(runner, state))
    x0 = runner.pose.position[0]
    with patch('activebench.collision_motion.lookahead_stop', return_value=False):
        start(runner, clock, [(SegmentPath(runner.pose, P([1.5, 0., 0.])), 3.)], 'into')
        rows = advance(runner, clock, 1.)
        [cut] = events(runner, 'motion_truncated')
        assert cut['rotation_policy'] == 'hold_whole_pose_impact' and cut['collision']['contact_fraction'] == 0.
        assert max(r[1].position[0] for r in rows) <= x0 + 1e-9 and runner._dyn_stats['contact_impacts'] == 1
        start(runner, clock, [(SegmentPath(runner.pose, P([.3, 0., 0.])), 2.)], 'away')
        advance(runner, clock, 3.)
    assert runner.pose.position[0] == pytest.approx(.3, abs=1e-9) and len(events(runner, 'motion_truncated')) == 1


@pytest.mark.parametrize('state', sorted(STARTS))
def test_prefix_cutoff_keeps_the_historical_trap(tmp_path, state):
    """prefix_cutoff_v1 is unchanged: from a start in contact even motion straight away is cut at its start."""
    runner, clock, sim = manual_runner(tmp_path)
    place(runner, in_contact(runner, state))
    x0 = runner.pose.position[0]
    runner._start_stage(dict(command_id='away', valid_until_monotonic_s=runner.deadline, capture_each=False,
                             remaining=[(SegmentPath(runner.pose, P([.3, 0., 0.])), 1.)]), clock())
    walk(runner, clock, 1.2)
    [cut] = events(runner, 'motion_truncated')
    assert cut['command_id'] == 'away' and cut['first_block_time_s'] == 0. and runner.pose.position[0] == x0
    assert runner._collision_outcomes['away']['reason'] == 'execution_obstructed'


# ---- floating point: tangent motion in contact (interpolation roundoff) ----

def fixture_wall():
    """The collider of the runner fixtures: the x = 1.0 m wall, 0.1 m voxels from -1 (columns [0, 0.1] in y and z)."""
    states = np.full((50, 30, 30), FREE, np.uint8)
    states[20] = OCCUPIED
    return FrozenVoxelCollider(states, [-1., -1., -1.], .1)


def chords(start_xyz, end_xyz, n=125):
    """The 10 ms chords of a 1.25 s SegmentPath. Interpolation ((1 - l) x0 + l x0) moves a coordinate held constant by
    an ulp on some of them."""
    path = SegmentPath(P(list(start_xyz)), P(list(end_xyz)))
    points = np.array([path.pose_at(k / n).position for k in range(n + 1)])
    return points[:-1], points[1:]


@pytest.mark.parametrize('along', [[0., .06, 0.], [0., 0., .06]])   # a slide and a climb inside one voxel column
@pytest.mark.parametrize('z', [.02, 0.])                              # z = 0: on the boundary of two wall voxels
def test_tangent_motion_along_a_touched_wall_is_not_cut_by_interpolation_roundoff(along, z):
    world = fixture_wall()
    start_xyz = touching(world, x=1., y=.02, z=z)
    a, b = chords(start_xyz, start_xyz + along)
    assert (b[:, 0] > a[:, 0]).any()                     # some chords move an ulp toward the wall
    assert not any(world.sweep(p0, p1, static_escape=True)['blocked'] for p0, p1 in zip(a, b))
    assert world.sweep(a[0], a[0] + [1e-9, 0., 0.], static_escape=True)['contact_fraction'] == 0.   # 1 nm deeper is


def test_tangent_motion_along_a_world_box_face_the_start_is_on_is_not_cut_by_interpolation_roundoff():
    world = fixture_wall()
    start_xyz = np.array([.013, world.origin[1] + world.radius, .017])   # on the shrunk -y face
    a, b = chords(start_xyz, start_xyz + [.6, 0., .2])
    assert (b[:, 1] < a[:, 1]).any()                     # some chords move an ulp further out
    assert not any(world.sweep(p0, p1, static_escape=True)['blocked'] for p0, p1 in zip(a, b))
    outward = world.sweep(a[0], a[0] + [0., -1e-9, 0.], static_escape=True)
    assert outward['kind'] == 'outside' and outward['contact_fraction'] == 0.   # 1 nm further out is a push deeper


TANGENT = dict(wall_slide=([1., .02, .02], [0., .06, 0.]), wall_climb=([1., .02, .02], [0., 0., .06]),
               face=(None, [.06, 0., .02]))


@pytest.mark.parametrize('dynamics', [False, True])
@pytest.mark.parametrize('case', sorted(TANGENT))
def test_lookahead_tangent_motion_in_contact_runs_without_stops_cuts_or_contacts(tmp_path, case, dynamics):
    """0.1 m/s along the touched x = 1.0 wall inside one voxel column, or along the touched world-box -y face. The
    commanded path, the look-ahead pieces, the brake and (dynamics) the executed path move the held coordinate by an
    ulp toward the contact; nothing stops, cuts or records a contact."""
    runner, clock, sim = dyn_runner(tmp_path, wall=True) if dynamics else lookahead_runner(tmp_path, reaction_s=.3)
    wall_at, motion = TANGENT[case]
    if wall_at is None:
        start_xyz = np.array([.013, runner.collider.origin[1] + runner.collider.radius, .017])
    else:
        start_xyz = touching(runner.collider, *wall_at)
    assert runner.collider.sweep(start_xyz, start_xyz)['blocked']   # in contact (the historical sweep: frozen)
    place(runner, start_xyz.tolist())
    goal = (start_xyz + motion).tolist()
    start(runner, clock, [(SegmentPath(runner.pose, P(goal)), .6)], 'along')
    walk(runner, clock, 1.5)
    assert runner.pose.position == pytest.approx(goal, abs=1e-12) and runner.active is None
    for kind in ('lookahead_stop', 'motion_truncated', 'collision_contact', 'hover_contact'):
        assert not events(runner, kind), kind
    if dynamics:
        clean_audit(runner)


def test_lookahead_a_slide_along_a_touched_wall_brakes_short_of_the_next_column(tmp_path):
    """0.48 m/s for 0.6 m along the touched wall: the look-ahead stops for the next wall column (y >= 0.1, met at its
    own contact) and the vehicle comes to rest before it, inside the start column, without a cut or a contact. The
    stop comes at the slide's first control instant, so it holds the vehicle at its start (contact placement,
    2026-11-09; before, the brake from the committed speed rested on in the column)."""
    runner, clock, sim = lookahead_runner(tmp_path, reaction_s=.3)
    start_xyz = touching(runner.collider, x=1., y=.02, z=0.)
    place(runner, start_xyz.tolist())
    start(runner, clock, [(SegmentPath(runner.pose, P((start_xyz + [0., .6, 0.]).tolist())), 1.25)], 'slide')
    xs = walk(runner, clock, 1.5)
    [stop] = events(runner, 'lookahead_stop')
    assert stop['collision']['obstacle_id'].startswith('voxel:20,11,')
    assert not events(runner, 'motion_truncated') and not events(runner, 'collision_contact')
    assert stop['start_from_rest'] and stop['brake_s'] == 0.
    assert start_xyz[1] <= runner.pose.position[1] < .1 and runner.active is None
    assert max(xs) <= start_xyz[0] + 1e-12


# ---- accounting: a push deeper from rest in contact ----

@pytest.mark.parametrize('state', sorted(STARTS))
def test_lookahead_repeated_pushes_from_a_resting_contact_are_cuts_not_new_contact_onsets(tmp_path, state):
    """Each push into the wall the vehicle rests against is cut at its start (its impact record); the rests between
    them are no contact, and no push is a new collision_contact onset (the contact exists at its start). The elapsed
    sweep alone: with the look-ahead each push is stopped at its first control instant from rest and held (contact
    placement, 2026-11-09), with neither a cut nor an onset (the last three pushes)."""
    runner, clock, sim = lookahead_runner(tmp_path, reaction_s=.3)
    place(runner, in_contact(runner, state))
    x0, xs = runner.pose.position[0], []
    with patch('activebench.collision_motion.lookahead_stop', return_value=False):
        for k in range(3):
            start(runner, clock, [(SegmentPath(runner.pose, P([1.5, 0., 0.])), .4)], 'into%d' % k)
            xs += walk(runner, clock, .5)             # each cut command ends (its clock) before the next
    assert max(xs) <= x0
    assert [e['command_id'] for e in events(runner, 'motion_truncated')] == ['into0', 'into1', 'into2']
    assert not events(runner, 'collision_contact') and not events(runner, 'hover_contact')
    for k in range(3):                                # within the fixture's 3 s episode
        start(runner, clock, [(SegmentPath(runner.pose, P([1.5, 0., 0.])), .4)], 'held%d' % k)
        xs += walk(runner, clock, .4)
    assert max(xs) <= x0 and len(events(runner, 'motion_truncated')) == 3 and not events(runner, 'collision_contact')
    assert [s['start_from_rest'] for s in events(runner, 'lookahead_stop')] == [True] * 3


def test_lookahead_an_arrival_at_the_wall_is_still_a_contact_onset(tmp_path):
    """The onset rule only leaves out contacts that exist at an interval start: reaching the wall from free space
    (the look-ahead skipped, so the elapsed sweep cuts) is one collision_contact."""
    runner, clock, sim = lookahead_runner(tmp_path, reaction_s=.3)
    with patch('activebench.collision_motion.lookahead_stop', return_value=False):
        start(runner, clock, [(SegmentPath(runner.pose, P([1.5, 0., 0.])), 1.)], 'arrive')
        walk(runner, clock, 1.2)
    [onset] = events(runner, 'collision_contact')
    assert onset['command_id'] == 'arrive' and onset['collision']['kind'] == 'static_occupied'
    assert onset['collision']['contact_fraction'] > 0.
    [cut] = events(runner, 'motion_truncated')
    assert cut['command_id'] == 'arrive' and runner.pose.position[0] < .845
