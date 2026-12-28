"""Host-only collision execution; method proposals and anchors stay untouched."""
import bisect
import collections
import math
import time

import numpy as np

from activebench.humans import RecordedHumanTimeUnavailable


class TruncatedPath:
    """Freeze translation at a reached prefix; retain the original rotation clock (prefix_cutoff_v1), or, with
    hold_rotation (a lookahead_stop_v1 stop), freeze the whole pose there."""

    def __init__(self, original, fraction, hold_rotation=False):
        self.original = original
        self.fraction = float(fraction)
        self.hold_rotation = bool(hold_rotation)
        self.start = original.start.copy()
        self.stop = original.pose_at(self.fraction).position.copy()
        self.target = self.pose_at(1.)
        self.length = self.distance_between(0., 1.)
        self.is_scan = getattr(original, 'is_scan', False)
        self.profile = getattr(original, 'profile', None)

    def pose_at(self, fraction):
        if self.hold_rotation:
            return self.original.pose_at(min(fraction, self.fraction))
        pose = self.original.pose_at(fraction)
        if fraction > self.fraction:
            pose.position = self.stop.copy()
        return pose

    def distance_between(self, left, right):
        left, right = min(left, self.fraction), min(right, self.fraction)
        if hasattr(self.original, 'distance_between'):
            return self.original.distance_between(left, right)
        return max(0., right-left) * self.original.length

    def moves_between(self, left, right):
        if self.hold_rotation:
            left, right = min(left, self.fraction), min(right, self.fraction)
        a, b = self.pose_at(left), self.pose_at(right)
        if self.is_scan and right > left:
            return True
        if self.profile is not None:
            start = self.profile.state(left*self.profile.duration_s)
            end = self.profile.state(right*self.profile.duration_s)
            if start['yaw_rad'] != end['yaw_rad']:
                return True
        return (self.distance_between(left, right) > 0 or
                not np.allclose(a.rotation_matrix(), b.rotation_matrix(), atol=1e-12, rtol=0))


class BrakePath:
    """lookahead_stop_v1 brake: the committed trajectory from the stop time t0, its clock slowed at a constant
    deceleration to rest over t_brake (committed time t0 + u - u^2 / (2 t_brake) at real time t0 + u), so position and
    rotation keep following the committed path without a velocity step. ``segments`` is a frozen copy of the
    committed segments, evaluated as executed poses.

    Its clock is not uniform (contact placement fix, 2026-11-09): a cut bisects the executed position along the elapsed
    chord (_cut_fraction) instead of mapping the chord fraction linearly onto the decelerating clock, which put the held
    pose up to a dt^2 / 8 (31 um at 2.5 m/s^2 and 10 ms) past the chord's 1 um retreat, inside the contact sphere; and
    the committed vertices it passes are knots, so no elapsed chord or look-ahead piece cuts a committed corner."""

    is_scan = False
    profile = None
    nonuniform_clock = True

    def __init__(self, segments, initial, t0, t_brake):
        self._segments, self._initial = segments, initial
        self.t0, self.t_brake = float(t0), float(t_brake)
        self._knots = self._committed_knots()
        self.start, self.target = self.pose_at(0.), self.pose_at(1.)
        self.length = self.distance_between(0., 1.)

    def committed_time(self, fraction):
        u = float(np.clip(fraction, 0., 1.)) * self.t_brake
        return self.t0 + u - u * u / (2. * self.t_brake)

    def _committed_knots(self):
        """Local brake times (s) at which the committed time passes a committed vertex in (t0, t0 + t_brake / 2):
        a committed segment start or end, a route vertex, a takeoff height knot, a committed path's own knot."""
        tb, end = self.t_brake, self.t0 + self.t_brake / 2.
        stamps = set()
        for segment in self._segments[_first_ending_after(self._segments, self.t0):]:
            if segment.start >= end:
                break
            stamps.update((segment.start, segment.end))
            path = segment.path
            if getattr(path, '_cum', None) is not None and getattr(path, 'length', 0.) > 0.:
                stamps.update(segment.start + float(value) / path.length * segment.duration for value in path._cum)
            stamps.update(segment.start + stamp for stamp, _ in
                          getattr(getattr(segment.path, 'profile', None), 'height_knots', ()))
            knots = getattr(segment.path, 'knot_times', None)
            if knots is not None:
                stamps.update(segment.start + knot for knot in knots())
        result = set()
        for stamp in stamps:
            if self.t0 < stamp < end:
                u = tb - math.sqrt(max(tb * tb - 2. * tb * (stamp - self.t0), 0.))   # inverse of committed_time
                if 0. < u < tb:
                    result.add(u)
        return sorted(result)

    def knot_times(self):
        return list(self._knots)

    def curved_spans(self):
        return []

    def pose_at(self, fraction):
        from activebench.realtime_runner import _pose_on_segments
        return _pose_on_segments(self._segments, self._initial, self.committed_time(fraction)).copy()

    def distance_between(self, left, right, samples=16):
        if right <= left:
            return 0.
        points = [self.pose_at(f).position for f in np.linspace(left, right, samples + 1)]
        return float(sum(np.linalg.norm(b - a) for a, b in zip(points, points[1:])))

    def moves_between(self, left, right):
        a, b = self.pose_at(left), self.pose_at(right)
        return (self.distance_between(left, right) > 0
                or not np.allclose(a.rotation_matrix(), b.rotation_matrix(), atol=1e-12, rtol=0))


def planned_pose(runner, stamp):
    """Evaluate a controller proposal only at an already elapsed wall-clock time.

    Segments are appended in time order and never overlap, so the bisection in
    _pose_on_segments returns what the original linear scan over every earlier
    segment returned (continuous commands accumulate thousands of segments).
    """
    from activebench.realtime_runner import _pose_on_segments
    return _pose_on_segments(runner.segments, runner._initial_pose, stamp).copy()


def _first_ending_after(segments, stamp):
    return bisect.bisect_right(segments, stamp, key=lambda segment: segment.end)


def _segment_at(runner, left, right):
    index = _first_ending_after(runner.segments, left)  # earlier segments end at or before left
    if index < len(runner.segments) and runner.segments[index].start < right:
        return runner.segments[index]
    return None  # later segments start no earlier than this one


def _profile_segments(runner):
    """Segments carrying a height profile (takeoff), cached per segment list.

    Their knots can lie beyond a lease-shortened end, so they are always scanned.
    """
    segments = runner.segments
    key = (id(segments), len(segments), id(segments[0]) if segments else None, id(segments[-1]) if segments else None)
    cached = getattr(runner, '_collision_profile_cache', None)
    if cached is None or cached[0] != key:
        cached = (key, [s for s in segments if getattr(getattr(s.path, 'profile', None), 'height_knots', ())])
        runner._collision_profile_cache = cached
    return cached[1]


def _cut_fraction(segment, left, right, result):
    """Invert the original path clock, including monotone smooth vertical legs."""
    a, b = (left-segment.start)/segment.duration, (right-segment.start)/segment.duration
    if getattr(segment.path, 'profile', None) is None and not getattr(segment.path, 'nonuniform_clock', False):
        return a + (b-a)*result['fraction']
    p0, p1 = segment.path.pose_at(a).position, segment.path.pose_at(b).position
    delta = p1-p0
    denominator = float(delta@delta)
    if denominator == 0:
        return a
    target = result['fraction']
    lo, hi = a, b
    for _ in range(45):
        middle = (lo+hi)/2
        progress = float((segment.path.pose_at(middle).position-p0)@delta)/denominator
        if progress < target:
            lo = middle
        else:
            hi = middle
    return lo


def _lookahead_response(runner):
    return getattr(getattr(runner, 'spec', None), 'collision_response', None) == 'lookahead_stop_v1'


def _clear_cut(runner, segment, left, cut):
    """lookahead_stop_v1 (contact placement fix, 2026-11-09): (cut, placement receipt) with the held pose (the executed
    pose at ``cut``) clear of the static proxy (collider.clearpose). _cut_fraction places the cut where the executed
    position's progress along the elapsed chord reaches the sweep's safe fraction (1 um before the chord's contact);
    on a curved executed piece the executed pose there lies off the chord by up to its sagitta, toward the obstacle on
    an outer bend, so it may still be inside. The cut then backs off along the executed path to the latest pose with
    a HOLD_CLEARANCE_M margin (the straight cut's own 1 um retreat; a pose only just clear would sit inside the static
    escape's touched band, where an in-place turn drifting nanometres toward the wall is a push deeper), bisection on
    the local clock, never before the interval start (already executed); when the interval start itself is within the
    margin, the latest strictly clear pose. An interval that starts in static contact (the static escape) keeps the
    sweep's cut, at most at its start; it never goes deeper."""
    path, collider = segment.path, runner.collider
    held = path.pose_at(cut).position
    if collider.clearpose(held):
        return cut, dict(rule='executed_path_clear_v1', backoff_m=0.)
    lo = min(max((left - segment.start) / segment.duration, 0.), cut)
    if lo >= cut or not collider.clearpose(path.pose_at(lo).position):
        return cut, dict(rule='executed_path_clear_v1', backoff_m=0., start_in_contact=True)
    margin = HOLD_CLEARANCE_M if collider.clear_by(path.pose_at(lo).position, HOLD_CLEARANCE_M) else 0.

    def clear(fraction):
        position = path.pose_at(fraction).position
        return collider.clear_by(position, margin) if margin else collider.clearpose(position)
    hi = cut
    for _ in range(64):
        middle = .5 * (lo + hi)
        if middle <= lo or middle >= hi:
            break
        if clear(middle):
            lo = middle
        else:
            hi = middle
    return lo, dict(rule='executed_path_clear_v1', chord_fraction=cut, hold_margin_m=margin,
                    backoff_m=float(np.linalg.norm(path.pose_at(lo).position - held)))


def _truncate(runner, segment, left, right, result, observed_end):
    cut = _cut_fraction(segment, left, right, result)
    placement = None
    if _lookahead_response(runner):
        cut, placement = _clear_cut(runner, segment, left, cut)
    if getattr(runner, 'dynamics', None) is not None:
        _truncate_dynamics(runner, segment, cut, result, observed_end, placement)
    else:
        _truncate_prefix(runner, segment, cut, result, observed_end, placement)
    if placement is not None and result['kind'] != 'dynamic':
        runner._static_contact_hold = segment.path.stop.copy()   # the held pose of this static contact


def _truncate_prefix(runner, segment, cut, result, observed_end, placement=None):
    segment.path = TruncatedPath(segment.path, cut)
    # Cancel the unexecuted suffix, including later waypoints in a capture-last
    # action. No alternate target, route, or candidate is generated here.
    runner.segments[:] = [s for s in runner.segments
                          if s.command_id != segment.command_id or s.start <= segment.start]
    active = runner.active
    if active is None or active['command_id'] != segment.command_id:
        raise RuntimeError('collision belongs to no active controller command')
    active['remaining'] = []
    active['truncated'] = True
    active['truncation_reason'] = result['kind']
    active.pop('stop_reason', None)   # a contact during a look-ahead brake: reported as the contact cut it is
    active['nominal_end_monotonic_s'] = runner.epoch + segment.start + segment.duration
    active['end_monotonic_s'] = min(active['valid_until_monotonic_s'], active['nominal_end_monotonic_s'])
    runner._collision_outcomes[segment.command_id] = dict(
        status='truncated', target_reached=False, reason='execution_obstructed',
        command_id=segment.command_id,
        first_block_time_s=segment.start + segment.duration*cut,
        feedback_scope='local execution receipt; no collider geometry or world pose')
    runner._emit('motion_truncated', command_id=segment.command_id,
        observed_time_s=observed_end, first_block_time_s=segment.start+segment.duration*cut,
        original_target=segment.path.original.target.as_list(), actual_stop=segment.path.stop.tolist(),
        original_segment_fraction=cut, collision=result, evaluator_only=True,
        rotation_policy='retain_original_segment_clock', subsequent_waypoints='cancelled',
        **({} if placement is None else dict(cut_placement=placement)))


def _truncate_dynamics(runner, segment, cut, result, observed_end, placement=None):
    """Declared dynamics: a contact is an impact. The executed path is cut at the contact and the whole pose held
    there; every later segment is cancelled whatever its owner (a carry during tau, a residual stop); the outcome is
    recorded for the segment's owner and for the active command. Excluded from the dynamics audit."""
    stamp = segment.start + segment.duration * cut
    original = segment.path
    segment.path = TruncatedPath(original, cut, hold_rotation=True)
    segment.end = min(segment.end, stamp)
    runner.segments[:] = [s for s in runner.segments if s.start <= segment.start]
    owners = [segment.command_id]
    active = runner.active
    if active is not None and active['command_id'] not in owners:
        owners.append(active['command_id'])
    if active is not None:
        active['remaining'] = []
        active['truncated'] = True
        active['truncation_reason'] = result['kind']
        active.pop('stop_reason', None)   # a contact during a look-ahead brake: reported as the contact cut it is
        active['nominal_end_monotonic_s'] = active['end_monotonic_s'] = runner.epoch + max(stamp, runner.elapsed)
    for owner in owners:
        runner._collision_outcomes[owner] = dict(status='truncated', target_reached=False,
            reason='execution_obstructed', command_id=owner, first_block_time_s=stamp,
            feedback_scope='local execution receipt; no collider geometry or world pose')
    runner._dyn_stats['contact_impacts'] = runner._dyn_stats.get('contact_impacts', 0) + 1
    runner._emit('motion_truncated', command_id=segment.command_id, active_command_id=None if active is None else
        active['command_id'], observed_time_s=observed_end, first_block_time_s=stamp,
        original_target=original.target.as_list(), actual_stop=segment.path.stop.tolist(),
        original_segment_fraction=cut, collision=result, evaluator_only=True,
        rotation_policy='hold_whole_pose_impact', subsequent_waypoints='cancelled',
        **({} if placement is None else dict(cut_placement=placement)))


def _hover_contact(runner, left, right, result, observed_end):
    active = runner.active
    if active is None or active.get('truncated'):
        return
    active.update(truncated=True, truncation_reason=result['kind'], remaining=[])
    stamp = left+(right-left)*result['contact_fraction']
    runner._collision_outcomes[active['command_id']] = dict(status='truncated', target_reached=False,
        reason='execution_obstructed', command_id=active['command_id'], first_block_time_s=stamp,
        feedback_scope='local execution receipt; no collider geometry or world pose')
    runner._emit('hover_contact', command_id=active['command_id'], first_block_time_s=stamp,
                 observed_time_s=observed_end, collision=result, evaluator_only=True,
                 response='hold position; no impulse or push response simulated')


LOOKAHEAD_STEP_S = .05  # time lattice of the look-ahead's dynamic intervals (actors move <= ~7 cm per step)
LOOKAHEAD_CHECK_PERIOD_S = .05  # 20 Hz checks: a stop comes at most one check period inside the window
# A window whose positions stay within LOOKAHEAD_MOVING_M of its start is an in-place turn (waypoint rounding moves
# camera-frame turns by nanometres) and never stopped; a stop must postpone a dynamic contact by LOOKAHEAD_POSTPONE_S.
LOOKAHEAD_MOVING_M = 1e-4
LOOKAHEAD_POSTPONE_S = 1e-3
HOLD_CLEARANCE_M = 1e-6   # a backed-off static cut holds the body this far clear (the sweep cut's own retreat; _clear_cut)
# A static contact whose interval starts within this distance of the held pose of the last static contact cut is the
# same stuck contact (no new onset): the sweep's 1 um retreat scale.
STATIC_HOLD_TOLERANCE_M = 1e-6


def new_lookahead_stats():
    """Evaluator-only counters of lookahead_stop_v1 (manifest collision statistics)."""
    return dict(checks=0, static_sweeps=0, dynamic_queries=0, dynamic_sweeps=0, unavoidable_dynamic=0,
                postponed_dynamic=0, static_recontacts_at_hold=0, wall_s=0., max_wall_s=0.,
                stops_by_kind=collections.Counter())


def _contact(result):
    """Fraction of the swept leg at the first contact (the safe prefix fraction when no contact point is given)."""
    value = result.get('contact_fraction')
    return float(result['fraction'] if value is None else value)


def _lookahead_samples(runner, left, right):
    """Times in [left, right] (s since epoch) at which the committed trajectory is sampled: the window ends, every
    segment start/end and takeoff height knot inside, and a LOOKAHEAD_STEP_S lattice. Straight legs between samples
    are exact for the static sweep; the lattice bounds the actors' interval boxes."""
    times = {left, right}
    times.update(left + k * LOOKAHEAD_STEP_S for k in range(1, int((right - left) / LOOKAHEAD_STEP_S) + 1)
                 if left + k * LOOKAHEAD_STEP_S < right)
    for segment in runner.segments[_first_ending_after(runner.segments, left):]:
        if segment.start >= right:
            break
        times.update(value for value in (segment.start, segment.end) if left < value < right)
        knots = getattr(segment.path, 'knot_times', None)
        if knots is not None:   # executed-path pieces (declared dynamics only)
            times.update(segment.start + k for k in knots() if left < segment.start + k < right)
            for a, b in segment.path.curved_spans():
                _curved_lattice(times, max(left, segment.start + a), min(right, segment.start + b, segment.end))
    for segment in _profile_segments(runner):
        times.update(segment.start + stamp for stamp, _ in segment.path.profile.height_knots
                     if left < segment.start + stamp < right)
    return sorted(times)


LOOKAHEAD_CURVED_STEP_S = .0125  # look-ahead lattice on curved executed pieces (chord sagitta <= beta A dt^2 / 8)


def _curved_lattice(times, left, right):
    if right <= left:
        return
    count = int(math.ceil((right - left) / LOOKAHEAD_CURVED_STEP_S))
    times.update(left + (right - left) * k / count for k in range(count + 1))


def _overlaps(obstacles, lower, upper):
    for obstacle in obstacles:
        a, b = np.asarray(obstacle['bounds_start'], float), np.asarray(obstacle['bounds_end'], float)
        lo, hi = np.minimum(a[0], b[0]), np.maximum(a[1], b[1])
        if np.all(lo <= upper) and np.all(hi >= lower):
            return True
    return False


def _lookahead_static_clear_until(runner, key, times, positions):
    """Static sweep of the committed path, incrementally per command (the static proxy never changes): the first
    blocked (time, result) or None. The cache restarts when the committed segments change. Each piece escapes the
    static geometry touched at its own start (static_escape), as the elapsed sweep does each interval."""
    cache = runner._lookahead_static
    if cache.get('key') != key:
        cache.clear()
        cache.update(key=key, clear_until=times[0])
    for (t0, p0), (t1, p1) in zip(zip(times, positions), zip(times[1:], positions[1:])):
        if t1 <= cache['clear_until'] + 1e-12:
            continue
        result = runner.collider.sweep(p0, p1, static_escape=True)
        runner._lookahead_stats['static_sweeps'] += 1
        if result['blocked']:
            return t0 + (t1 - t0) * _contact(result), result
        cache['clear_until'] = t1
    return None


def _touching(runner, position, stamp):
    """Ids of the actors whose bodies already meet the vehicle's sphere at ``stamp``."""
    ids = set()
    for obstacle in runner.sim.collision_obstacles(stamp, stamp):
        if runner.collider.sweep(position, position, dynamic_obstacles=[obstacle], include_static=False,
                                 classify=True)['dynamic_collision']:
            ids.add(obstacle.get('id'))
    return ids


def _dynamic_first_contacts(runner, times, tracks, exclude=()):
    """First predicted dynamic contact (time, result) or None of each position track (positions at ``times``)
    against the actors' recorded bodies, interval by interval. Actors in ``exclude`` (already touching the vehicle: an
    ongoing contact it may move out of) are left out, so they do not mask the others. One window broad phase, then
    one actor query per interval shared by the tracks (each query rebuilds every actor's bounds)."""
    stats = runner._lookahead_stats
    radius = runner.collider.radius
    first = [None] * len(tracks)
    points = np.concatenate([np.asarray(track, float) for track in tracks])
    obstacles = [o for o in runner.sim.collision_obstacles(times[0], times[-1]) if o.get('id') not in exclude]
    stats['dynamic_queries'] += 1
    if not obstacles or not _overlaps(obstacles, points.min(axis=0) - radius, points.max(axis=0) + radius):
        return first
    for index, (t0, t1) in enumerate(zip(times, times[1:])):
        boxes = {k: (np.minimum(track[index], track[index + 1]) - radius, np.maximum(track[index], track[index + 1]) + radius)
                 for k, track in enumerate(tracks) if first[k] is None}
        if not boxes:
            break
        lower = np.min([box[0] for box in boxes.values()], axis=0)
        upper = np.max([box[1] for box in boxes.values()], axis=0)
        obstacles = [o for o in runner.sim.collision_obstacles(t0, t1) if o.get('id') not in exclude]
        stats['dynamic_queries'] += 1
        if not obstacles or not _overlaps(obstacles, lower, upper):
            continue
        for k, (low, high) in boxes.items():
            if not _overlaps(obstacles, low, high):
                continue
            result = runner.collider.sweep(tracks[k][index], tracks[k][index + 1], dynamic_obstacles=obstacles,
                                           include_static=False, classify=True)
            stats['dynamic_sweeps'] += 1
            if result['dynamic_collision']:
                first[k] = (t0 + (t1 - t0) * _contact(result), result)
    return first


def _brake_position(runner, start, speed, stamp):
    """Position at `stamp` when braking from `start` along the committed trajectory at the declared deceleration from
    `speed` to rest (committed time start + u - u^2 / (2 t_brake), as BrakePath), then holding the rest pose."""
    decel = float(getattr(runner.spec, 'collision_brake_decel_m_s2', 2.5))
    t_brake = speed / decel if speed > 1e-3 else 0.
    if t_brake <= 0.:
        return planned_pose(runner, start).position
    u = min(max(stamp - start, 0.), t_brake)
    return planned_pose(runner, start + u - u * u / (2. * t_brake)).position


def lookahead_stop(runner, cursor):
    """lookahead_stop_v1 at control tick `cursor` (s since epoch): True when the active command was stopped.

    Contingency rule (the prediction uses the current speed, the deceleration and a fixed
    reaction time). The predicted track C continues the committed trajectory for the reaction time T0
    (collision_reaction_s), then brakes along it at a (collision_brake_decel_m_s2) from the speed v1 it has then, to
    rest, then holds. Static: C over the static proxy, i.e. the committed path up to the stopping distance
    v T0 + v1^2 / (2 a) (window T0 + v1 / (2 a), at most collision_lookahead_s); a static contact always stops the
    vehicle. Actors: C against the actors' recorded bodies until collision_lookahead_s (at least until C is at rest), so
    a vehicle stopping at the edge of a crossing actor's path counts as a contact. A dynamic contact of C stops the
    vehicle when braking now (track B: brake from the current speed to rest, then hold) meets no actor or meets one
    later (avoidance is always on, not only when holding escapes); when B meets the actor no later (overtaken while
    moving away, or already touching) the command continues, so the vehicle may move away. Checks run every
    0.05 s < T0, so the previous check's contingency is about the brake now. A stop brakes to rest and ends the
    command.
    """
    active = runner.active
    if active is None or active.get('truncated') or active.get('scan_id') is not None:
        return False
    if getattr(runner, 'dynamics', None) is not None:
        return _lookahead_stop_dynamics(runner, cursor)
    started = time.perf_counter()
    spec = runner.spec
    reaction = float(getattr(spec, 'collision_reaction_s', .3))
    decel = float(getattr(spec, 'collision_brake_decel_m_s2', 2.5))
    react = cursor + reaction
    v0, v1 = _planned_speed(runner, cursor), _planned_speed(runner, react)
    horizon = stopping_window_s(runner, v1)                      # static window (s)
    static_end = min(cursor + horizon, spec.max_sim_time)
    end = min(cursor + max(float(spec.collision_lookahead_s), reaction + v1 / decel), spec.max_sim_time)
    if static_end <= cursor + 1e-9:
        return False
    stats = runner._lookahead_stats
    stats['checks'] += 1
    times = sorted(set(_lookahead_samples(runner, cursor, end)) | {t for t in (react, static_end) if t < end})
    committed = [planned_pose(runner, stamp).position for stamp in times]
    contingency = [p if stamp <= react + 1e-12 else _brake_position(runner, react, v1, stamp)
                   for stamp, p in zip(times, committed)]
    moving = any(np.linalg.norm(p - contingency[0]) > LOOKAHEAD_MOVING_M for p in contingency[1:])
    reasons = []
    if moving:
        segments = runner.segments
        key = (active['command_id'], len(segments), id(segments[-1]) if segments else None,
               segments[-1].end if segments else None)
        last = times.index(static_end) + 1 if static_end in times else len(times)
        static = _lookahead_static_clear_until(runner, key, times[:last], committed[:last])
        if static is not None:  # holding never meets static geometry the vehicle is clear of now
            reasons.append(static)
        brake_now = [_brake_position(runner, cursor, v0, stamp) for stamp in times]
        dynamic, braked = _dynamic_first_contacts(runner, times, [contingency, brake_now])
        if dynamic is not None:
            touching = _touching(runner, contingency[0], cursor)   # only when an actor is predicted at all
            if touching:
                dynamic, braked = _dynamic_first_contacts(runner, times, [contingency, brake_now], exclude=touching)
        if dynamic is not None:
            if braked is None or braked[0] > dynamic[0] + LOOKAHEAD_POSTPONE_S:
                reasons.append(dynamic)
                if braked is not None:
                    stats['postponed_dynamic'] += 1   # the actor still reaches the braked vehicle, but later
            else:
                stats['unavoidable_dynamic'] += 1     # braking now meets the actor no later: stopping would not help
    stopped = bool(reasons)
    if stopped:
        _stop_now(runner, cursor, min(reasons, key=lambda p: p[0]), horizon, dynamic_horizon=end - cursor,
                  reaction_speed=v1)
    elapsed = time.perf_counter() - started
    stats['wall_s'] += elapsed
    stats['max_wall_s'] = max(stats['max_wall_s'], elapsed)
    return stopped


def _lookahead_stop_dynamics(runner, cursor):
    """lookahead_stop_v1 under declared dynamics: the brake is tau, then the minimum stop along the
    executed path. C: committed until cursor + T0, then that stop; B (brake now): committed until cursor + tau, then
    the stop; static window: the committed path up to the committed time of C's rest point, within the dynamic horizon
    (collision_lookahead_s, extended to C's rest when C's stop lasts longer: a contact before C's rest point cannot be
    avoided by waiting, so a window capped at collision_lookahead_s saw it only when B could no longer stop short of
    it either); decisions, postponement and actor exclusion as without dynamics."""
    from activebench.motion_execution import BrakeTrack
    started = time.perf_counter()
    spec, dynamics = runner.spec, runner.dynamics
    active = runner.active
    reaction = float(spec.collision_reaction_s)
    react = cursor + reaction
    contingency_track = BrakeTrack(runner, react)
    brake_track = BrakeTrack(runner, cursor + dynamics.tau)
    v1 = contingency_track.speed
    t_star = contingency_track.rest_committed_time(cursor)
    end = min(cursor + max(float(spec.collision_lookahead_s), contingency_track.rest_s - cursor), spec.max_sim_time)
    static_end = min(t_star, end)
    horizon = stopping_window_s(runner, v1)
    if end <= cursor + 1e-9 or static_end <= cursor + 1e-9:
        return False
    stats = runner._lookahead_stats
    stats['checks'] += 1
    times = set(_lookahead_samples(runner, cursor, end))
    times.update(t for t in (react, static_end, cursor + dynamics.tau, contingency_track.rest_s, brake_track.rest_s)
                 if cursor < t < end)
    for track in (contingency_track, brake_track):
        for a, b in track.curved_spans():
            _curved_lattice(times, max(cursor, a), min(end, b))
    times = sorted(times)
    committed = [planned_pose(runner, stamp).position for stamp in times]
    contingency = [p if stamp <= react + 1e-12 else contingency_track.position(stamp) for stamp, p in zip(times, committed)]
    moving = any(np.linalg.norm(p - contingency[0]) > LOOKAHEAD_MOVING_M for p in contingency[1:])
    reasons = []
    if moving:
        segments = runner.segments
        key = (active['command_id'], len(segments), id(segments[-1]) if segments else None,
               segments[-1].end if segments else None)
        last = times.index(static_end) + 1 if static_end in times else len(times)
        static = _lookahead_static_clear_until(runner, key, times[:last], committed[:last])
        if static is not None:
            reasons.append(static)
        brake_now = [brake_track.position(stamp) for stamp in times]
        dynamic, braked = _dynamic_first_contacts(runner, times, [contingency, brake_now])
        if dynamic is not None:
            touching = _touching(runner, contingency[0], cursor)
            if touching:
                dynamic, braked = _dynamic_first_contacts(runner, times, [contingency, brake_now], exclude=touching)
        if dynamic is not None:
            if braked is None or braked[0] > dynamic[0] + LOOKAHEAD_POSTPONE_S:
                reasons.append(dynamic)
                if braked is not None:
                    stats['postponed_dynamic'] += 1
            else:
                stats['unavoidable_dynamic'] += 1
    stopped = bool(reasons)
    if stopped:
        _stop_now_dynamics(runner, cursor, min(reasons, key=lambda p: p[0]), horizon, dynamic_horizon=end - cursor,
                           reaction_speed=v1, static_window_end_s=static_end)
    elapsed = time.perf_counter() - started
    stats['wall_s'] += elapsed
    stats['max_wall_s'] = max(stats['max_wall_s'], elapsed)
    return stopped


def _stop_now_dynamics(runner, cursor, prediction, horizon, *, dynamic_horizon, reaction_speed, static_window_end_s):
    from activebench.motion_execution import _translation_rest, brake, clip_committed, motion_state
    active = runner.active
    contact_time, result = prediction
    dynamics = runner.dynamics
    speed = float(np.linalg.norm(_executed_velocity(runner, cursor)))
    t_h = cursor + dynamics.tau
    clip_committed(runner, t_h)
    state = motion_state(runner, t_h)
    speed_at_brake = float(np.linalg.norm(_executed_velocity(runner, t_h)))
    count = len(runner.segments)
    rest = brake(runner, state, active['command_id'])
    stop_segment = runner.segments[-1] if len(runner.segments) > count else (state.segment if rest > t_h else None)
    peak, curved = 0., 0
    if stop_segment is not None and hasattr(stop_segment.path, 'kinematics_t'):
        local0 = max(t_h - stop_segment.start, 0.)
        for t in np.linspace(local0, stop_segment.duration, 41):
            peak = max(peak, float(np.linalg.norm(stop_segment.path.kinematics_t(t)['acceleration'])))
        geometry = getattr(stop_segment.path, 'geometry', None)
        if geometry is not None:
            s0, s1 = stop_segment.path.s_state(local0)[0], stop_segment.path.prof.end[0]
            curved = sum(1 for a, b in geometry.curved_s_spans() if b > s0 and a < s1)
    # The body's rest (its translation's; a chain's rotation axes may brake on after it, v2) and the whole pose's
    # rest: brake_s is the body's brake, rotation_rest_s until every axis is at rest (contact placement fix,
    # 2026-11-09: brake_s used to include the yaw tail, while brake_distance_m / speed / decel describe the body).
    body_rest = rest
    if stop_segment is not None:
        body_rest = min(rest, max(t_h, stop_segment.start + _translation_rest(stop_segment.path)))
    runner._dyn_stats['lookahead_brakes'] += 1
    active['remaining'] = []
    active.update(truncated=True, truncation_reason=result['kind'], stop_reason='lookahead_stop', lookahead_stopped=True)
    active['nominal_end_monotonic_s'] = active['end_monotonic_s'] = runner.epoch + rest
    runner._collision_outcomes[active['command_id']] = dict(
        status='truncated', target_reached=False, reason='lookahead_stop', command_id=active['command_id'],
        first_block_time_s=cursor,
        feedback_scope='local execution receipt; no collider geometry or world pose')
    kind = 'static' if result['kind'] == 'static_occupied' else result['kind']
    runner._lookahead_stats['stops_by_kind'][kind] += 1
    brake_start_pose = planned_pose(runner, t_h)
    rest_pose = planned_pose(runner, rest)
    runner._emit('lookahead_stop', command_id=active['command_id'], stop_time_s=cursor,
                 predicted_contact_time_s=contact_time, time_to_contact_s=contact_time - cursor,
                 lookahead_s=horizon, reaction_s=float(runner.spec.collision_reaction_s),
                 max_lookahead_s=runner.spec.collision_lookahead_s, dynamic_horizon_s=dynamic_horizon,
                 static_window_end_s=static_window_end_s,
                 speed_after_reaction_m_s=reaction_speed, collision=result,
                 stop_pose=planned_pose(runner, cursor).as_list(), speed_m_s=speed, onset_delay_s=dynamics.tau,
                 brake_start_s=t_h, speed_at_brake_m_s=speed_at_brake, brake_s=body_rest - t_h,
                 rotation_rest_s=rest - t_h,
                 brake_distance_m=float(np.linalg.norm(rest_pose.position - brake_start_pose.position)),
                 peak_decel_m_s2=peak, profile='jerk_limited_piecewise_v1', curved_pieces_crossed=curved,
                 brake_decel_m_s2=dynamics.A, brake_jerk_m_s3=dynamics.J, rest_time_s=rest, body_rest_time_s=body_rest,
                 rest_pose=rest_pose.as_list(), evaluator_only=True,
                 response='after the control delay, the minimum jerk-limited stop along the executed path to rest; '
                          'the rest of the command cancelled; the method is not told')


def _executed_velocity(runner, stamp):
    from activebench.motion_execution import segment_at
    segment = segment_at(runner, stamp)
    if segment is None or not hasattr(segment.path, 'kinematics_t'):
        return np.zeros(3)
    return np.asarray(segment.path.kinematics_t(min(max(stamp - segment.start, 0.), segment.duration))['velocity'])


def _planned_speed(runner, cursor, probe=1e-2):
    """Speed (m/s) along the committed trajectory at `cursor`."""
    return float(np.linalg.norm(planned_pose(runner, cursor + probe).position
                                - planned_pose(runner, cursor).position)) / probe


def stopping_window_s(runner, speed):
    """Look-ahead window (s) at `speed`: T0 + v / (2 a), the time to cover the stopping distance v T0 + v^2 / (2 a)
    at that speed, at most collision_lookahead_s."""
    spec = runner.spec
    reaction = float(getattr(spec, 'collision_reaction_s', .3))
    dynamics = getattr(runner, 'dynamics', None)
    if dynamics is not None:
        # T0 + d_stop(v) / v with the jerk-limited stop distance (T0 contains the control delay)
        from activebench.motion_dynamics import stop_time_distance
        distance = stop_time_distance(speed, dynamics.A, dynamics.J)[1]
        return min(float(spec.collision_lookahead_s), reaction + (distance / speed if speed > 1e-9 else 0.))
    decel = float(getattr(spec, 'collision_brake_decel_m_s2', 2.5))
    return min(float(spec.collision_lookahead_s), reaction + speed / (2. * decel))


def _starts_from_rest(runner, cursor):
    """Whether the active command's motion begins at `cursor` (its stage's first control instant) from rest: the
    next segment is the command's and starts at `cursor` or later, and the vehicle's speed just before `cursor` (on
    the segment ending there, if any; none is a hold) is below the brake's 1 mm/s rest threshold."""
    segments, active = runner.segments, runner.active
    index = _first_ending_after(segments, cursor)
    if index >= len(segments) or segments[index].command_id != active['command_id'] \
            or segments[index].start < cursor - 1e-12:
        return False
    if index:
        before = segments[index - 1]
        if before.end >= cursor - 1e-12 and before.end > before.start:
            probe = min(1e-4, before.end - before.start)
            moved = np.linalg.norm(before.pose_at(before.end).position - before.pose_at(before.end - probe).position)
            if moved / probe > 1e-3:
                return False
    return True


def _stop_now(runner, cursor, prediction, horizon, *, dynamic_horizon=None, reaction_speed=None):
    import copy
    from activebench.realtime_runner import _Segment
    active = runner.active
    contact_time, result = prediction
    # Speed along the committed trajectory at the stop: the brake runs at the declared deceleration
    # (collision_brake_decel_m_s2) and ends at rest v / a later, v^2 / (2 a) further along it. A stop at the first
    # control instant of a start from rest holds the vehicle where it is (contact placement fix, 2026-11-09): it has
    # not moved, and braking from the committed speed carried it v^2 / (2 a) (5 cm at 0.5 m/s) further along the
    # committed path at every re-command, into the obstacle the look-ahead had seen (the dynamics path holds within
    # its control delay the same way).
    committed_speed = _planned_speed(runner, cursor)
    from_rest = committed_speed > 1e-3 and _starts_from_rest(runner, cursor)
    speed = 0. if from_rest else committed_speed
    decel = float(getattr(runner.spec, 'collision_brake_decel_m_s2', 2.5))
    t_brake = speed / decel if speed > 1e-3 else 0.
    frozen = [copy.copy(segment) for segment in runner.segments]
    runner.segments[:] = [s for s in runner.segments if s.command_id != active['command_id'] or s.start < cursor]
    for segment in runner.segments:
        if segment.command_id == active['command_id'] and segment.end > cursor:
            # Held path: the segment's later poses, and its target once completed, are the pose at the stop.
            cut = float(np.clip((cursor - segment.start) / segment.duration, 0., 1.))
            segment.path = TruncatedPath(segment.path, cut, hold_rotation=True)
            segment.end = cursor
    end = cursor
    if t_brake > 0.:
        brake = BrakePath(frozen, runner._initial_pose, cursor, t_brake)
        runner.segments.append(_Segment(cursor, cursor + t_brake, t_brake, brake, active['command_id']))
        end = cursor + t_brake
    active['remaining'] = []
    # stop_reason is the feedback reason (a later contact cut in the brake pops it); lookahead_stopped stays
    active.update(truncated=True, truncation_reason=result['kind'], stop_reason='lookahead_stop', lookahead_stopped=True)
    active['nominal_end_monotonic_s'] = active['end_monotonic_s'] = runner.epoch + end
    runner._collision_outcomes[active['command_id']] = dict(
        status='truncated', target_reached=False, reason='lookahead_stop', command_id=active['command_id'],
        first_block_time_s=cursor,
        feedback_scope='local execution receipt; no collider geometry or world pose')
    kind = 'static' if result['kind'] == 'static_occupied' else result['kind']
    runner._lookahead_stats['stops_by_kind'][kind] += 1
    runner._emit('lookahead_stop', command_id=active['command_id'], stop_time_s=cursor,
                 predicted_contact_time_s=contact_time, time_to_contact_s=contact_time - cursor,
                 lookahead_s=horizon, reaction_s=float(getattr(runner.spec, 'collision_reaction_s', .3)),
                 max_lookahead_s=runner.spec.collision_lookahead_s, dynamic_horizon_s=dynamic_horizon,
                 speed_after_reaction_m_s=reaction_speed, collision=result,
                 stop_pose=planned_pose(runner, cursor).as_list(), speed_m_s=speed, brake_s=t_brake,
                 rotation_rest_s=t_brake, committed_speed_m_s=committed_speed, start_from_rest=from_rest,
                 brake_decel_m_s2=decel, rest_time_s=end, rest_pose=planned_pose(runner, end).as_list(),
                 evaluator_only=True,
                 response='held where it is (a start from rest stopped at its first control instant)' if from_rest
                 else 'brake along the committed trajectory at the declared deceleration to rest; '
                      'the rest of the command cancelled')


def advance_collision(runner, end):
    """Check only the elapsed interval, including moving actors crossing a hover."""
    cursor = runner.elapsed
    if end < cursor:
        raise RuntimeError('collision controller time moved backwards')
    period = 1./runner.config.control_hz
    lookahead = getattr(getattr(runner, 'spec', None), 'collision_response', None) == 'lookahead_stop_v1'
    while cursor < end-1e-12:
        next_tick = (math.floor(cursor/period)+1)*period
        if next_tick <= cursor+1e-12:
            next_tick = cursor+period
        boundary = min(end, next_tick)
        # Only segments ending after the cursor can contribute a start/end inside
        # (cursor, boundary); they are contiguous in time order (bisection), and the
        # scan stops at the first one starting at or after the boundary.
        for segment in runner.segments[_first_ending_after(runner.segments, cursor+1e-12):]:
            if segment.start >= boundary:
                break
            for value in (segment.start, segment.end):
                if cursor+1e-12 < value < boundary:
                    boundary = value
            knots = getattr(segment.path, 'knot_times', None)
            if knots is not None:   # executed-path piece junctions (declared dynamics only)
                for knot in knots():
                    value = segment.start + knot
                    if cursor+1e-12 < value < boundary:
                        boundary = value
        for segment in _profile_segments(runner):
            for stamp, _ in segment.path.profile.height_knots:
                value = segment.start+stamp
                if cursor+1e-12 < value < boundary:
                    boundary = value
        if lookahead and cursor + 1e-12 >= runner._lookahead_next:
            runner._lookahead_next = (math.floor(cursor / LOOKAHEAD_CHECK_PERIOD_S + 1e-9) + 1) * LOOKAHEAD_CHECK_PERIOD_S
            lookahead_stop(runner, cursor)
        a, b = planned_pose(runner, cursor), planned_pose(runner, boundary)
        obstacles = runner.sim.collision_obstacles(cursor, boundary)
        escape = dict(static_escape=True) if lookahead else {}   # the historical responses keep the historical sweep
        result = runner.collider.sweep(a.position, b.position, dynamic_obstacles=obstacles, **escape)
        segment = _segment_at(runner, cursor, boundary)
        command_id = segment.command_id if segment else runner.active['command_id'] if runner.active else None
        if lookahead:
            result, ongoing = _lookahead_elapsed(runner, cursor, boundary, a, b, obstacles, result, command_id, end)
        else:
            contact = (result['kind'], result['obstacle_id']) if result['blocked'] else None
            if contact and contact != runner._collision_last_contact:
                runner._emit('collision_contact', interval_start_s=cursor, interval_end_s=boundary,
                             observed_time_s=end, collision=result, command_id=command_id, evaluator_only=True)
            runner._collision_last_contact = contact
            ongoing = False
        if result['blocked'] and not ongoing:
            if segment is not None and not isinstance(segment.path, TruncatedPath):
                _truncate(runner, segment, cursor, boundary, result, end)
            elif segment is None and runner.active is not None and cursor < runner.active['end_monotonic_s']-runner.epoch:
                _hover_contact(runner, cursor, boundary, result, end)
        cursor = boundary


def _lookahead_elapsed(runner, cursor, boundary, a, b, obstacles, result, command_id, end):
    """lookahead_stop_v1 elapsed sweep of [cursor, boundary]: (the result that cuts the motion, exempt).

    Escape: the actors already touching the vehicle at the interval start (the look-ahead's exclude set) do not cut
    it; static geometry it touches then cuts it only where it would bring the vehicle closer (static_escape: a push
    deeper is cut at the interval start); every other actor and static obstacle cuts as before. Contact onsets: one
    collision_contact per actor in contact now and not on the previous interval (several actors at once each
    count once, whichever the full sweep reports first). Static geometry the vehicle rests against or leaves is not in
    contact. Under static_escape a static contact at the interval start is a push deeper into geometry the vehicle
    already touched there: an existing contact, recorded by its cut (an impact), not an onset. Other static onsets
    follow contact continuity (contact placement fix, 2026-11-09): static geometry (proxy voxels of any kind, the world
    box) in contact now is an onset only when none was in contact on the previous interval, whichever voxel the sweep
    reports first (its tie-break may change at a cut), and not when the interval starts at the held pose of the last
    static contact cut (the vehicle has not moved since: a re-contact of the same stuck contact from just clear of it;
    counted in the look-ahead statistics as static_recontacts_at_hold)."""
    previous = runner._collision_contacts
    hold = getattr(runner, '_static_contact_hold', None)
    if hold is not None and np.linalg.norm(a.position - hold) > STATIC_HOLD_TOLERANCE_M:
        runner._static_contact_hold = hold = None   # the vehicle moved: a later static contact is a new one
    current = {}
    if result['blocked']:
        current[(result['kind'], result['obstacle_id'])] = result
    exempt = set()
    if result['blocked'] and result['kind'] == 'dynamic':
        for obstacle in obstacles:
            single = runner.collider.sweep(a.position, b.position, dynamic_obstacles=[obstacle], include_static=False,
                                           classify=True)
            if single['dynamic_collision']:
                current.setdefault(('dynamic', obstacle.get('id')), dict(single, kind='dynamic', blocked=True))
        exempt = _touching(runner, a.position, cursor)
    cut, ongoing = result, False
    if exempt:
        others = [o for o in obstacles if o.get('id') not in exempt]
        cut = runner.collider.sweep(a.position, b.position, dynamic_obstacles=others, static_escape=True)
        if cut['blocked']:
            current.setdefault((cut['kind'], cut['obstacle_id']), cut)
        else:
            ongoing = True   # only exempt actors: no cut
    static_before = any(kind != 'dynamic' for kind, _ in previous)
    for key, collision in current.items():
        if key[0] == 'dynamic':
            onset = key not in previous
        else:
            onset, static_before = not static_before, True   # one static contact, whichever voxel
            if collision['contact_fraction'] == 0.:            # pushed deeper from rest in contact (static escape)
                onset = False
            elif onset and hold is not None:
                onset = False
                runner._lookahead_stats['static_recontacts_at_hold'] = \
                    runner._lookahead_stats.get('static_recontacts_at_hold', 0) + 1
        if onset:
            extra = dict(during_ongoing_contact=sorted(str(i) for i in exempt)) if exempt else {}
            runner._emit('collision_contact', interval_start_s=cursor, interval_end_s=boundary, observed_time_s=end,
                         collision=collision, command_id=command_id, evaluator_only=True, **extra)
    runner._collision_contacts = set(current)
    runner._collision_last_contact = next(iter(current), None)
    return cut, ongoing


def _dynamic_interval_collision(runner, path, duration, cursor, slack, boundaries,
                                first, last, operations, *, hierarchical=True):
    """Prune only a qualified interval union clear of the complete body path.

    Simulator bounds enclose endpoint/interior motion, reversals and rotations.
    Free-flight and split takeoff legs are straight/monotone; their entire body
    paths lie in the endpoint capsule. Unresolved parents reach original leaves.
    """
    if not hierarchical and last-first > 1:
        return any(_dynamic_interval_collision(runner, path, duration, cursor, slack,
            boundaries, index, index+1, operations) for index in range(first, last))
    left, right = boundaries[first], boundaries[last]
    obstacles = []
    operations['dynamic_queries'] += 1
    for obstacle in runner.sim.collision_obstacles(cursor+left, cursor+right+slack):
        a, b = np.asarray(obstacle['bounds_start']), np.asarray(obstacle['bounds_end'])
        bounds = np.stack((np.minimum(a[0], b[0]), np.maximum(a[1], b[1]))).tolist()
        obstacles.append(dict(id=obstacle['id'], bounds_start=bounds, bounds_end=bounds))
    if not obstacles:
        return False
    operations['dynamic_sweeps'] += 1
    result = runner.collider.sweep(path.pose_at(left/duration).position,
        path.pose_at(right/duration).position, dynamic_obstacles=obstacles,
        include_static=False, classify=True)
    if not result['dynamic_collision']:
        return False
    if last-first == 1:
        return True
    operations['refined_intervals'] += 1
    middle = (first+last)//2
    return (_dynamic_interval_collision(runner, path, duration, cursor, slack,
                boundaries, first, middle, operations) or
            _dynamic_interval_collision(runner, path, duration, cursor, slack,
                boundaries, middle, last, operations))


def preflight_proposal(runner, command_id, prepared, *, stationary_duration=0., kind='action', latest_start_monotonic_s=None):
    """Evaluator oracle over the FULL nominal schedule, before authority mutation.

    Admission uncertainty is bounded to 0.25s and tested as a conservative
    spatial union. Later shutter/computation dwells are not predicted; elapsed
    collision safety remains authoritative when the execution schedule differs.
    """
    if runner.collider is None or runner.spec.collision_response != 'reject_whole_action_v1':
        return False
    if command_id in runner._collision_proposals:
        return runner._collision_proposals[command_id]['blocked']
    origin = runner.elapsed
    admission_window_s = .25  # Frozen reject_whole_action_v1 admission uncertainty bound.
    latest_start = min(origin+admission_window_s,
        (runner.deadline if latest_start_monotonic_s is None else
         min(runner.deadline, latest_start_monotonic_s)) - runner.epoch)
    start_slack = max(0., latest_start-origin)
    cursor = origin
    flags = dict(static_collision=False, dynamic_collision=False, unknown_or_outside=False)
    legs = list(prepared)
    if not legs:
        from activebench.runner import SegmentPath
        legs = [(SegmentPath(runner.pose, runner.pose), stationary_duration)]
    started = runner._now()
    operations = dict(static_sweeps=0, dynamic_queries=0, dynamic_sweeps=0, refined_intervals=0)
    unavailable_forecast = None
    for path, duration in legs:
        # Static geometry has no time dependence. Sweep each full straight or
        # monotone vertical leg once, retaining every route/profile turning point.
        turns = {0., float(duration)}
        if hasattr(path, '_cum') and path.length > 0:
            turns.update(float(value/path.length*duration) for value in path._cum)
        turns.update(float(t) for t, _ in getattr(getattr(path, 'profile', None), 'height_knots', ())
                     if 0 < t < duration)
        turns = sorted(turns)
        for left, right in zip(turns, turns[1:]):
            result = runner.collider.sweep(path.pose_at(left/duration).position,
                                          path.pose_at(right/duration).position, classify=True)
            operations['static_sweeps'] += 1
            flags['static_collision'] |= result['static_collision']
            flags['unknown_or_outside'] |= result['unknown_or_outside']
        if not flags['dynamic_collision'] and unavailable_forecast is None:
            boundaries = set(turns)
            boundaries.update(tick/runner.config.control_hz
                              for tick in range(1, math.ceil(duration*runner.config.control_hz)))
            boundaries = sorted(boundaries)
            # Do not sweep across geometry turning points in a parent interval.
            for left, right in zip(turns, turns[1:]):
                first, last = boundaries.index(left), boundaries.index(right)
                try:
                    dynamic_collision = _dynamic_interval_collision(runner, path, duration, cursor, start_slack,
                        boundaries, first, last, operations)
                except RecordedHumanTimeUnavailable as error:
                    unavailable_forecast = dict(status='unavailable',
                        requested_interval_s=[cursor+left, cursor+right+start_slack],
                        requested_time_s=error.requested_time_s,
                        recording_interval_s=[0., error.recording_end_s])
                    break
                if dynamic_collision:
                    flags['dynamic_collision'] = True
                    break
        cursor += duration
    receipt = dict(command_id=command_id, proposal_kind=kind, **flags, blocked=any(flags.values()),
        start_time_s=origin, end_time_s=cursor, nominal_duration_s=cursor-origin,
        admission_start_min_s=origin, admission_start_max_s=latest_start,
        dynamic_time_envelope_end_s=cursor+start_slack,
        admission_uncertainty_bound_s=admission_window_s,
        temporal_policy='conservative_swept_aabb_union_over_bounded_admission_window_v1',
        traversal='static_geometric_legs_dynamic_hierarchy_control_leaves_v1',
        operations=operations,
        tested_legs=len(legs), tested_start_pose=runner.pose.as_list(),
        started_monotonic_s=started, completed_monotonic_s=runner._now(),
        horizon='full_effective_nominal_action_not_ttl_clipped',
        schedule='nominal_motion_and_requested_hover; capture/computation_dwells_not_predicted',
        oracle='evaluator_only_future_dynamic_occupancy', evaluator_only=True)
    if unavailable_forecast is not None:
        # Refuse unavailable forecasts without inventing a collision. The Boolean
        # collision flag records positive findings only; this status preserves the
        # distinction between an unavailable evaluation and a completed clear one.
        receipt.update(blocked=True, operational_refusal='dynamic_forecast_unavailable',
                       dynamic_collision_status='unavailable', dynamic_forecast=unavailable_forecast)
    runner._collision_proposals[command_id] = receipt
    runner._emit('collision_proposal_evaluated', **receipt)
    return receipt['blocked']


def proposal_statistics(runner):
    available = runner.collider is not None and runner.spec.collision_response == 'reject_whole_action_v1'
    # Re-anchored first legs (moving vehicle, realtime_runner._reanchor_first_leg) are
    # sub-checks of their command's proposal, not separate actions.
    rows = [r for key, r in runner._collision_proposals.items() if '#reanchor' not in key]
    reanchored = [r for key, r in runner._collision_proposals.items() if '#reanchor' in key]
    result = dict(schema='activebench_collision_proposals_v1', policy=runner.spec.collision_response,
                  available=available, proposals=rows, reanchored_legs=reanchored)
    counts = dict(tested_proposals=len(rows),
        static_collision_actions=sum(r['static_collision'] for r in rows),
        dynamic_collision_actions=sum(r['dynamic_collision'] for r in rows),
        both_collision_actions=sum(r['static_collision'] and r['dynamic_collision'] for r in rows),
        any_collision_actions=sum(r['static_collision'] or r['dynamic_collision'] for r in rows),
        rejected_actions=sum(bool(r['blocked'] or r.get('operational_refusal') or r.get('reanchor_blocked')) for r in rows),
        reanchored_leg_checks=len(reanchored), reanchor_blocked_actions=sum(bool(r.get('reanchor_blocked')) for r in rows),
        operational_refusal_actions=sum(bool(r.get('operational_refusal')) for r in rows),
        dynamic_forecast_unavailable_actions=sum(r.get('dynamic_collision_status') == 'unavailable' for r in rows),
        unknown_or_outside_actions=sum(r['unknown_or_outside'] for r in rows))
    result.update({key: value if available else None for key, value in counts.items()})
    return result


def preflight_static_refusal(runner, command_id):
    """Static or unknown/outside contact is time-independent: refuse it even after the schedule.

    Checked before preflight_schedule_rejection, so a blocked proposal whose preflight outlasted
    its admission window is reported as a collision refusal, not as an expired schedule.
    """
    row = runner._collision_proposals[command_id]
    return 'collision_proposal_refused' if row['static_collision'] or row['unknown_or_outside'] else None


def preflight_schedule_rejection(runner, command_id, now):
    """Never start a command outside its frozen, bounded tested schedule."""
    row = runner._collision_proposals[command_id]
    if now-runner.epoch > row['admission_start_max_s']:
        row['operational_refusal'] = 'preflight_schedule_expired'
        return 'preflight_schedule_expired'
    return None
