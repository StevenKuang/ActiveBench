"""Realtime-runner execution of declared embodiment dynamics (motion.dynamics).

Only used when the episode declares ``motion.dynamics``; without it the runner keeps its historical constant-rate
segments. Every run-time change of commanded motion (a commit, a stage resume after capture, hover, TTL / lease end,
cancel, a look-ahead stop) takes effect after the control delay tau: the committed trajectory continues for tau
(``clip_committed``), then the new motion starts from the full executed state there (``motion_state``): in motion
along a G2 join, or after the minimum stop along the committed path (``brake``), whichever completes first. Under
jerk_limited_bspline_v3/v4 a translation join that is infeasible is retried at the first reachable kept
waypoint of the new polyline (``_join_reachable``, Q1) before brake-then-start; v2 never does.
"""
import bisect
import math
import time

import numpy as np

from activebench.motion_dynamics import (JOIN_REACHABLE_LEG_WORK, JOIN_REACHABLE_PLANS, REST_V, ChainPath, Leg, ProfileStopPath, RunPath,
                                         join_state, plan_items, plan_rotation, profile_derivatives, profile_stop,
                                         reachable_join_candidates, require_pitch_path, require_pitch_pose, rest_start_lower_bound)


class MotionState:
    """The executed state at episode time t (the segment it lies on, local time, kind, speed / rate, moving)."""

    __slots__ = ('t', 'segment', 'local', 'path', 'kind', 'v', 'a', 'moving', 'pose')

    def __init__(self, t, pose, segment=None, local=0., path=None, kind='rest', v=0., a=0., moving=False):
        self.t, self.pose, self.segment, self.local, self.path = t, pose, segment, local, path
        self.kind, self.v, self.a, self.moving = kind, v, a, moving


def new_stats():
    return dict(commands=0, joins=0, brake_then_start=0, in_motion_rotations=0, rest_starts=0, rest_rotating_starts=0,
                hover_brakes=0, expiry_stops=0, lease_stops=0, cancel_stops=0, lookahead_brakes=0, profile_stops=0,
                blended_vertices=0, merged_vertices=0, rest_vertices=0, rest_reasons={}, carry_s=0., slowed_s=0.,
                planning_wall_s=0., max_planning_wall_s=0., max_deviation_m=0., max_join_deviation_m=0.,
                rotation_sync_stretch_s=0., max_rotation_sync_rounds=0, rotation_sync_uniform_runs=0,
                rotation_join_brakes=0, planning_fallback_commands=0, brake_then_start_skipped=0,
                max_rotation_sync_work=0, reachable_joins=0, reachable_attempts=0,
                reachable_plans=0, reachable_skipped_waypoints=0, reachable_skipped_arc_m=0.)


def clip_committed(runner, t):
    """The committed trajectory continues until t: later segments are dropped, the others end at t at the latest."""
    runner.segments = [s for s in runner.segments if s.start < t - 1e-12]
    for segment in runner.segments:
        if segment.end > t:
            segment.end = t


def segment_at(runner, t):
    """The segment the vehicle executes at t (start < t <= end), or None between segments."""
    segments = runner.segments
    index = bisect.bisect_left(segments, t - 1e-12, key=lambda segment: segment.end)
    if index < len(segments) and segments[index].start < t - 1e-15:
        return segments[index]
    return None


def motion_state(runner, t):
    from activebench.realtime_runner import _pose_on_segments
    pose = _pose_on_segments(runner.segments, runner._initial_pose, t).copy()
    segment = segment_at(runner, t)
    if segment is None:
        return MotionState(t, pose)
    local = min(max(t - segment.start, 0.), segment.duration)
    path = segment.path
    if isinstance(path, ChainPath):
        _, v, a, _ = path.s_state(local)
        return MotionState(t, pose, segment, local, path, 'chain', v, a,
                           abs(v) > REST_V or abs(a) > REST_V or path.rotating_at(local))
    if isinstance(path, RunPath):
        _, v, a, _ = path.q_state(local)
        return MotionState(t, pose, segment, local, path, 'rotation' if path.kind == 'rotation' else 'micro', v, a,
                           abs(v) > REST_V or abs(a) > REST_V)
    if isinstance(path, ProfileStopPath):
        _, r, rd, _ = path.sigma_state(local)
        k = path.kinematics_t(local)
        moving = max(np.abs(k['velocity']).max(), np.abs(k['acceleration']).max(), abs(k['yaw_rate']),
                     abs(k['pitch_rate'])) > REST_V
        return MotionState(t, pose, segment, local, path, 'profile_stop', r, rd, moving)
    profile = getattr(path, 'profile', None)
    if profile is not None and hasattr(profile, 'duration_s') and hasattr(profile, 'state'):
        sigma = local * profile.duration_s / segment.duration
        p1, p2, y1, y2, t1, t2 = profile_derivatives(profile, sigma)
        moving = max(np.abs(p1).max(), np.abs(p2).max(), abs(y1), abs(y2), abs(t1), abs(t2)) > REST_V
        return MotionState(t, pose, segment, local, path, 'profile', 1., 0., moving)
    return MotionState(t, pose, segment, local, path, 'rest')


def _segment(runner, start, path, owner):
    from activebench.realtime_runner import _Segment
    require_pitch_path(path, runner.dynamics, runner.spec.motion)
    segment = _Segment(start, start + path.duration, path.duration, path, owner)
    runner.segments.append(segment)
    return segment


def stop_path(runner, state):
    """(path, kind) of the minimum stop from a moving state, without changing the segments; (None, None) at rest;
    ('follow', None) when the state already lies on a stop (it is followed to its rest)."""
    if not state.moving:
        return None, None
    path, dynamics = state.path, runner.dynamics
    if getattr(path, 'is_stop', False):
        return 'follow', None
    if state.kind in ('chain', 'rotation', 'micro'):
        return path.stop_from(state.local, dynamics), state.kind
    if state.kind == 'profile':
        sigma = state.local * path.profile.duration_s / state.segment.duration
        stop, _ = profile_stop(path, sigma, dynamics)
        return stop, 'profile'
    return None, None


def brake(runner, state, owner):
    """Append the minimum stop from `state` (at state.t, after clip_committed(state.t)); returns the rest time."""
    stop, kind = stop_path(runner, state)
    if stop is None:
        return state.t
    if stop == 'follow':
        segment = state.segment
        segment.end = segment.start + segment.duration
        return segment.end
    if kind == 'profile':
        runner._dyn_stats['profile_stops'] += 1
    _segment(runner, state.t, stop, owner)
    return state.t + stop.duration


def stop_now(runner, owner, *, reason):
    """tau, then the minimum stop along the committed path (hover / cancel / look-ahead without a successor).
    Returns (rest time, state at the brake start)."""
    t_h = runner.elapsed + runner.dynamics.tau
    clip_committed(runner, t_h)
    state = motion_state(runner, t_h)
    runner._dyn_stats['carry_s'] += runner.dynamics.tau
    if reason in runner._dyn_stats:
        runner._dyn_stats[reason] += 1 if state.moving else 0
    return brake(runner, state, owner), state


def _rebuild_first(runner, stage, pose):
    """The stage's first free-flight leg rebuilt from `pose` (never faster than the motion limits); later legs keep
    their prepared targets."""
    from activebench.runner import SegmentPath
    path, duration = stage[0]
    if not isinstance(path, SegmentPath) or path.start.as_list() == pose.as_list():
        return list(stage)
    leg = SegmentPath(pose, path.target)
    duration = max(duration, runner.spec.motion.travel_time_along(leg.length, pose, path.target),
                   runner.spec.minimum_action_time_s)
    return [(leg, duration)] + list(stage[1:])


def _legs(stage):
    return [Leg(path, duration) for path, duration in stage]


def _plan(runner, stage, *, join=None, rotation=None):
    return plan_items(_legs(stage), runner.dynamics, runner.spec.motion, join=join, rotation=rotation)


def _stop_distance(runner, state):
    """Translation distance of the minimum stop from a moving chain state along the committed path."""
    stop, _ = stop_path(runner, state)
    if stop is None:
        return 0.
    if stop == 'follow':
        segment = state.segment
        return float(segment.path.distance_between(state.local / segment.duration, 1.))
    return float(stop.length)


def _join_reachable(runner, state, stage, *, join):
    """Q1 (jerk_limited_bspline_v3): after the stage's own
    join (`join`, a moving chain) came back infeasible, the earliest kept waypoint
    w_k (k >= 1, motion_dynamics.reachable_join_candidates) whose join is feasible. The stage's legs 0..k are replaced
    by one straight approach leg from the handover pose to w_k at leg k's commanded speed (L_k / duration_k; never
    faster than the motion limits nor shorter than minimum_action_time_s, the rule of every prepared leg): the skipped
    waypoints' headings and leg timing are not executed, the rotation axes synchronise to w_k, and the kept legs
    k + 1.. keep their prepared durations, shifted in time. A moving handover may skip waypoints behind the vehicle or
    inside its stopping distance (the committed minimum stop). Rotating rest starts never skip. Returns
    (record, planned or None, stage or None); at most JOIN_REACHABLE_PLANS candidates are planned."""
    from activebench.runner import SegmentPath
    pose = join['pose']
    runner._dyn_stats['reachable_attempts'] += 1
    if len(stage) > JOIN_REACHABLE_LEG_WORK:
        return dict(feasible=False, candidates=0, plans=0, budget_exhausted=True,
                    leg_work=0, leg_work_budget=JOIN_REACHABLE_LEG_WORK, reason='geometry_work_budget'), None, None
    legs = _legs(stage)
    stop_distance = _stop_distance(runner, state)
    tangent = np.asarray(join['d1'], float)[:3]
    candidates, geometry = reachable_join_candidates(legs, pose.position, tangent, stop_distance, runner.dynamics)
    record = dict(feasible=False, candidates=len(candidates), plans=0,
                  budget_exhausted=False, leg_work=len(stage), leg_work_budget=JOIN_REACHABLE_LEG_WORK,
                  skippable_waypoints=geometry['skippable'], dropped_candidates=geometry['dropped'],
                  stop_distance_m=stop_distance, projection_station_m=geometry['projection_station_m'],
                  projection_distance_m=geometry['projection_distance_m'])
    if not candidates:
        record['reason'] = 'no_eligible_prefix'
    for k in candidates[:JOIN_REACHABLE_PLANS]:
        work = len(stage) - k
        if record['leg_work'] + work > JOIN_REACHABLE_LEG_WORK:
            record.update(budget_exhausted=True, reason='candidate_work_budget')
            break
        record['leg_work'] += work
        path, duration = stage[k]
        approach = SegmentPath(pose, path.target)
        cap = path.length / duration
        approach_s = max(approach.length / cap,
                         runner.spec.motion.travel_time_along(approach.length, pose, path.target),
                         runner.spec.minimum_action_time_s)
        trial = [(approach, approach_s)] + list(stage[k + 1:])
        record['plans'] += 1
        runner._dyn_stats['reachable_plans'] += 1
        planned = _plan(runner, trial, join=join)
        if planned is not None:
            record.update(feasible=True, join_waypoint_index=k, skipped_waypoints=k,
                          skipped_arc_m=geometry['stations'][k],
                          join_arc_beyond_projection_m=geometry['stations'][k] - geometry['projection_station_m'],
                          join_point=[float(x) for x in path.target.position], join_lead_m=float(approach.length),
                          approach_s=approach_s, approach_cap_m_s=float(approach.length / approach_s),
                          replaced_nominal_s=float(sum(d for _, d in stage[:k + 1])))
            return record, planned, trial
    if len(candidates) > JOIN_REACHABLE_PLANS and record['plans'] == JOIN_REACHABLE_PLANS:
        record.update(budget_exhausted=True, reason='candidate_count_budget')
    return record, None, None


def _append_items(runner, items, start, owner):
    t = start
    for kind, path, duration in items:
        if kind == 'dwell':
            require_pitch_path(path, runner.dynamics, runner.spec.motion)
            from activebench.realtime_runner import _Segment
            runner.segments.append(_Segment(t, t + duration, duration, path, owner))
        else:
            _segment(runner, t, path, owner)
        t += duration
    return t


def _cut_and_stop(runner, cut, end, owner, stat):
    """Authority ends before the planned rest: the motion continues until `cut`, then stops; returns the rest time."""
    if cut >= end - 1e-12:
        return end
    clip_committed(runner, cut)
    state = motion_state(runner, cut)
    runner._dyn_stats[stat] += 1
    return brake(runner, state, owner)


def _hold_carry(runner, until, owner):
    """The tau carry of a start from rest as a real dwell segment at the rest pose, up to the motion start `until`,
    wherever no committed segment covers it: a contact there is then an impact on that segment (_truncate_dynamics:
    every later segment cancelled, the command ends at the contact) instead of a hover contact that marked the
    command truncated while its committed motion continued with the look-ahead off."""
    from activebench.realtime_runner import _Segment, _pose_on_segments
    from activebench.runner import SegmentPath
    t0 = max(runner.elapsed, committed_end(runner))
    if until - t0 <= 1e-12:
        return
    pose = _pose_on_segments(runner.segments, runner._initial_pose, t0).copy()
    require_pitch_pose(pose, runner.dynamics, runner.spec.motion)
    runner.segments.append(_Segment(t0, until, until - t0, SegmentPath(pose, pose), owner))


def _profile_leg(path):
    return getattr(path, 'profile', None) is not None and hasattr(path.profile, 'duration_s')


def begin_stage(runner, command):
    """Plan and append the executed segments of the command's next stage (or its hover) from the handover state;
    sets nominal_end / end on the command and makes it active."""
    wall = time.perf_counter()
    dynamics, stats = runner.dynamics, runner._dyn_stats
    tau = dynamics.tau
    owner = command['command_id']
    remaining = list(command['remaining'])
    stage = remaining[:1] if command['capture_each'] else remaining
    command['remaining'] = remaining[len(stage):]
    t_c = runner.elapsed
    t_h = t_c + tau
    expiry = command['valid_until_monotonic_s'] - runner.epoch
    clip_committed(runner, t_h)
    state = motion_state(runner, t_h)
    stats['commands'] += 1
    stats['carry_s'] += tau
    info = dict(command_id=owner, commit_s=t_c, handover_s=t_h, moving_at_handover=bool(state.moving),
                handover_kind=state.kind, speed_at_handover=float(state.v) if state.kind == 'chain' else None)
    nominal_s = sum(duration for _, duration in stage) if stage else command['stationary_duration']
    if not stage:
        t_r = brake(runner, state, owner)
        if state.moving:
            stats['hover_brakes'] += 1
        plan_end = max(t_c + command['stationary_duration'], t_r)
        end = min(plan_end, max(expiry, t_r))
        info.update(handover='hover', rest_s=t_r)
        start_s, executed_end = t_h, plan_end
    elif _profile_leg(stage[0][0]):
        # takeoff_return: the profile starts at rest (after tau, or after braking), from the rest pose
        t_r = brake(runner, state, owner)
        start_s = max(t_h, t_r)
        from activebench.realtime_runner import _pose_on_segments
        pose = _pose_on_segments(runner.segments, runner._initial_pose, start_s)
        path, duration = stage[0]
        if pose.as_list() != path.start.as_list():
            from activebench.realtime_takeoff import TakeoffReturnPath, TakeoffReturnProfile
            origin = path.start.position[1] + path.profile.delta_m
            profile = TakeoffReturnProfile.for_delta(float(origin - pose.position[1]), runner.spec.motion.speed)
            path, duration = TakeoffReturnPath(pose, profile), profile.duration_s
        from activebench.realtime_runner import _Segment
        _hold_carry(runner, start_s, owner)
        require_pitch_path(path, runner.dynamics, runner.spec.motion)
        runner.segments.append(_Segment(start_s, start_s + duration, duration, path, owner))
        plan_end = start_s + duration
        info.update(handover='rest' if not state.moving else 'brake_then_start', rest_s=t_r)
        end = _cut_and_stop(runner, max(expiry + tau, start_s), plan_end, owner, 'expiry_stops') \
            if expiry < plan_end else plan_end
        executed_end = plan_end
    else:
        candidates, infeasible, reachable = {}, [], None
        # Q1 (v3): never for a capture_each stage (one waypoint per stage: it rests at every waypoint)
        q1 = runner.dynamics.join_reachable and not command['capture_each']
        # review fix 2: a chain whose translation rests while its rotation axes still move (a stop's rotation tail)
        # has no G2 state to join: its tangent and curvature are the old path's, so a join from v = 0 left the new
        # straight leg. It starts as a rest start in translation, with the rotation axes continuing.
        rotating_rest = state.moving and state.kind == 'chain' and abs(state.v) <= REST_V and abs(state.a) <= REST_V
        if state.moving and state.kind == 'chain' and not rotating_rest:
            js = join_state(state.path, state.local)
            joined = _plan(runner, _rebuild_first(runner, stage, js['pose']), join=js)
            if joined is not None:
                items, plan_stats = joined
                candidates['join'] = (t_h, items, plan_stats, None)
            else:
                # deflection, the start state, or rotation axes that cannot be synchronised (second review, fix 5)
                infeasible.append('join')
                if q1:
                    reachable, planned, _ = _join_reachable(runner, state, stage, join=js)
                    if planned is not None:
                        candidates['join_reachable'] = (t_h, planned[0], planned[1], None)
                    elif reachable['plans']:
                        infeasible.append('join_reachable')
        if rotating_rest:
            yaw, pitch = state.path.rotation_state(state.local)
            planned = _plan(runner, _rebuild_first(runner, stage, state.pose),
                            rotation=((float(yaw[0]), float(yaw[1])), (float(pitch[0]), float(pitch[1]))))
            if planned is not None:
                items, plan_stats = planned
                candidates['rest_rotating'] = (t_h, items, plan_stats, None)
            else:
                infeasible.append('rest_rotating')
        if state.moving and state.kind == 'rotation':
            # v0 rule: a rotation run superseded by a same-direction rotation continues in motion
            from activebench.motion_dynamics import same_run
            items, plan_stats = _plan(runner, _rebuild_first(runner, stage, state.pose))
            current = state.path.legs[state.path.leg_index(state.path.q_state(state.local)[0])]
            if items[0][0] == 'rotation' and same_run(current, items[0][1].legs[0]):
                run = plan_rotation(items[0][1].legs, state.v, state.a, dynamics)
                if run is not None:
                    candidates['in_motion_rotation'] = (t_h, [('rotation', run, run.duration)] + items[1:],
                                                        plan_stats, None)
        skipped = {}
        if state.moving:
            stop, _ = stop_path(runner, state)
            if stop == 'follow':
                t_r = state.segment.start + state.segment.duration
                rest_pose = state.segment.path.target.copy()
            else:
                t_r = t_h + stop.duration
                rest_pose = stop.target.copy()
            rebuilt = _rebuild_first(runner, stage, rest_pose)
            # review fix 4: planned only when it might win (a tie goes to the in-motion candidates; the bound is
            # lowered by 1 ns so a rounding of the bound never skips a candidate that would have won)
            bound = t_r + rest_start_lower_bound(_legs(rebuilt), dynamics, runner.spec.motion) - 1e-9
            in_motion = min((v[0] + sum(i[2] for i in v[1]) for v in candidates.values()), default=math.inf)
            if in_motion <= bound:
                skipped['brake_then_start'] = bound
                stats['brake_then_start_skipped'] += 1
            else:
                items, plan_stats = _plan(runner, rebuilt)
                candidates['brake_then_start'] = (t_r, items, plan_stats, stop)
        else:
            items, plan_stats = _plan(runner, _rebuild_first(runner, stage, state.pose))
            candidates['rest'] = (t_h, items, plan_stats, None)
        finish = {k: v[0] + sum(i[2] for i in v[1]) for k, v in candidates.items()}
        handover = min(finish, key=lambda k: (finish[k], ('join', 'join_reachable', 'in_motion_rotation',
                                                          'rest_rotating', 'rest',
                                                          'brake_then_start').index(k)))
        start_s, items, plan_stats, stop = candidates[handover]
        fallback = sorted(k for k, v in candidates.items() if v[2].get('sync_fallback_runs', 0))
        work = {k: v[2].get('sync_work', 0) for k, v in candidates.items()}
        if handover == 'brake_then_start':
            brake(runner, state, owner)
            stats['brake_then_start'] += 1
        elif handover == 'join':
            stats['joins'] += 1
        elif handover == 'join_reachable':
            stats['reachable_joins'] += 1
        elif handover == 'in_motion_rotation':
            stats['in_motion_rotations'] += 1
        elif handover == 'rest_rotating':
            stats['rest_rotating_starts'] += 1
        else:
            stats['rest_starts'] += 1
        if reachable is not None:
            reachable['chosen'] = handover == 'join_reachable'
            if reachable['chosen']:
                stats['reachable_skipped_waypoints'] += reachable['skipped_waypoints']
                stats['reachable_skipped_arc_m'] += reachable['skipped_arc_m']
        stats['rotation_join_brakes'] += plan_stats.get('rotation_brakes', 0)
        stats['planning_fallback_commands'] += 1 if fallback else 0
        stats['max_rotation_sync_work'] = max([stats['max_rotation_sync_work']] + list(work.values()))
        prepared_start = stage[0][0].start
        actual_start = items[0][1].start if items[0][0] != 'dwell' else items[0][1].start
        if prepared_start.as_list() != actual_start.as_list():
            runner._emit("command_reanchored", command_id=owner, attempt=1, blocked=False,
                         prepared_start=prepared_start.as_list(), actual_start=actual_start.as_list(),
                         motion_start_s=start_s, handover=handover, evaluator_only=True)
        _hold_carry(runner, start_s, owner)
        plan_end = _append_items(runner, items, start_s, owner)
        stats['blended_vertices'] += plan_stats.get('blended', 0)
        stats['merged_vertices'] += plan_stats.get('merged', 0)
        stats['rest_vertices'] += plan_stats.get('rest', 0)
        for key, value in plan_stats.get('rest_reasons', {}).items():
            stats['rest_reasons'][key] = stats['rest_reasons'].get(key, 0) + value
        stats['max_deviation_m'] = max(stats['max_deviation_m'], plan_stats.get('deviation_m', 0.))
        stats['rotation_sync_stretch_s'] += plan_stats.get('sync_stretch_s', 0.)
        stats['max_rotation_sync_rounds'] = max(stats['max_rotation_sync_rounds'], plan_stats.get('sync_rounds', 0))
        stats['rotation_sync_uniform_runs'] += 1 if plan_stats.get('sync_uniform_rounds', 0) else 0
        if handover in ('join', 'join_reachable'):
            stats['max_join_deviation_m'] = max(stats['max_join_deviation_m'], plan_stats.get('join_max_deviation_m', 0.))
        info.update(handover=handover, candidates_finish_s=finish, motion_start_s=start_s,
                    runs=[dict(kind=k, duration_s=d, length_m=float(getattr(p, 'length', 0.))) for k, p, d in items],
                    merged_vertices=plan_stats.get('merged', 0), blended_vertices=plan_stats.get('blended', 0),
                    rest_vertices=plan_stats.get('rest', 0), rest_reasons=plan_stats.get('rest_reasons', {}),
                    corners=plan_stats.get('corners', [])[:32], max_deviation_m=plan_stats.get('deviation_m', 0.),
                    min_corner_cap_m_s=plan_stats.get('min_corner_cap_m_s'),
                    join_deflection_deg=plan_stats.get('join_deflection_deg'),
                    join_max_deviation_m=plan_stats.get('join_max_deviation_m'),
                    join_spacing_m=plan_stats.get('join_spacing_m'),
                    rotation_sync_rounds=plan_stats.get('sync_rounds', 0),
                    rotation_sync_uniform_rounds=plan_stats.get('sync_uniform_rounds', 0),
                    rotation_sync_stretch_s=plan_stats.get('sync_stretch_s', 0.),
                    rotation_join_brakes=plan_stats.get('rotation_brakes', 0),
                    rotation_sync_work=work, planning_fallback=fallback, skipped_candidates_lower_bound_s=skipped,
                    infeasible_candidates=infeasible, join_reachable=reachable)
        executed_end = plan_end
        if expiry < plan_end:
            end = _cut_and_stop(runner, max(expiry + tau, start_s), plan_end, owner, 'expiry_stops')
            if end < plan_end:
                command['remaining'] = []
        else:
            end = plan_end
    command['nominal_end_monotonic_s'] = runner.epoch + executed_end
    command['end_monotonic_s'] = runner.epoch + end
    command['motion_start_monotonic_s'] = runner.epoch + start_s
    runner.active = command
    planning = time.perf_counter() - wall
    stats['planning_wall_s'] += planning
    stats['max_planning_wall_s'] = max(stats['max_planning_wall_s'], planning)
    executed_s = executed_end - t_c
    stats['slowed_s'] += max(0., executed_s - nominal_s)
    runner._emit('command_dynamics', **info, nominal_s=nominal_s, executed_s=executed_s,
                 slowed_s=max(0., executed_s - nominal_s), end_s=end, planned_end_s=executed_end,
                 expiry_stop=end < executed_end - 1e-12, planning_wall_s=planning, evaluator_only=True)


def begin_profile(runner, owner, make_path, duration, lease_end):
    """Scan / takeoff start: tau (and a brake to rest when moving), then the path from the rest pose; the lease tail
    stops after lease_end + tau. make_path(pose) -> (path, kind) with kind 'rotation' (a rotation run is planned) or
    'profile' (nominal clock). Returns dict(start_s, goal_s, end_s, start_pose)."""
    from activebench.realtime_runner import _Segment, _pose_on_segments
    dynamics = runner.dynamics
    t_h = runner.elapsed + dynamics.tau
    clip_committed(runner, t_h)
    state = motion_state(runner, t_h)
    runner._dyn_stats['carry_s'] += dynamics.tau
    t_r = brake(runner, state, owner)
    if state.moving:
        runner._dyn_stats['brake_then_start'] += 1
    start = max(t_h, t_r)
    pose = _pose_on_segments(runner.segments, runner._initial_pose, start).copy()
    base, kind = make_path(pose)
    _hold_carry(runner, start, owner)
    if kind == 'rotation':
        path = plan_rotation([Leg(base, duration)], 0., 0., dynamics)
        segment = _Segment(start, start + path.duration, path.duration, path, owner)
    else:
        segment = _Segment(start, start + duration, duration, base, owner)
    require_pitch_path(segment.path, runner.dynamics, runner.spec.motion)
    runner.segments.append(segment)
    runner._dyn_lease[owner] = dict(segment=segment, natural_end=segment.end, kind=kind)
    end = apply_lease(runner, owner, lease_end)
    runner._emit('command_dynamics', command_id=owner, commit_s=runner.elapsed, handover_s=t_h,
                 moving_at_handover=bool(state.moving), handover_kind=state.kind,
                 handover='brake_then_start' if state.moving else 'rest', motion_start_s=start,
                 nominal_s=duration, executed_s=runner._dyn_lease[owner]['natural_end'] - runner.elapsed, end_s=end,
                 planned_end_s=runner._dyn_lease[owner]['natural_end'],
                 profile_kind=kind, evaluator_only=True)
    return dict(start_s=start, goal_s=runner._dyn_lease[owner]['natural_end'], end_s=end, start_pose=pose)


def apply_lease(runner, owner, lease_end):
    """(Re)materialize a scan / takeoff lease tail: the planned path runs until lease_end + tau (or its natural end),
    then the minimum stop. Only the future changes (a renewal is accepted before the old lease end). Returns the end
    (rest) time."""
    record = runner._dyn_lease.get(owner)
    if record is None:
        return None
    segment = record['segment']
    runner.segments = [s for s in runner.segments if not (s.command_id == owner and s is not segment
                                                           and s.start >= segment.start)]
    segment.end = record['natural_end']
    cut = lease_end + runner.dynamics.tau
    if cut >= record['natural_end'] - 1e-12:
        return record['natural_end']
    cut = max(cut, segment.start)
    segment.end = cut
    state = motion_state(runner, cut)
    runner._dyn_stats['lease_stops'] += 1
    return brake(runner, state, owner)


def executed_progress(runner, owner, t):
    """Executed rotation (q) of a scan's rotation run at episode time t."""
    best = 0.
    for segment in runner.segments:
        if segment.command_id == owner and isinstance(segment.path, RunPath) and segment.start <= t:
            local = min(t, segment.end) - segment.start
            best = segment.path.q_state(local)[0]
    return best


def committed_distance(runner, left, right):
    """Path length along the committed segments over [left, right] (episode s)."""
    total = 0.
    index = bisect.bisect_right(runner.segments, left, key=lambda segment: segment.end)
    for segment in runner.segments[index:]:
        if segment.start >= right:
            break
        a, b = max(left, segment.start), min(right, segment.end)
        if b <= a:
            continue
        u0, u1 = (a - segment.start) / segment.duration, (b - segment.start) / segment.duration
        path = segment.path
        if hasattr(path, 'distance_between'):
            total += path.distance_between(u0, u1)
        else:
            total += path.length * (u1 - u0)
    return total


def committed_end(runner):
    return runner.segments[-1].end if runner.segments else 0.


def _translation_rest(path):
    """Local time at which a stop path's position is at rest (a chain's translation; any other path's end)."""
    return float(getattr(path, 'translation_duration', path.duration))


class BrakeTrack:
    """The committed trajectory until t_b, then the minimum stop along it from the committed state at t_b, then the
    rest pose (no segment is changed)."""

    def __init__(self, runner, t_b):
        self.runner, self.t_b = runner, t_b
        state = motion_state(runner, t_b)
        self.state = state
        stop, kind = stop_path(runner, state)
        self.follow = stop == 'follow'
        self.stop = None if self.follow else stop
        # rest_s is the body's rest (the translation's): a chain's rotation axes may brake on after it (v2)
        if self.follow:
            self.rest_s = state.segment.start + _translation_rest(state.segment.path)
        elif stop is None:
            self.rest_s = t_b
        else:
            self.rest_s = t_b + _translation_rest(stop)
        self.speed = float(np.linalg.norm(state.path.kinematics_t(state.local)['velocity'])) \
            if state.moving and hasattr(state.path, 'kinematics_t') else 0.
        self.brake_distance = 0. if self.stop is None else float(self.stop.length)
        if self.follow:
            segment = state.segment
            self.brake_distance = segment.path.distance_between(state.local / segment.duration, 1.)

    def position(self, t):
        from activebench.collision_motion import planned_pose
        if t <= self.t_b + 1e-12:
            return planned_pose(self.runner, t).position
        if self.follow:
            segment = self.state.segment
            return segment.path.pose_at(min((t - segment.start) / segment.duration, 1.)).position
        if self.stop is None:
            return self.state.pose.position
        return self.stop.pose_at(min((t - self.t_b) / self.stop.duration, 1.)).position

    def rest_committed_time(self, cursor):
        """Committed time at which the committed path covers the distance this track travels from cursor to rest."""
        target = committed_distance(self.runner, cursor, self.t_b) + self.brake_distance
        lo, hi = cursor, max(committed_end(self.runner), cursor)
        if committed_distance(self.runner, cursor, hi) <= target + 1e-12:
            return max(self.t_b, min(hi, self.rest_s)) if target <= 0. else hi
        for _ in range(60):
            mid = .5 * (lo + hi)
            if committed_distance(self.runner, cursor, mid) < target:
                lo = mid
            else:
                hi = mid
            if hi - lo <= 1e-6:
                break
        return hi

    def curved_spans(self):
        """Episode-time spans of curved motion on the brake part."""
        if self.stop is None or self.follow:
            return []
        return [(self.t_b + a, self.t_b + b) for a, b in getattr(self.stop, 'curved_spans', lambda: [])()]
