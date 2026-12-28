"""Portable editor motion, evaluated from the simulator's trajectory contracts.

No renderer is imported. Recorded tracks keep every relevant knot; sampling a
fixed number of points would cut corners and alter reversals during scrubbing.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from activebench.distractors import CircleOrbit, WaypointPatrol, make_trajectory
from activebench.humans import RecordedHumanTrajectory

SCHEMA = 'activebench_editor_motion_v1'
MAX_KNOTS = 2_000_002


def _recorded(times, positions, yaws, duration, distances=None):
    if len(times) > MAX_KNOTS:
        raise ValueError('editor motion exceeds the bounded knot count')
    result = dict(schema=SCHEMA, type='recorded', times=np.asarray(times).tolist(),
                positions=np.asarray(positions).tolist(), yaws=np.asarray(yaws).tolist(),
                horizon_s=float(duration), yaw_convention='human_root')
    if distances is None:
        distances = np.concatenate([[0.], np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1))])
    result['distances'] = np.asarray(distances).tolist()
    return result


def _editable_human_times(actors, duration):
    # Match compile_human_recording, including other humans' turning knots.
    from .document import _turning_times
    if duration * 30. > 2_000_000:
        raise ValueError('editor motion exceeds the bounded acquisition horizon')
    trajectories = [make_trajectory(a['trajectory']) for a in actors]
    times = np.unique(np.concatenate([
        np.linspace(0., duration, max(2, math.ceil(duration * 30.) + 1)),
        *[_turning_times(t, duration) for t in trajectories],
    ]))
    if len(times) > MAX_KNOTS:
        raise ValueError('editor motion exceeds the bounded knot count')
    return times


def _human_waypoints(actor, duration, times):
    from .document import _number
    trajectory = make_trajectory(actor['trajectory'])
    heading_offset = _number(actor['trajectory'].get('heading_offset_rad', 0.),
                             'human heading offset', minimum=-math.inf)
    positions, headings = [], []
    dt = min(1e-5, max(1e-9, duration / 1e8))
    for time in times:
        position, _ = trajectory.pose_at(float(time))
        before = trajectory.pose_at(max(0., float(time) - dt))[0]
        after = trajectory.pose_at(min(duration, float(time) + dt))[0]
        direction = after - before
        if float(np.linalg.norm(direction)) < 1e-10:
            direction = trajectory.pose_at(float(time) + dt)[0] - position
        heading = math.atan2(-float(direction[2]), float(direction[0])) if trajectory.face_motion else 0.
        positions.append(position)
        headings.append(heading + heading_offset)
    return _recorded(times, positions, headings, duration)


def _imported_human(actor, duration):
    track = RecordedHumanTrajectory(actor['trajectory'])
    source_times = track.data[0]
    if source_times[-1] < duration - 1e-7:
        raise ValueError('human recording does not cover the acquisition horizon: ' + actor['name'])
    # Clipped endpoints preserve interpolation within the source's first/last
    # segments, while all interior knots preserve its exact piecewise motion.
    times = np.concatenate([[0.], source_times[(source_times > 0.) & (source_times < duration)], [duration]])
    states = [track.state_at(float(t)) for t in times]
    return _recorded(times, [s[0] for s in states], [s[1] for s in states], duration,
                     distances=[s[2] for s in states])


def _rigid_motion(actor, seed, duration):
    trajectory = make_trajectory(actor['trajectory'], seed=seed)
    common = dict(schema=SCHEMA, horizon_s=float(duration), yaw_convention='rigid_y')
    if isinstance(trajectory, WaypointPatrol):
        return dict(common, type='waypoint_patrol', waypoints=trajectory.waypoints.tolist(),
                    speed=float(trajectory.speed), mode=trajectory.mode,
                    phase=float(trajectory.phase), face_motion=trajectory.face_motion,
                    resolved_seed=int(actor['trajectory'].get('seed', seed)))
    if isinstance(trajectory, CircleOrbit):
        return dict(common, type='circle', center=trajectory.center.tolist(),
                    radius=float(trajectory.radius), angular_speed=float(trajectory.angular_speed),
                    phase=float(trajectory.phase), face_motion=trajectory.face_motion)
    raise ValueError('unsupported portable editor trajectory')


def motion_pose(motion, time):
    """Evaluate a portable motion record without starting Habitat."""
    time = float(time)
    horizon = float(motion['horizon_s'])
    if not math.isfinite(time) or time < -1e-7 or time > horizon + 1e-7:
        raise ValueError('motion time is outside the acquisition horizon')
    time = min(max(time, 0.), horizon)
    if motion['type'] != 'recorded':
        position, yaw = make_trajectory(motion).pose_at(time)
        return position.tolist(), float(yaw)
    times = np.asarray(motion['times'])
    k = min(max(int(np.searchsorted(times, time, side='right')) - 1, 0), len(times) - 2)
    weight = float(np.clip((time - times[k]) / (times[k + 1] - times[k]), 0., 1.))
    a, b = np.asarray(motion['positions'][k]), np.asarray(motion['positions'][k + 1])
    yaw = motion['yaws'][k]
    delta = (motion['yaws'][k + 1] - yaw + np.pi) % (2 * np.pi) - np.pi
    return ((1. - weight) * a + weight * b).tolist(), float(yaw + weight * delta)


def geometry_motion(scene, duration, trajectory_seed=0):
    """Return portable actor records for every independently edited condition."""
    duration = float(duration)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('motion horizon must be finite and positive')
    profiles = {}
    for difficulty, profile in scene['difficulty_profiles'].items():
        editable = [a for a in profile['humans'] if a['trajectory']['type'] == 'waypoint_patrol']
        human_times = _editable_human_times(editable, duration) if editable else None
        records = []
        for group, kind in (('distractors', 'object'), ('humans', 'human')):
            for index, actor in enumerate(profile[group]):
                if kind == 'object':
                    motion = _rigid_motion(actor, int(trajectory_seed) + index, duration)
                elif actor['trajectory']['type'] == 'recorded_crowd':
                    motion = _imported_human(actor, duration)
                else:
                    motion = _human_waypoints(actor, duration, human_times)
                position, yaw = motion_pose(motion, 0.)
                waypoints = motion.get('waypoints', motion.get('positions', []))
                records.append(dict(kind=kind, index=index, name=actor['name'],
                                    position=position, yaw=yaw, waypoints=copy.deepcopy(waypoints),
                                    source_trajectory=copy.deepcopy(actor['trajectory']),
                                    trajectory_seed=int(trajectory_seed), motion=motion))
        profiles[difficulty] = records
    return profiles
