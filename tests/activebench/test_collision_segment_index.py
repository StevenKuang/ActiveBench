"""Per-tick collision bookkeeping indexes the time-ordered segments; results equal the linear scans."""
import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest

import activebench.collision_motion as cm
from activebench.common.camera import CameraPose
from activebench.realtime_runner import _Segment


class Path:
    def __init__(self, a, b, profile=None):
        self.start, self.target, self.profile = CameraPose.from_xyz_yaw_pitch(a), CameraPose.from_xyz_yaw_pitch(b), profile
        if profile is None:
            del self.profile

    def pose_at(self, u):
        return CameraPose.from_xyz_yaw_pitch((1 - u) * self.start.position + u * self.target.position)


def segments(seed):
    rng, t, out, x = np.random.default_rng(seed), 0., [], np.zeros(3)
    profile = SimpleNamespace(height_knots=((2., 0.), (6., .4), (10., .2), (14., .4)))
    for i in range(300):
        t += rng.choice([0., rng.uniform(0, .05)])  # gaps and touching segments
        duration = rng.choice([0., rng.uniform(.01, .3)])
        y = x + rng.normal(size=3) * .05
        path = Path(x, y, profile if i == 0 else None)
        end = t + duration if i else t + 3.  # the takeoff lease ends before later knots
        out.append(_Segment(t, end, max(duration, 1e-9) if i else 14., path, 'c%d' % (i // 7), completed=bool(rng.integers(2))))
        t, x = end, y
    return out


def linear_planned_pose(runner, stamp):
    pose = runner._initial_pose
    for segment in runner.segments:
        if stamp < segment.start:
            break
        pose = segment.pose_at(min(stamp, segment.end))
        if stamp <= segment.end:
            break
    return pose.copy()


def linear_segment_at(runner, left, right):
    return next((s for s in runner.segments if s.start < right and s.end > left), None)


def linear_boundary(runner, cursor, boundary):
    for segment in runner.segments:
        for value in (segment.start, segment.end):
            if cursor + 1e-12 < value < boundary:
                boundary = value
        for stamp, _ in getattr(getattr(segment.path, 'profile', None), 'height_knots', ()):
            value = segment.start + stamp
            if cursor + 1e-12 < value < boundary:
                boundary = value
    return boundary


def runner(seed, record):
    collider = SimpleNamespace(sweep=lambda a, b, dynamic_obstacles: record.append((a.tolist(), b.tolist())) or dict(blocked=False))
    return SimpleNamespace(segments=segments(seed), _initial_pose=CameraPose.from_xyz_yaw_pitch([0., 0., 0.]),
                           elapsed=0., config=SimpleNamespace(control_hz=100.), collider=collider,
                           sim=SimpleNamespace(collision_obstacles=lambda a, b: []), _collision_last_contact=None,
                           active=None, _emit=lambda *a, **k: None)


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_indexed_lookups_equal_linear_scans(seed):
    r = runner(seed, [])
    rng = np.random.default_rng(seed + 10)
    stop = r.segments[-1].end + .2
    for stamp in np.concatenate([rng.uniform(0, stop, 400), [s.start for s in r.segments], [s.end for s in r.segments]]):
        assert np.array_equal(cm.planned_pose(r, stamp).as_list(), linear_planned_pose(r, stamp).as_list())
        right = stamp + rng.uniform(0, .02)
        assert cm._segment_at(r, stamp, right) is linear_segment_at(r, stamp, right)


@pytest.mark.parametrize('seed', [0, 1])
def test_advance_collision_sweeps_the_same_intervals(seed, monkeypatch):
    indexed, reference = [], []
    a, b = runner(seed, indexed), runner(seed, reference)
    stop = a.segments[-1].end + .1
    period = .01
    for step in range(1, int(stop / .037) + 1):  # irregular advances, as the controller loop
        end = min(stop, step * .037)
        cm.advance_collision(a, end)
        a.elapsed = end
    def old(runner, end):  # the original loop body, with linear scans
        cursor = runner.elapsed
        while cursor < end - 1e-12:
            next_tick = (math.floor(cursor / period) + 1) * period
            if next_tick <= cursor + 1e-12:
                next_tick = cursor + period
            boundary = linear_boundary(runner, cursor, min(end, next_tick))
            p, q = linear_planned_pose(runner, cursor), linear_planned_pose(runner, boundary)
            runner.collider.sweep(p.position, q.position, dynamic_obstacles=[])
            cursor = boundary
    for step in range(1, int(stop / .037) + 1):
        end = min(stop, step * .037)
        old(b, end)
        b.elapsed = end
    assert len(indexed) == len(reference) and indexed == reference
