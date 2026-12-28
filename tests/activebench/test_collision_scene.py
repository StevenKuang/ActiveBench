"""CPU-only scene-owner collision geometry and episode contracts."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import copy
import threading

import numpy as np
import pytest

from activebench.collision import FrozenVoxelCollider
from activebench.distractors import CircleOrbit, DistractorSpec, WaypointPatrol
from activebench.episode import EpisodeSpec
from activebench.humans import RecordedHumanTrajectory
from activebench.sim import DynamicSceneSim


def payload(**episode):
    return dict(habitat=dict(scene_path='/tmp/scene.glb'),
        episode=dict(clock_mode='realtime_wall_v1', collision='swept3d_v1',
            collision_config=dict(proxy_path='/tmp/proxy.npz', proxy_sha256='a'*64,
                                  body_radius_m=.15, contact_margin_m=.005), **episode))


def test_swept_episode_config_and_copy():
    original = payload()
    spec = EpisodeSpec.from_dict(original)
    assert spec.collision == 'swept3d_v1' and spec.collision_config['body_radius_m'] == .15
    original['episode']['collision_config']['body_radius_m'] = 100
    assert spec.collision_config['body_radius_m'] == .15


@pytest.mark.parametrize('key,value', [('proxy_path', 'relative.npz'), ('proxy_sha256', 'abc'),
    ('body_radius_m', 0), ('body_radius_m', True), ('contact_margin_m', -1),
    ('contact_margin_m', float('nan')), ('unknown', 1)])
def test_collision_config_invalid(key, value):
    original = payload()
    original['episode']['collision_config'][key] = value
    with pytest.raises(ValueError):
        EpisodeSpec.from_dict(original)


def test_collision_config_required_and_no_historical_or_dangling_config():
    original = payload()
    del original['episode']['collision_config']['body_radius_m']
    with pytest.raises(ValueError):
        EpisodeSpec.from_dict(original)
    for clock, collision in [('sync_wall', 'swept3d_v1'), ('motion_only', 'swept3d_v1'),
                             ('realtime_wall_v1', 'none'), ('realtime_wall_v1', 'navmesh')]:
        original = payload()
        original['episode'].update(clock_mode=clock, collision=collision)
        with pytest.raises(ValueError):
            EpisodeSpec.from_dict(original)
    for mode in ('none', 'navmesh'):
        original = payload()
        original['episode']['collision'] = mode
        del original['episode']['collision_config']
        assert EpisodeSpec.from_dict(original).collision == mode


def scene(trajectory, local=((-1., -.5, -.25), (1., .5, .25))):
    sim = DynamicSceneSim.__new__(DynamicSceneSim)
    sim._scene_owner = threading.get_ident()
    spec = DistractorSpec('object', '/unused/template', {}, _built=trajectory)
    obj = SimpleNamespace(aabb=SimpleNamespace(min=list(local[0]), max=list(local[1])),
                          translation=[99, 98, 97], rotation='unchanged')
    sim.config = SimpleNamespace(distractors=[spec], humans=[], trajectory_seed=0)
    sim._objects, sim._humans = [obj], []
    sim.env = SimpleNamespace(camera='unchanged')
    return sim


def contains(bounds, point):
    return np.all(np.asarray(point) >= np.asarray(bounds)[0] - 1e-12) and np.all(
        np.asarray(point) <= np.asarray(bounds)[1] + 1e-12)


def test_rotated_local_aabb_corners_and_no_world_mutation():
    trajectory = WaypointPatrol([[0, 0, 0], [2, 0, 0]], speed=1, mode='pingpong')
    sim = scene(trajectory)
    before = copy.deepcopy(sim._objects[0].__dict__)
    result = sim.collision_obstacles(0., .1)[0]
    endpoint = result['approximation']['endpoint_world_aabbs'][0]
    # Heading +X is yaw pi/2: local long X axis becomes world Z.
    assert np.allclose(endpoint, [[-.25, -.5, -1], [.25, .5, 1]])
    assert sim._objects[0].__dict__ == before
    assert sim.env.camera == 'unchanged'
    assert result['approximation']['rotation'] == 'straight_waypoint_endpoint_heading_aabb_union'


def test_circle_and_waypoint_reversal_covered_continuously():
    for trajectory, stop in [(CircleOrbit([0, 0, 0], 1., angular_speed=1.), 2*np.pi),
                              (WaypointPatrol([[0, 0, 0], [2, 0, 0]], speed=2., mode='pingpong'), 2.)]:
        sim = scene(trajectory, local=((-0.1, -.1, -.1), (.1, .1, .1)))
        obstacle = sim.collision_obstacles(0., float(stop))[0]
        for time in np.linspace(0., stop, 101):
            center, yaw = trajectory.pose_at(time)
            u = time / stop
            bounds = (1-u)*np.asarray(obstacle['bounds_start']) + u*np.asarray(obstacle['bounds_end'])
            assert contains(bounds, center)
            corner = np.asarray([.1, .1, .1])
            c, s = np.cos(yaw), np.sin(yaw)
            point = center + np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ corner
            assert contains(bounds, point)


def test_no_query_after_requested_interval():
    class BoundedWaypoint(WaypointPatrol):
        def pose_at(self, time):
            assert .3 <= time <= .4
            return super().pose_at(time)
    sim = scene(BoundedWaypoint([[0, 0, 0], [2, 0, 0]]))
    sim.collision_obstacles(.3, .4)


def test_owner_and_invalid_interval_boundaries():
    sim = scene(CircleOrbit([0, 0, 0], 1.))
    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(RuntimeError, match='outside simulator owner'):
            pool.submit(sim.collision_obstacles, 0., .1).result()
    for a, b in [(-1., 0.), (1., 0.), (0., float('inf')), (False, .1)]:
        with pytest.raises(ValueError):
            sim.collision_obstacles(a, b)


def test_unknown_trajectory_and_actor_roster_fail_explicitly():
    sim = scene(SimpleNamespace(pose_at=lambda time: (np.zeros(3), 0)))
    with pytest.raises(ValueError, match='unsupported rigid'):
        sim.collision_obstacles(0., .1)
    sim._objects = []
    with pytest.raises(RuntimeError, match='roster differs'):
        sim.collision_obstacles(0., .1)


def test_recorded_human_turn_envelope_and_no_joint_mutation():
    sim = scene(CircleOrbit([0, 0, 0], 1.))
    sim._objects, sim.config.distractors = [], []
    trajectory = RecordedHumanTrajectory.__new__(RecordedHumanTrajectory)
    times = np.array([0., 1., 2.])
    points = np.array([[[0., 0., 0.]], [[1., 0., 1.]], [[2., 0., 0.]]])
    trajectory.data = (times, points, np.zeros((3, 1)), np.array([[0.], [1.], [2.]]), {})
    trajectory.index = 0
    spec = SimpleNamespace(name='pedestrian', body_radius=.3, body_height=1.8)
    human = SimpleNamespace(spec=spec, trajectory=trajectory, obj=SimpleNamespace(joints=[1, 2, 3]))
    sim._humans, sim.config.humans = [human], [spec]
    result = sim.collision_obstacles(.5, 1.5)[0]
    assert result['id'] == 'human:pedestrian'
    assert result['bounds_start'] == result['bounds_end']
    assert contains(result['bounds_start'], [1., 1.8, 1.3])
    assert human.obj.joints == [1, 2, 3]


def test_numerical_retreat_is_clear_and_can_leave_wall():
    states = np.ones((100, 100, 100), dtype=np.uint8)
    states[53, :, :] = 2
    world = FrozenVoxelCollider(states, [0., 0., 0.], .05)
    start, end = np.array([2., 2.5, 2.5]), np.array([3., 2.5, 2.5])
    result = world.sweep(start, end)
    stopped = start + result['fraction']*(end-start)
    contact = start + result['contact_fraction']*(end-start)
    assert 0 < np.linalg.norm(stopped-contact) <= 1.000001e-6
    assert world.clearpose(stopped)
    assert not world.sweep(stopped, start)['blocked']



def test_instantaneous_shape_uses_actual_rotated_aabb_not_sphere():
    trajectory = WaypointPatrol([[0, 0, 0], [2, 0, 0]], speed=1, mode='pingpong')
    sim = scene(trajectory, local=((-2., -.1, -.05), (2., .1, .05)))
    obstacle = sim.collision_obstacles(.5, .5)[0]
    assert np.allclose(obstacle['bounds_start'], [[.45, -.1, -2.], [.55, .1, 2.]])
    assert obstacle['bounds_start'] == obstacle['bounds_end']
    assert obstacle['approximation']['rotation'] == 'instantaneous_rotated_local_aabb'
    assert obstacle['approximation']['local_origin_sphere_radius_m'] is None


def test_short_straight_waypoint_shape_is_tight():
    trajectory = WaypointPatrol([[0, 0, 0], [2, 0, 0]], speed=1, mode='pingpong')
    obstacle = scene(trajectory, local=((-2., -.1, -.05), (2., .1, .05))).collision_obstacles(.5, .51)[0]
    assert obstacle['approximation']['rotation'] == 'straight_waypoint_endpoint_heading_aabb_union'
    assert np.asarray(obstacle['bounds_start'])[1, 0] - np.asarray(obstacle['bounds_start'])[0, 0] < .12
    assert obstacle['approximation']['local_origin_sphere_radius_m'] is None


def test_endpoint_turn_union_covers_heading_jump_without_full_sphere():
    trajectory = WaypointPatrol([[0, 0, 0], [1, 0, 0], [1, 0, 1]], speed=1, mode='pingpong')
    obstacle = scene(trajectory).collision_obstacles(.9, 1.)[0]
    assert obstacle['approximation']['rotation'] == 'straight_waypoint_endpoint_heading_aabb_union'
    for time in [.9, .95, np.nextafter(1., 0.), 1.]:
        center, yaw = trajectory.pose_at(time)
        c, s = np.cos(yaw), np.sin(yaw)
        point = center + np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ np.array([1., .5, .25])
        u = (time-.9)/.1
        bounds = (1-u)*np.asarray(obstacle['bounds_start']) + u*np.asarray(obstacle['bounds_end'])
        assert contains(bounds, point)


def test_internal_turn_still_uses_conservative_sphere():
    trajectory = WaypointPatrol([[0, 0, 0], [1, 0, 0], [1, 0, 1]], speed=1, mode='pingpong')
    obstacle = scene(trajectory).collision_obstacles(.9, 1.1)[0]
    assert obstacle['approximation']['rotation'] == 'conservative_local_origin_bounding_sphere_aabb'


@pytest.mark.parametrize('scalar', [float, np.float32, np.float64, np.int32, np.int64])
def test_collision_interval_accepts_real_scalars_and_normalizes_trajectory_time(scalar):
    class TypedCircle(CircleOrbit):
        def pose_at(self, time):
            assert type(time) is float
            return super().pose_at(time)
    sim = scene(TypedCircle([0, 0, 0], 1.))
    start, end = scalar(0), scalar(1)
    expected = sim.collision_obstacles(float(start), float(end))
    assert sim.collision_obstacles(start, end) == expected


@pytest.mark.parametrize('scalar', [np.float32, np.float64])
def test_collision_interval_numpy_fractional_and_nextafter_segment_boundaries(scalar):
    sim = scene(CircleOrbit([0, 0, 0], 1.))
    for start, end in [(scalar(.3), scalar(.4)),
                       (scalar(.9), np.nextafter(scalar(1), scalar(0))),
                       (scalar(.4), scalar(.4))]:
        assert sim.collision_obstacles(start, end) == sim.collision_obstacles(float(start), float(end))


@pytest.mark.parametrize('start,end', [
    (True, .1), (0., np.bool_(True)), (np.bool_(False), .1),
    (0j, 1.), (0., np.complex64(1)), (np.array(0.), 1.),
    (0., np.array([1.])), ('0', 1.), (None, 1.),
    (np.float32(np.nan), 1.), (0., np.float64(np.inf)),
    (-np.inf, 1.), (np.float32(-.1), 1.),
    (np.float64(.4), np.float64(.3)), (10**1000, 10**1001),
])
def test_collision_interval_rejects_non_scalar_non_real_and_invalid_bounds(start, end):
    sim = scene(CircleOrbit([0, 0, 0], 1.))
    with pytest.raises(ValueError, match='collision interval must be finite'):
        sim.collision_obstacles(start, end)
