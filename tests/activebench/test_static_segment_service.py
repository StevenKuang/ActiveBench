"""static_mesh_segment on GS-only stages: zero-radius proxy traversal, routing and provenance labels (CPU)."""
from types import SimpleNamespace

import numpy as np
import pytest

from activebench.collision import FREE, OCCUPIED, UNKNOWN, FrozenVoxelCollider
from activebench.realtime_runner import RealtimeEpisodeRunner
from activebench.runner import EpisodeRunner, static_segment_locations, static_segment_source


def proxy(states, origin=(0., 0., 0.), size=.1):
    return FrozenVoxelCollider(np.asarray(states, dtype=np.uint8), origin, size)


def hit_params(start, end, points):
    start, end = np.asarray(start, float), np.asarray(end, float)
    direction = end - start
    return [float((np.asarray(p) - start) @ direction / (direction @ direction)) for p in points]


def corridor(length=10):
    states = np.full((length, 3, 3), FREE, np.uint8)
    return states


def test_free_corridor_has_no_hits_and_zero_length_segments_are_empty():
    c = proxy(corridor())
    assert c.segment_hits([.05, .15, .15], [.95, .15, .15]) == []
    assert c.segment_hits([.15, .15, .15], [.15, .15, .15]) == []


@pytest.mark.parametrize('kind', [OCCUPIED, UNKNOWN])
def test_entry_point_is_the_first_non_free_cell_face(kind):
    states = corridor()
    states[4, 1, 1] = kind
    c = proxy(states)
    hits = c.segment_hits([.05, .15, .15], [.95, .15, .15])
    assert len(hits) == 1 and np.allclose(hits[0], [.4, .15, .15])
    reverse = c.segment_hits([.95, .15, .15], [.05, .15, .15])
    assert len(reverse) == 1 and np.allclose(reverse[0], [.5, .15, .15])


def test_each_run_contributes_one_entry_and_the_end_is_exclusive():
    states = corridor()
    states[2:4, 1, 1] = OCCUPIED
    states[6, 1, 1] = UNKNOWN
    c = proxy(states)
    hits = c.segment_hits([.05, .15, .15], [.95, .15, .15])
    assert np.allclose(hits, [[.2, .15, .15], [.6, .15, .15]])
    # The entry exactly at the segment end is not strictly before it (mesh rule: ray_distance < length).
    assert c.segment_hits([.05, .15, .15], [.2, .15, .15]) == []


def test_start_inside_non_free_cell_hits_at_start():
    states = corridor()
    states[0, 1, 1] = OCCUPIED
    hits = proxy(states).segment_hits([.05, .15, .15], [.55, .15, .15])
    assert np.allclose(hits, [[.05, .15, .15]])


def test_leaving_the_grid_box_is_a_hit_at_the_exit_and_outside_start_at_the_start():
    c = proxy(corridor())
    hits = c.segment_hits([.85, .15, .15], [1.25, .15, .15])
    assert np.allclose(hits, [[1., .15, .15]])
    assert np.allclose(c.segment_hits([-.1, .15, .15], [.5, .15, .15]), [[-.1, .15, .15]])
    assert np.allclose(c.segment_hits([.5, .4, .15], [.6, .4, .15]), [[.5, .4, .15]])


def test_random_grids_match_dense_sampling():
    rng = np.random.default_rng(7)
    checked = 0
    for trial in range(60):
        shape = tuple(int(v) for v in rng.integers(4, 12, 3))
        states = np.where(rng.random(shape) < .25, rng.choice([OCCUPIED, UNKNOWN], shape), FREE).astype(np.uint8)
        origin = rng.uniform(-1, 1, 3)
        c = proxy(states, origin, .1)
        lo, hi = c.origin, c.upper
        for _ in range(10):
            start = rng.uniform(lo, hi)
            end = rng.uniform(lo - .2, hi + .2)
            points = c.segment_hits(start, end)
            t_dda = hit_params(start, end, points)
            assert t_dda == sorted(t_dda) and all(0. <= t < 1. for t in t_dda)
            n = 40001
            t = np.arange(n) / n
            samples = start + (end - start) * t[:, None]
            inside = np.all((samples >= lo) & (samples <= hi), axis=1)
            index = np.clip(np.floor((samples - lo) / c.voxel_size).astype(int), 0, np.asarray(shape) - 1)
            blocked = ~inside | (states[tuple(index.T)] != FREE)
            run_starts = t[blocked & ~np.r_[False, blocked[:-1]]]
            # Every sampled run is reported at or before its first blocked sample (never missed).
            for value in run_starts:
                assert any(value - 1. / n - 1e-9 <= h <= value + 1e-9 for h in t_dda), (trial, value, t_dda)
            # Every report is a real entry: just after it the segment is in a non-free cell or outside.
            for h in t_dda:
                probe = start + (end - start) * min(h + 1e-7, 1 - 1e-12)
                cell = np.clip(np.floor((probe - lo) / c.voxel_size).astype(int), 0, np.asarray(shape) - 1)
                assert (np.any(probe < lo) or np.any(probe > hi) or states[tuple(cell)] != FREE), (trial, h)
            checked += 1
    assert checked == 600


def fake_runner(scene_path, *, collider=None):
    sim = SimpleNamespace(static_mesh_segment=lambda start, end: [[9., 9., 9.]])
    spec = SimpleNamespace(scene=SimpleNamespace(habitat=SimpleNamespace(scene_path=scene_path)),
                           clock_mode='realtime_wall_v1')
    return SimpleNamespace(spec=spec, sim=sim, collider=collider)


def test_routing_by_stage_type_and_missing_proxy_failure():
    states = corridor()
    states[4, 1, 1] = OCCUPIED
    c = proxy(states)
    mesh = fake_runner('/data/apartment_1.glb', collider=c)
    assert static_segment_locations(mesh, [.05, .15, .15], [.95, .15, .15]) == ([[9., 9., 9.]], 'static_collision_mesh_gt')
    for suffix in ('.gs.ply', '.3dgs.ply'):
        gs = fake_runner('/data/interior_0007' + suffix, collider=c)
        locations, source = static_segment_locations(gs, [.05, .15, .15], [.95, .15, .15])
        assert source == 'static_collision_proxy_gt' and np.allclose(locations, [[.4, .15, .15]])
        with pytest.raises(ValueError, match='collision proxy'):
            static_segment_locations(fake_runner('/data/x' + suffix), [0, 0, 0], [1, 0, 0])
    assert static_segment_source('/x/17DRP5sb8fy.glb') == 'static_collision_mesh_gt'


def test_scene_query_records_the_geometry_source():
    states = corridor()
    states[4, 1, 1] = OCCUPIED
    runner = fake_runner('/data/interior_0044.gs.ply', collider=proxy(states))
    state = SimpleNamespace(time=3.5, oracle_queries=[])
    info = SimpleNamespace(required_services=['static_mesh_segment'])
    request = {'service': 'static_mesh_segment', 'start': [.05, .15, .15], 'end': [.95, .15, .15]}
    result = EpisodeRunner._scene_query(runner, request, state, info, 0.)
    assert np.allclose(result['locations'], [[.4, .15, .15]])
    assert state.oracle_queries[0]['source'] == 'static_collision_proxy_gt'
    assert state.oracle_queries[0]['time_s'] == 3.5


@pytest.mark.parametrize('path,label', [('/a/apartment_1.glb', 'static_collision_mesh_gt'),
                                        ('/a/interior_0007.gs.ply', 'static_collision_proxy_gt')])
def test_realtime_input_contract_labels_the_segment_source(path, label):
    spec = SimpleNamespace(input_mode='minimal', provide_depth=True,
                           scene=SimpleNamespace(habitat=SimpleNamespace(scene_path=path)))
    info = SimpleNamespace(needs_rgb=True, needs_intrinsics=True, pose_access='gt', needs_depth=True,
                           needs_imu=False, required_services=['static_mesh_segment'])
    contract = RealtimeEpisodeRunner._input_contract(SimpleNamespace(spec=spec, info=info))
    assert contract['oracle_services'] == {'static_mesh_segment': label}


MAGICIAN_INFO = dict(needs_rgb=True, needs_depth=True, pose_access='gt', needs_intrinsics=True,
                     needs_imu=False, required_services=['static_mesh_segment'])


def sensor_cache_payload(contract):
    observation = dict(rgb_path='a.png', depth_path='a.npy', pose=[0, 0, 0, 0, 0], time=0.1, intrinsics=None,
                       imu_samples=None, imu_calibration=None, stream_frames=[], action_candidates=None, step=0,
                       task=None)
    return dict(protocol='activebench_realtime_rpc_v1', episode_id='e', op='sensor_cache', sensor_sequence=0,
                measurement_time_s=0.1, availability_monotonic_s=10.2, enqueued_monotonic_s=10.3,
                context=dict(epoch_monotonic_s=10.0, deadline_monotonic_s=310.0, input_contract=contract),
                observation=observation)


@pytest.mark.parametrize('path', ['/x/habitat-test-scenes/apartment_1.glb',
                                  '/x/gs_scenes/train/interior_0007_840137/interior_0007_840137.gs.ply'])
def test_campaign_transport_admits_the_segment_provenance_of_both_stage_types(path):
    """campaign-ros relays every legacy_blocking sensor through the ROS sidecar with the runner's input contract."""
    from activebench.ros_bridge import BridgeError, SensorCacheAdmission
    spec = SimpleNamespace(input_mode='minimal', provide_depth=True,
                           scene=SimpleNamespace(habitat=SimpleNamespace(scene_path=path)))
    contract = RealtimeEpisodeRunner._input_contract(SimpleNamespace(spec=spec, info=SimpleNamespace(**MAGICIAN_INFO)))

    def admission():
        cache = SensorCacheAdmission()
        cache.info, cache.input_mode, cache.ready_at = MAGICIAN_INFO, 'minimal', 0.0
        return cache
    admission().accept(sensor_cache_payload(contract), 'e', 10.4)
    forged = dict(contract, oracle_services={'static_mesh_segment': 'collision_contact_points'})
    with pytest.raises(BridgeError, match='oracle services'):
        admission().accept(sensor_cache_payload(forged), 'e', 10.4)


def test_worker_begin_context_allowlist_includes_the_proxy_label():
    import ast
    from pathlib import Path
    source = (Path(__file__).resolve().parents[2] / 'src/activebench/realtime_rpc.py').read_text()
    validate = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == '_validate_context')
    labels = {c.value for c in ast.walk(validate) if isinstance(c, ast.Constant) and isinstance(c.value, str)}
    assert {'static_collision_mesh_gt', 'static_collision_proxy_gt'} <= labels
