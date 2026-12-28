"""CPU ray-fusion contracts; no simulator construction or GPU work."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("numba", reason="proxy preparation runs in the qualified Habitat environment")

from activebench.collision_proxy import (FREE, OCCUPIED, UNKNOWN, ProxyGrid,
    coverage, fuse_depth, save_proxy_new)


def ray_grid():
    return ProxyGrid(np.array([-1.5, -1.5, 0.]), (3, 3, 8), 1.)


def pose_at(xyz=(0., 0., .5)):
    pose = np.eye(4)
    pose[:3, 3] = xyz
    return pose


def test_z_depth_free_before_surface_occupied_band_and_unknown_behind():
    grid = ray_grid()
    states = grid.empty()
    stats = fuse_depth(states, grid.origin, 1., np.array([[3.]]), np.eye(3), pose_at(), surface_band=.1)
    np.testing.assert_array_equal(states[1, 1], [FREE, FREE, FREE, OCCUPIED, UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN])
    assert stats['valid_rays'] == 1 and stats['new_occupied'] == 1
    assert coverage(states)['unknown'] == states.size-4


def test_occupied_evidence_wins_over_subsequent_free_ray():
    grid = ray_grid()
    states = grid.empty()
    states[1, 1, 1] = OCCUPIED
    fuse_depth(states, grid.origin, 1., np.array([[4.]]), np.eye(3), pose_at(), surface_band=.1)
    assert states[1, 1, 1] == OCCUPIED


def test_invalid_depth_never_creates_free_or_start_bubble():
    grid = ray_grid()
    states = grid.empty()
    stats = fuse_depth(states, grid.origin, 1., np.array([[0., -1., np.inf, np.nan]]), np.eye(3), pose_at())
    assert not states.any() and stats['invalid_rays'] == 4 and stats['valid_rays'] == 0


def test_opencv_rigid_transform_controls_world_ray_direction():
    grid = ProxyGrid(np.zeros(3), (8, 3, 3), 1.)
    states = grid.empty()
    pose = pose_at((.5, 1.5, 1.5))
    pose[:3, :3] = [[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]
    fuse_depth(states, grid.origin, 1., np.array([[3.]]), np.eye(3), pose, surface_band=.1)
    np.testing.assert_array_equal(states[:, 1, 1], [FREE, FREE, FREE, OCCUPIED, UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN])


def test_finite_far_depth_is_range_limited_without_fake_surface():
    grid = ray_grid()
    states = grid.empty()
    stats = fuse_depth(states, grid.origin, 1., np.array([[100.]]), np.eye(3), pose_at(), max_depth=3.2)
    assert stats['range_clipped_rays'] == 1
    assert np.any(states == FREE) and not np.any(states == OCCUPIED)
    assert np.all(states[:, :, 4:] == UNKNOWN)


def test_surface_band_crossing_range_limit_is_not_mislabelled_free():
    grid = ProxyGrid(np.array([-1.5, -1.5, 0.]), (3, 3, 12), 1.)
    states = grid.empty()
    fuse_depth(states, grid.origin, 1., np.array([[8.02]]), np.eye(3), pose_at(), max_depth=8., surface_band=.05)
    assert states[1, 1, 7] == FREE and states[1, 1, 8] == OCCUPIED
    assert states[1, 1, 9] == UNKNOWN


def test_diagonal_planar_z_depth_converts_to_metric_surface_range():
    grid = ProxyGrid(np.zeros(3), (6, 3, 6), 1.)
    states = grid.empty()
    pose = pose_at((.5, 1.5, .5))
    K = np.eye(3)
    K[0, 2] = -1.  # Pixel zero ray is (1,0,1), endpoint (3.5,1.5,3.5).
    fuse_depth(states, grid.origin, 1., np.array([[3.]]), K, pose, surface_band=.1)
    assert states[3, 1, 3] == OCCUPIED and states[2, 1, 2] == FREE
    assert states[4, 1, 4] == UNKNOWN


def test_grid_bound_and_rigid_pose_guards():
    with pytest.raises(ValueError, match='cell limit'):
        ProxyGrid.from_bounds([[0., 0., 0.], [10., 10., 10.]], .01, max_cells=100)
    grid = ray_grid()
    pose = pose_at()
    pose[0, 0] = 2.
    with pytest.raises(ValueError, match='rigid'):
        fuse_depth(grid.empty(), grid.origin, 1., np.ones((1, 1)), np.eye(3), pose)


def test_frozen_asset_is_deterministic_keeps_unknown_and_never_overwrites(tmp_path):
    from activebench.collision import FrozenVoxelCollider
    grid = ray_grid()
    first, second = grid.empty(), grid.empty()
    for target in (first, second):
        fuse_depth(target, grid.origin, 1., np.array([[3.]]), np.eye(3), pose_at(), surface_band=.1)
    np.testing.assert_array_equal(first, second)
    source = dict(scene_files={'/source/stage': 'frozen-hash'}, clean_static_gt=True)
    recipe = dict(unknown_blocked=True, starting_bubble_override=False)
    sha = save_proxy_new(tmp_path/'first.npz', first, grid, source=source, proxyrecipe=recipe)
    other = save_proxy_new(tmp_path/'second.npz', second, grid, source=source, proxyrecipe=recipe)
    assert sha == other
    collider = FrozenVoxelCollider.load(tmp_path/'first.npz', sha, body_radius=.15)
    assert np.any(collider.states == UNKNOWN)
    assert not collider.clearpose([0., 0., 5.5])  # Unknown remains blocked.
    with np.load(tmp_path/'first.npz', allow_pickle=False) as archive:
        assert json.loads(archive['source'].item()) == source
    with pytest.raises(FileExistsError):
        save_proxy_new(tmp_path/'first.npz', first, grid, source=source, proxyrecipe=recipe)


@pytest.fixture
def cli():
    path = Path(__file__).resolve().parents[2]/'src/activebench/collision_builder.py'
    spec = importlib.util.spec_from_file_location('collision_proxy_cli_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_rejects_existing_output_before_simulator_construction(cli, tmp_path, monkeypatch):
    target = tmp_path/'existing.npz'
    target.write_bytes(b'preserved previous failed or successful evidence')
    monkeypatch.setattr(cli, 'DynamicSceneSim', lambda _: pytest.fail('simulator construction forbidden'))
    with pytest.raises(SystemExit) as error:
        cli.main(['--config', str(tmp_path/'not-needed.yaml'), '--out', str(target)])
    assert error.value.code == 2
    assert target.read_bytes() == b'preserved previous failed or successful evidence'


def test_seeded_navmesh_only_arranges_origins_and_keeps_exact_start(cli):
    class Floor:
        def set_navigation_anchor(self, start):
            pass
        def snap_navigable(self, point):
            return np.array([point[0], 0., point[2]])
    start = np.array([.1234567890123, 1.6, 1.])
    kwargs = dict(spacing=1.5, heights=[.5, 1.5, 2.5], seed=0, max_origins=100)
    a, recipe = cli.scan_origins(Floor(), np.array([[0., 0., 0.], [4., 3., 4.]]), start, **kwargs)
    b, _ = cli.scan_origins(Floor(), np.array([[0., 0., 0.], [4., 3., 4.]]), start, **kwargs)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a[0], start)
    assert 1.6 in recipe['relative_heights_m']


def test_invalid_origin_probe_is_unknown_not_qualified_free(cli):
    class MissingDepth:
        def render_clean(self, pose):
            return dict(depth=np.full((4, 4), np.inf))
    qualified, receipt = cli.origin_qualification(MissingDepth(), np.zeros(3), .2)
    assert not qualified and 'not_established' in receipt['reason']


def test_gs_expected_depth_is_rejected_before_a_formal_proxy_run(cli, tmp_path, monkeypatch):
    import yaml
    config = tmp_path/'gs.yaml'
    config.write_text(yaml.safe_dump(dict(habitat=dict(scene_path=str(tmp_path/'scene.gs.ply')))))
    monkeypatch.setattr(cli, 'DynamicSceneSim', lambda _: pytest.fail('unqualified GS geometry must not launch'))
    with pytest.raises(SystemExit) as error:
        cli.main(['--config', str(config), '--out', str(tmp_path/'forbidden.npz')])
    assert error.value.code == 2 and not (tmp_path/'forbidden.npz').exists()


def test_gs_stage_identity_refuses_an_unapplied_scale(cli):
    from types import SimpleNamespace
    template = SimpleNamespace(orient_up=[0.,1.,0.], orient_front=[0.,0.,-1.], origin=[0.,0.,0.],
                               scale=[2.,2.,2.], units_to_meters=1.)
    native = SimpleNamespace(get_stage_initialization_template=lambda:template,
        get_active_scene_graph=lambda:SimpleNamespace(get_root_node=lambda:SimpleNamespace(transformation=np.eye(4))))
    with pytest.raises(ValueError, match='identity-aligned'):
        cli.gs_stage_identity(SimpleNamespace(env=SimpleNamespace(sim=native)))


def test_gs_cache_reuses_occupied_only_and_discards_all_old_free(cli, tmp_path):
    from activebench.gs_collision_proxy import RECIPE
    grid = ProxyGrid(np.zeros(3), (3,3,3), .05)
    old = np.full(grid.shape, FREE, np.uint8)
    old[1,1,1] = OCCUPIED
    source = dict(scene_files={'/frozen/stage':'hash'}, scene_path='/frozen/stage', stage_geometry_identity={})
    geometry = dict(recipe=RECIPE, peak_alpha_min=.10, iso_alpha=.05, new_occupied=1,
        cell_test='closed_box_quadratic_minimum_27_active_sets_conservative_numeric_boundary')
    recipe = dict(geometry_model=RECIPE, geometry=geometry,
        occupied='closed voxel box intersects a Gaussian ellipsoid; no rendered-depth surface evidence',
        qualified_for_runtime=False)
    path = tmp_path/'old-visibility.npz'
    sha = save_proxy_new(path, old, grid, source=source, proxyrecipe=recipe)
    states = grid.empty()
    receipt = cli.cached_gs_occupied(path, sha, states, grid, source)
    assert states[1,1,1] == OCCUPIED and np.count_nonzero(states == FREE) == 0
    assert np.count_nonzero(states == UNKNOWN) == 26
    assert receipt['preparation'] == 'hash_verified_frozen_occupied_cache'
    assert source['geometry_cache']['sha256'] == sha
    unchanged = grid.empty()
    with pytest.raises(ValueError, match='hash mismatch'):
        cli.cached_gs_occupied(path, '0'*64, unchanged, grid, source)
    assert not unchanged.any()


@pytest.mark.parametrize('max_views,exitcode', [(None, 0), (1, 2), (18, 3)])
def test_cli_cpu_fake_scene_preserves_gate_failures_and_debug_assets(cli, tmp_path, monkeypatch, max_views, exitcode):
    import yaml
    class CleanSimulator:
        closed = False
        def __init__(self, scene):
            assert scene.distractors == [] and scene.humans == []
        def scene_aabb(self):
            return np.array([[-2., -2., -2.], [2., 2., 2.]])
        def start_pose(self):
            return cli.CameraPose.from_xyz_yaw_pitch([0., 0., 0.])
        def set_navigation_anchor(self, start):
            pass
        def snap_navigable(self, point):
            return np.array([point[0], -1., point[2]])
        def render_clean(self, pose):
            return dict(depth=np.full((12, 16), 1.5))
        def close(self):
            CleanSimulator.closed = True
    scene = tmp_path/'clean.glb'
    scene.write_bytes(b'CPU fixture, not a rendered-scene qualification')
    config = tmp_path/'config.yaml'
    config.write_text(yaml.safe_dump(dict(habitat=dict(scene_path=str(scene)), start_pose=[0., 0., 0., 0., 0.])))
    monkeypatch.setattr(cli, 'DynamicSceneSim', CleanSimulator)
    monkeypatch.setattr(cli, 'runtime_identity', lambda: dict(scope='CPU synthetic contract only'))
    target = tmp_path/'proxy.npz'
    args = ['--config', str(config), '--out', str(target), '--width', '16', '--height', '12',
            '--voxel-size', '.25', '--scan-spacing', '1000', '--body-radius', '.24', '--contact-margin', '.02']
    if max_views is not None:
        args += ['--max-views', str(max_views)]
    if exitcode:
        with pytest.raises(SystemExit) as error:
            cli.main(args)
        assert error.value.code == exitcode
    else:
        cli.main(args)
    assert CleanSimulator.closed and target.exists()
    receipt = json.loads(target.with_suffix('.receipt.json').read_text())
    assert receipt['source']['scene_files'] == {str(scene): cli.file_sha256(scene)}
    assert receipt['qualified_for_runtime'] == (exitcode == 0)
    assert receipt['proxyrecipe']['body_radius_m'] == .24
    assert receipt['proxyrecipe']['contact_margin_m'] == .02
    if max_views is not None:
        assert receipt['proxyrecipe']['rendered_views'] <= max_views
        assert receipt['proxyrecipe']['debug_only']
    if exitcode == 2:
        assert receipt['coverage']['free'] == receipt['coverage']['occupied'] == 0
        assert not receipt['start_sphere_clear']
