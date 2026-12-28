"""Build a clean GT-depth collision proxy in the matching Habitat environment.

Operational asset preparation only. Frozen geometry/scan priors must never be
provided to a reconstruction method. Unknown cells are never invented free.
"""
import argparse
from dataclasses import replace
import importlib
import importlib.metadata
import json
import math
from pathlib import Path
import sys
import time


import numpy as np

from activebench.configuration import file_digest as file_sha256
from activebench.common.camera import CameraIntrinsics, CameraPose
from activebench.convention import pose_to_c2w_cv
from activebench.episode import EpisodeSpec
from activebench.sim import DynamicSceneConfig, DynamicSceneSim
from activebench.configuration import input_file_hashes, load_yaml


def __getattr__(name):
    if name in {'ProxyGrid','coverage','fuse_depth','save_proxy_new'}:
        from activebench import collision_proxy
        return getattr(collision_proxy,name)
    raise AttributeError(name)


def scan_origins(sim, bounds, start, *, spacing, heights, seed, max_origins, snap_tolerance=.2):
    """Seeded lattice on the start island; navmesh only positions cameras."""
    sim.set_navigation_anchor(start)
    floor = sim.snap_navigable(start)
    if floor is None:
        raise ValueError('frozen scan recipe requires an existing start-island navmesh')
    relative_heights = sorted(set([float(value) for value in heights]+[float(start[1]-floor[1])]))
    phase = np.random.default_rng(seed).uniform(0., spacing, size=2)
    xs = np.arange(math.floor(bounds[0, 0]/spacing)*spacing+phase[0], bounds[1, 0]+1e-9, spacing)
    zs = np.arange(math.floor(bounds[0, 2]/spacing)*spacing+phase[1], bounds[1, 2]+1e-9, spacing)
    origins = [np.array(start, dtype=np.float64)]  # Always scan the exact actual start first.
    seen = {tuple(np.round(start, 12))}
    for x in xs:
        for z in zs:
            requested = np.array([x, floor[1], z])
            point = sim.snap_navigable(requested)
            if point is None or np.linalg.norm(point[[0, 2]]-requested[[0, 2]]) > snap_tolerance:
                continue
            for height in relative_heights:
                candidate = point+np.array([0., height, 0.])
                key = tuple(np.round(candidate, 12))
                if key in seen or np.any(candidate < bounds[0]) or np.any(candidate > bounds[1]):
                    continue
                seen.add(key)
                origins.append(candidate)
                if len(origins) > max_origins:
                    raise ValueError('scan origins exceed explicit max-origins; choose a new declared recipe')
    return origins, dict(relative_heights_m=relative_heights, lattice_phase_xz_m=phase.tolist(),
                         start_floor=point_list(floor), snap_tolerance_m=snap_tolerance)


def point_list(value):
    return [float(x) for x in value]


# navmesh_floor_v1: a single-level navmesh varies by less than this in height.
FLOOR_LEVEL_TOLERANCE_M = .1


def navmesh_floor_height(pathfinder, samples=2000, seed=0):
    """Floor height of a single-level navmesh (navmesh_floor_v1); refuses multi-level navmeshes."""
    if not pathfinder.is_loaded:
        raise ValueError('floor closure requires a loaded navmesh')
    pathfinder.seed(seed)
    heights = np.array([float(pathfinder.get_random_navigable_point()[1]) for _ in range(samples)])
    if not np.isfinite(heights).all() or heights.max() - heights.min() > FLOOR_LEVEL_TOLERANCE_M:
        raise ValueError('floor closure requires a single-level navmesh (height range %.3f m)'
                         % float(np.ptp(heights)))
    return float(heights.min()), [float(heights.min()), float(heights.max())]


def close_below_floor(states, origin, voxel_size, floor_y):
    """Occupy every cell whose centre lies below ``floor_y``; returns the closed layer count.

    A glossy GS floor renders a mirrored room below it and its own Gaussians are too faint to
    occupy the floor, so rays carve free space through it. The navmesh marks the physical floor.
    """
    from activebench.collision_proxy import OCCUPIED
    layers = int(np.count_nonzero(origin[1] + (np.arange(states.shape[1]) + .5) * voxel_size < floor_y))
    states[:, :layers, :] = OCCUPIED
    return layers


def close_outside_box(states, origin, voxel_size, box):
    """workspace_box_v1: occupy every cell whose centre lies outside ``box``; returns the closed cell count.

    Rays then never carve free space behind a mirror wall (which renders a reflected room) or below a
    glossy floor, and the body cannot leave the declared workspace.
    """
    from activebench.collision_proxy import OCCUPIED
    box = np.asarray(box, dtype=np.float64)
    outside = [(origin[a] + (np.arange(states.shape[a]) + .5) * voxel_size < box[0, a]) |
               (origin[a] + (np.arange(states.shape[a]) + .5) * voxel_size > box[1, a]) for a in range(3)]
    mask = outside[0][:, None, None] | outside[1][None, :, None] | outside[2][None, None, :]
    states[mask] = OCCUPIED
    return int(np.count_nonzero(mask))


def frontier_origins(states, origin, voxel_size, start, previous, *, clearance, reach_m, spacing_m, max_new):
    """frontier_rescan_v1: new scan origins where the body can reach unscanned space.

    Body-feasible cells are FREE cells whose centre clears every non-FREE cell box by more than
    ``clearance`` (outside the grid counts as non-free); only the 26-connected component of the
    start is used, so no origin lies in space the vehicle cannot reach. Frontier cells are FREE
    cells 6-adjacent to UNKNOWN cells. Candidates are component cells within ``reach_m`` of a
    frontier through FREE space (26-connected steps, so never through a wall) and farther than
    ``spacing_m`` from every previous origin; per ``spacing_m`` lattice bin the most open cell is
    kept, nearest-to-frontier bins first, at most ``max_new``. Returns Y-up world positions.
    """
    from scipy import ndimage
    from activebench.collision_proxy import UNKNOWN, FREE
    states, origin, voxel = np.asarray(states), np.asarray(origin, float), float(voxel_size)
    free = states == FREE
    open_m = (ndimage.distance_transform_edt(np.pad(free, 1, constant_values=False))[1:-1, 1:-1, 1:-1]
              - math.sqrt(3) / 2) * voxel
    labels, _ = ndimage.label(open_m > clearance, structure=np.ones((3, 3, 3)))
    cells = np.argwhere(labels > 0)
    if not len(cells):
        return np.empty((0, 3))
    start_cell = cells[np.argmin(np.linalg.norm(origin + (cells + .5) * voxel - np.asarray(start, float), axis=1))]
    if np.linalg.norm(origin + (start_cell + .5) * voxel - np.asarray(start, float)) > .5:
        return np.empty((0, 3))
    component = labels == labels[tuple(start_cell)]
    frontier = free & ndimage.binary_dilation(states == UNKNOWN, structure=ndimage.generate_binary_structure(3, 1))
    # Free-space distance (in 26-connected steps) from the frontier, up to reach_m.
    steps = np.full(states.shape, np.iinfo(np.uint16).max, np.uint16)
    steps[frontier] = 0
    reached = frontier
    for step in range(1, max(1, int(round(reach_m / voxel))) + 1):
        grown = ndimage.binary_dilation(reached, structure=np.ones((3, 3, 3), bool)) & free
        added = grown & ~reached
        if not added.any():
            break
        steps[added] = step
        reached = grown
    candidates = np.argwhere(component & reached)
    if not len(candidates):
        return np.empty((0, 3))
    centres = origin + (candidates + .5) * voxel
    previous = np.asarray(previous, float).reshape(-1, 3)
    if len(previous):
        from scipy.spatial import cKDTree
        keep = cKDTree(previous).query(centres)[0] > spacing_m
        candidates, centres = candidates[keep], centres[keep]
    bins = {}
    for cell, centre in zip(candidates, centres):
        key = tuple(np.floor(centre / spacing_m).astype(int))
        score = (open_m[tuple(cell)], -int(steps[tuple(cell)]))
        if key not in bins or score > bins[key][0]:
            bins[key] = (score, centre, int(steps[tuple(cell)]))
    chosen = sorted(bins.items(), key=lambda item: (item[1][2], item[0]))
    picked = []
    for _, (_, centre, _) in chosen:  # bins are spacing apart only on average: thin them exactly
        if all(np.linalg.norm(centre - other) > spacing_m for other in picked):
            picked.append(centre)
        if len(picked) >= max_new:
            break
    return np.asarray(picked).reshape(-1, 3)


QUALIFICATION_POLICIES = ('six_axis_v1', 'six_axis_open_v2')
AXES = [(0., 0.), (math.pi/2, 0.), (math.pi, 0.), (3*math.pi/2, 0.), (0., math.pi/2), (0., -math.pi/2)]
DOWN_AXIS = 5  # pitch -pi/2 looks at the floor below the origin


def origin_qualification(sim, xyz, clearance, render=None, policy='six_axis_v1'):
    """Necessary six-direction clean depth check, not an inside-mesh oracle.

    six_axis_v1: every central 2x2 ray must report a finite positive surface
    farther than the clearance threshold; missing depth never qualifies an origin.
    six_axis_open_v2: an axis with no surface within range (an open, unclosed side
    of the scene) does not disqualify; the floor below must still be a finite
    surface, and every axis that does hit a surface must clear the threshold.
    Missing depth still carves no free space when fused (invalid depth: no
    update), so space beyond an open side stays unknown and blocked.
    Qualifying views are not themselves fused; the normal panorama is shared
    by every origin, including the start. No special starting bubble is added.
    """
    if policy not in QUALIFICATION_POLICIES:
        raise ValueError('unknown origin qualification policy')
    distances, open_axes = [], []
    render = sim.render_clean if render is None else render
    for index, (yaw, pitch) in enumerate(AXES):
        depth = np.asarray(render(CameraPose.from_xyz_yaw_pitch(xyz, yaw, pitch))['depth'])
        h, w = depth.shape
        center = depth[h//2-1:h//2+1, w//2-1:w//2+1]
        hit = center.shape == (2, 2) and np.isfinite(center).all() and (center > 0).all()
        if policy == 'six_axis_open_v2' and center.shape == (2, 2) and not hit and index != DOWN_AXIS \
                and not (np.isfinite(center) & (center > 0)).any():
            open_axes.append(index)  # no surface along this axis within range
            distances.append(None)
            continue
        if not hit or not (center > clearance).all():
            record = dict(reason='six_axis_depth_clearance_not_established', checked_axis_min_depths_m=distances)
            if policy != 'six_axis_v1':  # v1 receipts keep their historical keys
                finite = center[np.isfinite(center)] if center.size else center
                record.update(failed_axis=index, failed_axis_min_depth_m=float(finite.min()) if finite.size else None)
            return False, record
        distances.append(float(center.min()))
    result = dict(reason='six_axis_depth_necessary_clearance_pass', axis_min_depths_m=distances,
                  limitation='depth checks do not prove watertight geometry or global inside/outside classification')
    if policy != 'six_axis_v1':
        result['open_axes'] = open_axes
    return True, result


def runtime_identity():
    files = {}
    for name in ('habitat_sim', 'habitat_sim._ext.habitat_sim_bindings', 'magnum',
                 'activebench.collision_proxy', 'activebench.collision', 'activebench.sim',
                 'activebench.common.habitat_env', 'activebench.common.camera', 'activebench.convention',
                 'activebench.configuration', 'activebench.gs_collision_proxy', 'numba._dispatcher'):
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve()
        files[name] = dict(path=str(path), sha256=file_sha256(path))
    packages = {}
    for name in ('numpy', 'numba', 'scipy', 'habitat-sim', 'habitat-gs'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return dict(python_executable=str(Path(sys.executable).absolute()), python_version=sys.version,
                packages=packages, modules=files, script_sha256=file_sha256(__file__))


def gs_stage_identity(sim):
    """Only qualified identity-aligned static GS stages are supported in v1."""
    template = sim.env.sim.get_stage_initialization_template()
    identity = {name: list(getattr(template, name)) for name in
                ('orient_up', 'orient_front', 'origin', 'scale')}
    identity['units_to_meters'] = float(template.units_to_meters)
    root = np.asarray(sim.env.sim.get_active_scene_graph().get_root_node().transformation, dtype=float)
    identity['scene_root_transform'] = root.tolist()
    expected = dict(orient_up=[0., 1., 0.], orient_front=[0., 0., -1.],
                    origin=[0., 0., 0.], scale=[1., 1., 1.])
    if (any(not np.array_equal(identity[key], value) for key, value in expected.items())
            or identity['units_to_meters'] != 1. or not np.array_equal(root, np.eye(4))):
        raise ValueError('GS collision v1 requires a verified identity-aligned metre stage')
    return identity


def cached_gs_occupied(path, checksum, states, grid, source):
    """Reuse only frozen ellipsoid occupancy, never a previous visibility field."""
    from activebench.collision import FrozenVoxelCollider, UNKNOWN, OCCUPIED
    cached = FrozenVoxelCollider.load(path, checksum)
    recipe = cached.metadata['proxyrecipe']
    geometry = recipe.get('geometry', {})
    if (recipe.get('geometry_model') != 'gs_ellipsoid_union_v1' or
            geometry.get('recipe') != 'gs_ellipsoid_union_v1' or
            geometry.get('peak_alpha_min') != .10 or geometry.get('iso_alpha') != .05 or
            geometry.get('cell_test') != 'closed_box_quadratic_minimum_27_active_sets_conservative_numeric_boundary' or
            recipe.get('occupied') != 'closed voxel box intersects a Gaussian ellipsoid; no rendered-depth surface evidence' or
            cached.metadata['source'].get('scene_files') != source['scene_files'] or
            cached.metadata['source'].get('scene_path') != source['scene_path'] or
            cached.metadata['source'].get('stage_geometry_identity') != source['stage_geometry_identity'] or
            cached.states.shape != states.shape or cached.voxel_size != grid.voxel_size or
            not np.array_equal(cached.origin, grid.origin)):
        raise ValueError('geometry cache differs from the fixed GS occupied model or stage')
    mask = cached.states == OCCUPIED
    if int(mask.sum()) != geometry.get('new_occupied'):
        raise ValueError('geometry cache occupied count differs from its frozen geometry receipt')
    states[:] = np.where(mask, OCCUPIED, UNKNOWN)
    source['geometry_cache'] = dict(path=str(Path(path).absolute()), sha256=checksum,
        reuse_scope='occupied cells only; all previous free cells discarded to unknown',
        original_producer=cached.metadata['source'])
    return dict(geometry, preparation='hash_verified_frozen_occupied_cache')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='NEW .npz; existing assets are never overwritten')
    parser.add_argument('--body-radius', type=float, default=.15)
    parser.add_argument('--contact-margin', type=float, default=.005)
    parser.add_argument('--voxel-size', type=float, default=.05)
    parser.add_argument('--width', type=int, default=320)
    parser.add_argument('--height', type=int, default=240)
    parser.add_argument('--hfov', type=float, default=90.)
    parser.add_argument('--max-depth', type=float, default=8.)
    parser.add_argument('--surface-band', type=float, default=.05)
    parser.add_argument('--scan-spacing', '--origin-spacing', dest='origin_spacing', type=float, default=1.5)
    parser.add_argument('--max-views', type=int, help='Debug only: cap ALL render calls, including qualification probes; never runtime-qualified')
    parser.add_argument('--heights', nargs='+', type=float, default=[.5, 1.5, 2.5])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-cells', type=int, default=256_000_000)
    parser.add_argument('--max-origins', type=int, default=2048)
    parser.add_argument('--ray-stride', type=int, default=1)
    parser.add_argument('--geometry-model', choices=('clean_depth_rayfusion_v1', 'gs_ellipsoid_union_v1'),
                        default='clean_depth_rayfusion_v1')
    parser.add_argument('--origin-qualification', choices=QUALIFICATION_POLICIES, default='six_axis_v1',
                        help='six_axis_open_v2: an axis seeing no surface (open scene side) does not disqualify an origin')
    parser.add_argument('--geometry-cache', type=Path, help='Frozen GS occupancy source; previous free cells are discarded')
    parser.add_argument('--geometry-cache-sha256', help='Exact SHA256 of the explicit GS occupancy source')
    parser.add_argument('--frontier-rounds', type=int, default=0,
                        help='frontier_rescan_v1: after the navmesh lattice, up to this many rounds of scans from '
                             'body-reachable free space next to unknown space (0: historical recipe)')
    parser.add_argument('--frontier-reach', type=float, default=1., help='frontier_rescan_v1: origin-to-frontier distance (m)')
    parser.add_argument('--frontier-spacing', type=float, default=.75, help='frontier_rescan_v1: minimum origin spacing (m)')
    parser.add_argument('--frontier-max-per-round', type=int, default=200)
    parser.add_argument('--floor-closure', choices=('none', 'navmesh_floor_v1'), default='none',
                        help='navmesh_floor_v1 (GS stages): cells below a single-level navmesh floor are occupied '
                             'before scanning (glossy floors render a mirrored room below them)')
    parser.add_argument('--workspace-closure', choices=('none', 'box_v1'), default='none',
                        help='box_v1 (GS stages): cells whose centre lies outside the proxy bounds are occupied '
                             'before scanning (mirror walls render reflected rooms; glossy floors a room below)')
    parser.add_argument('--bounds', choices=('scene_aabb', 'workspace_v1'), default='scene_aabb',
                        help='scene_aabb: historical (GS stages: navmesh bounds, y -0.5/+3.0 m). workspace_v1: '
                             'the per-scene workspace delivered to methods (GS: activebench.gs_workspace '
                             'gs_stage_workspace_v1; mesh stages: identical to scene_aabb)')
    args = parser.parse_args(argv)
    from activebench.collision_proxy import ProxyGrid, coverage, fuse_depth, save_proxy_new
    receipt_path = args.out.with_suffix('.receipt.json')
    if args.out.suffix != '.npz' or args.out.exists() or receipt_path.exists():
        parser.error('choose a NEW .npz and receipt destination; preserve all previous attempts')
    distances = [args.voxel_size, args.max_depth, args.surface_band, args.origin_spacing, args.body_radius, *args.heights]
    if (not np.isfinite(args.contact_margin) or args.contact_margin < 0 or not np.isfinite(distances).all() or min(distances) <= 0 or min(args.width, args.height) < 2
            or not 0 < args.hfov < 180 or args.max_cells < 1 or args.max_cells > 256_000_000
            or args.max_origins < 1 or args.ray_stride < 1 or not 0 <= args.seed < 2**32
            or args.frontier_rounds < 0 or not 0 < args.frontier_reach <= args.max_depth
            or args.frontier_spacing <= 0 or args.frontier_max_per_round < 1):
        parser.error('invalid positive bounded scan recipe')
    args.config = args.config.expanduser().resolve(strict=True)
    if args.max_views is not None and args.max_views < 1:
        parser.error('max-views must be positive when explicitly requested')
    spec = EpisodeSpec.from_yaml(args.config)
    gs_stage = str(spec.scene.habitat.scene_path).endswith('.gs.ply')
    if args.geometry_model == 'gs_ellipsoid_union_v1' and not gs_stage:
        parser.error('gs_ellipsoid_union_v1 requires a GS PLY stage')
    if (bool(args.geometry_cache) != bool(args.geometry_cache_sha256) or
            args.geometry_cache and args.geometry_model != 'gs_ellipsoid_union_v1'):
        parser.error('geometry cache and SHA256 must be selected together for gs_ellipsoid_union_v1')
    if gs_stage and args.geometry_model == 'clean_depth_rayfusion_v1' and args.max_views is None:
        parser.error('GS expected depth is not a qualified collision surface; select gs_ellipsoid_union_v1')
    if args.floor_closure != 'none' and args.geometry_model != 'gs_ellipsoid_union_v1':
        parser.error('floor closure applies to the gs_ellipsoid_union_v1 surrogate only')
    if args.workspace_closure != 'none' and (args.geometry_model != 'gs_ellipsoid_union_v1' or args.bounds != 'workspace_v1'):
        parser.error('workspace closure applies to the gs_ellipsoid_union_v1 surrogate on workspace_v1 bounds only')
    habitat = replace(spec.scene.habitat, width=args.width, height=args.height, hfov=args.hfov)
    clean_scene = DynamicSceneConfig(habitat=habitat, distractors=[], humans=[], trajectory_seed=args.seed)
    clean_payload = load_yaml(args.config)
    clean_payload['distractors'], clean_payload['humans'] = [], []
    source = dict(config_path=str(args.config), config_sha256=file_sha256(args.config),
        scene_path=str(Path(habitat.scene_path).resolve()), scene_sha256=file_sha256(habitat.scene_path),
        clean_static_gt=True, dynamic_actors_removed=True, runtime=runtime_identity())
    source['collision_geometry_truth'] = 'gs_surrogate_not_mesh_gt' if gs_stage else 'mesh_depth_voxel_approximation'
    source['scene_files'] = input_file_hashes(clean_payload)
    for key, path in [('scene_dataset_config', Path(habitat.scene_dataset_config_file or 'default')),
                      ('navmesh', Path(habitat.scene_path).with_name(Path(habitat.scene_path).name.removesuffix('.gs.ply')+'.navmesh')
                       if str(habitat.scene_path).endswith('.gs.ply') else Path(habitat.scene_path).with_suffix('.navmesh'))]:
        if path.is_file():
            source[key] = dict(path=str(path.resolve()), sha256=file_sha256(path))
    started = time.monotonic()
    sim = DynamicSceneSim(clean_scene)
    try:
        bounds_receipt = dict(rule='scene_aabb')
        if args.bounds == 'workspace_v1':
            bounds, bounds_receipt = sim.workspace_aabb()
        else:
            bounds = sim.scene_aabb()
        start = spec.resolved_start_pose(sim.start_pose())
        grid = ProxyGrid.from_bounds(bounds, args.voxel_size, max_cells=args.max_cells)
        states = grid.empty()
        geometry_counts = None
        geometry_start_clear = True
        if args.geometry_model == 'gs_ellipsoid_union_v1':
            from activebench.gs_collision_proxy import voxelize_gs_ply, fuse_free_visibility, VISIBILITY_CELL_CONTRACT
            from activebench.collision import FrozenVoxelCollider, UNKNOWN, FREE
            source['stage_geometry_identity'] = gs_stage_identity(sim)
            geometry_counts = (cached_gs_occupied(args.geometry_cache, args.geometry_cache_sha256, states, grid, source)
                if args.geometry_cache else voxelize_gs_ply(habitat.scene_path, states, grid.origin, grid.voxel_size))
            floor_closure = None
            if args.floor_closure == 'navmesh_floor_v1':
                floor_y, levels = navmesh_floor_height(sim.env.sim.pathfinder, seed=args.seed)
                floor_closure = dict(policy='navmesh_floor_v1', floor_y=floor_y, navmesh_height_range=levels,
                    closed_layers=close_below_floor(states, grid.origin, grid.voxel_size, floor_y),
                    reason='glossy GS floor: rendered depth sees a mirrored room below it')
            workspace_closure = None
            if args.workspace_closure == 'box_v1':
                workspace_closure = dict(policy='workspace_box_v1', box=np.asarray(bounds, dtype=float).tolist(),
                    box_rule=bounds_receipt.get('rule'),
                    closed_cells=close_outside_box(states, grid.origin, grid.voxel_size, bounds),
                    reason='cells outside the declared workspace are occupied before scanning: mirror walls '
                           'render reflected rooms and glossy floors a room below')
            # This separate early gate tests occupied geometry only. The actual
            # asset remains UNKNOWN until scan rays provide visibility evidence.
            occupied_only = FrozenVoxelCollider(np.where(states == UNKNOWN, FREE, states).astype(np.uint8),
                grid.origin, grid.voxel_size, body_radius=args.body_radius, margin=args.contact_margin)
            geometry_start_clear = occupied_only.clearpose(start.position)
            print(json.dumps(dict(event='gs_collision_geometry', start_clear=geometry_start_clear,
                                  counts=geometry_counts)), flush=True)
        origins, arrangement = scan_origins(sim, bounds, start.position, spacing=args.origin_spacing,
            heights=args.heights, seed=args.seed, max_origins=args.max_origins)
        K = CameraIntrinsics.from_hfov(args.width, args.height, args.hfov).as_matrix()
        recipe = dict(schema='activebench_clean_gt_depth_rayfusion_v1', world_axes='Habitat Y-up, xyz array axes',
            depth='planar camera Z converted to metric world ray distance', max_depth_metric='euclidean_ray_range',
            max_depth_m=args.max_depth, surface_band_halfwidth_m=args.surface_band, voxel_size_m=args.voxel_size,
            ray_stride=args.ray_stride, render_wh=[args.width, args.height], hfov_deg=args.hfov, K=K.tolist(),
            source_aabb_yup=bounds.tolist(), source_aabb_rule=bounds_receipt, grid_origin_yup=grid.origin.tolist(), grid_shape=list(grid.shape),
            body_radius_m=args.body_radius, contact_margin_m=args.contact_margin, unknown_blocked=True, origin_spacing_m=args.origin_spacing,
            max_cells=args.max_cells, max_origins=args.max_origins, seed=args.seed, **arrangement,
            yaws_rad=[0., math.pi/2, math.pi, 3*math.pi/2], pitches_rad=[-math.pi/3, 0., math.pi/3],
            actual_start_pose=start.as_list(), navmesh_use='scan placement only; no occupancy inferred',
            occupied_precedence=True, invalid_depth='no update', behind_surface='unknown unless independently observed',
            outside_proxy='unknown', starting_bubble_override=False, scan_records=[],
            debug_max_views=args.max_views, origin_qualification='six-axis depth necessary-clearance heuristic; not guaranteed inside/outside')
        if args.origin_qualification != 'six_axis_v1':  # historical recipes keep their exact keys
            recipe['origin_qualification_policy'] = args.origin_qualification
        recipe.update(geometry_model=args.geometry_model, report_group='gs_surrogate' if gs_stage else 'mesh',
                      occupied_geometry_start_clear=bool(geometry_start_clear))
        if args.geometry_model == 'gs_ellipsoid_union_v1':
            recipe.update(schema='gs_ellipsoid_union_v1', geometry=geometry_counts,
                peak_alpha_min=.10, iso_alpha=.05, overlap='union; no alpha accumulation',
                visibility_cell_contract=VISIBILITY_CELL_CONTRACT,
                occupied='closed voxel box intersects a Gaussian ellipsoid; no rendered-depth surface evidence',
                visibility='positive finite expected-depth ray range cap; stop before first occupied voxel',
                visibility_shrink_m=0., free_space_truth='renderer-bounded proxy visibility, not verified physical free space')
            if floor_closure is not None:  # historical recipes keep their exact keys
                recipe['floor_closure'] = floor_closure
            if workspace_closure is not None:
                recipe['workspace_closure'] = workspace_closure
        totals = {}
        rendered_views = 0
        class DebugBudgetReached(Exception):
            pass
        def render(pose):
            nonlocal rendered_views
            if args.max_views is not None and rendered_views >= args.max_views:
                raise DebugBudgetReached()
            rendered_views += 1
            return sim.render_clean(pose)
        truncated = False
        def scan(origin, stage=None):
            tag = {} if stage is None else dict(stage=stage)  # historical records keep their exact keys
            if args.geometry_model == 'gs_ellipsoid_union_v1':
                # Scan placement does not clear a bubble or originate a ray
                # inside the surrogate's occupied body.
                if not occupied_only.clearpose(origin):
                    recipe['scan_records'].append(dict(origin_yup=point_list(origin), qualified=False,
                        reason='origin_sphere_intersects_surrogate', **tag))
                    return
            qualified, qualification = origin_qualification(sim, origin, args.body_radius+args.contact_margin+args.surface_band, render,
                                                            policy=args.origin_qualification)
            recipe['scan_records'].append(dict(origin_yup=point_list(origin), qualified=qualified, **qualification, **tag))
            if not qualified:
                return
            for yaw in recipe['yaws_rad']:
                for pitch in recipe['pitches_rad']:
                    pose = CameraPose.from_xyz_yaw_pitch(origin, yaw, pitch)
                    depth = render(pose)['depth']
                    fuser = fuse_free_visibility if args.geometry_model == 'gs_ellipsoid_union_v1' else fuse_depth
                    stats = fuser(states, grid.origin, grid.voxel_size, depth, K, pose_to_c2w_cv(pose),
                        max_depth=args.max_depth, surface_band=0. if args.geometry_model == 'gs_ellipsoid_union_v1' else args.surface_band,
                        ray_stride=args.ray_stride)
                    for name, value in stats.items():
                        if isinstance(value, (int, float)):
                            totals[name] = totals.get(name, 0)+value
                        elif name not in totals:
                            totals[name] = value
                        elif totals[name] != value:
                            raise ValueError('visibility contract changed during proxy preparation')
        try:
            for index, origin in enumerate(origins if geometry_start_clear else []):
                scan(origin)
                if index % 25 == 0:
                    print(json.dumps(dict(event='collision_proxy_progress', origins_completed=index+1,
                                          origins_total=len(origins))), flush=True)
            if args.frontier_rounds and geometry_start_clear:
                # The navmesh places lattice origins only on its own islands; a room the navmesh
                # misses (a half-open door) stays unknown. Scan again from wherever the body can
                # already reach next to unknown space. Rays still stop at occupied cells.
                rescan = dict(policy='frontier_rescan_v1', rounds_requested=args.frontier_rounds,
                              reach_m=args.frontier_reach, spacing_m=args.frontier_spacing,
                              max_per_round=args.frontier_max_per_round,
                              clearance_m=args.body_radius+args.contact_margin, origins_per_round=[])
                recipe['frontier_rescan'] = rescan
                attempted = [np.asarray(record['origin_yup']) for record in recipe['scan_records']]
                for round_index in range(args.frontier_rounds):
                    new = frontier_origins(states, grid.origin, grid.voxel_size, start.position, attempted,
                        clearance=rescan['clearance_m'], reach_m=args.frontier_reach,
                        spacing_m=args.frontier_spacing, max_new=args.frontier_max_per_round)
                    rescan['origins_per_round'].append(len(new))
                    if not len(new):
                        break
                    if len(recipe['scan_records'])+len(new) > args.max_origins:
                        raise ValueError('scan origins exceed explicit max-origins; choose a new declared recipe')
                    for origin in new:
                        scan(origin, stage='frontier_%d' % (round_index+1))
                        attempted.append(origin)
                    print(json.dumps(dict(event='collision_proxy_frontier_round', round=round_index+1, origins=len(new),
                                          coverage=coverage(states))), flush=True)
        except DebugBudgetReached:
            truncated = True
        recipe.update(scan_complete=not truncated and bool(geometry_start_clear), debug_only=args.max_views is not None,
                      rendered_views=rendered_views)
        counts = coverage(states)
        from activebench.collision import FrozenVoxelCollider
        clear = bool(FrozenVoxelCollider(states, grid.origin, grid.voxel_size, body_radius=args.body_radius, margin=args.contact_margin).clearpose(start.position))
        qualified_for_runtime = clear and not truncated and args.max_views is None and (not gs_stage or args.geometry_model == 'gs_ellipsoid_union_v1')
        recipe['qualified_for_runtime'] = qualified_for_runtime
        sha = save_proxy_new(args.out, states, grid, source=source, proxyrecipe=recipe)
        collider = FrozenVoxelCollider.load(args.out, sha, body_radius=args.body_radius, margin=args.contact_margin)
        if bool(collider.clearpose(start.position)) != clear:
            raise ValueError('frozen collider start gate differs after load')
        receipt = dict(schema='activebench_collision_proxy_preparation_receipt_v1', path=str(args.out.absolute()),
            sha256=sha, source=source, proxyrecipe=recipe, coverage=counts, fusion_counts=totals,
            qualified_origins=sum(record['qualified'] for record in recipe['scan_records']),
            start_sphere_clear=clear, start_gate='passed' if clear else 'failed_unknown_or_occupied',
            elapsed_s=time.monotonic()-started,
            status='qualified' if qualified_for_runtime else 'debug_only' if clear else 'failed_start_clearance',
            qualified_for_runtime=qualified_for_runtime,
            collider_start_sweep=collider.sweep(start.position, start.position),
            geometry_scope='GS-derived geometric surrogate; not mesh GT' if gs_stage else 'approximate clean mesh-depth voxel proxy, not exact mesh collision')
        with receipt_path.open('x') as handle:
            json.dump(receipt, handle, indent=2, allow_nan=False)
            handle.write('\n')
        print(json.dumps(dict(event='collision_proxy_saved', path=str(args.out), sha256=sha,
            start_sphere_clear=clear, coverage=counts, receipt=str(receipt_path))), flush=True)
        if not clear:
            raise SystemExit(2)
        if not qualified_for_runtime:
            raise SystemExit(3)
    finally:
        sim.close()


if __name__ == '__main__':
    main()
