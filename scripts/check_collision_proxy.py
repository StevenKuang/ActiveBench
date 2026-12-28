"""Fixed-view visual qualification of a frozen evaluator-only collision proxy."""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
from numba import njit
from activebench.gs_collision_proxy import _closed_point_occupied, _closed_span
from activebench.collision import FrozenVoxelCollider
from activebench.configuration import file_digest, input_file_hashes, load_yaml
from activebench.common.camera import CameraPose, CameraIntrinsics
from activebench.convention import pose_to_c2w_cv


@njit(cache=False)
def _unknown(states, origin, voxel, point):
    lx, hx = _closed_span((point[0]-origin[0])/voxel)
    ly, hy = _closed_span((point[1]-origin[1])/voxel)
    lz, hz = _closed_span((point[2]-origin[2])/voxel)
    for i in range(lx, hx+1):
        for j in range(ly, hy+1):
            for k in range(lz, hz+1):
                if (i < 0 or j < 0 or k < 0 or i >= states.shape[0] or
                        j >= states.shape[1] or k >= states.shape[2] or states[i,j,k] == 0):
                    return True
    return False


@njit(cache=False)
def _ray(states, origin, voxel, start, ray, maximum):
    """Closed-cell supercover first OCCUPIED and UNKNOWN; t is planar depth."""
    entry, exit = 0., maximum
    unknown = 0. if _unknown(states, origin, voxel, start) else np.nan
    for axis in range(3):
        low, high = origin[axis], origin[axis]+states.shape[axis]*voxel
        if abs(ray[axis]) < 1e-15:
            if start[axis] < low or start[axis] > high:
                return np.nan, unknown
        else:
            ta, tb = (low-start[axis])/ray[axis], (high-start[axis])/ray[axis]
            entry, exit = max(entry, min(ta, tb)), min(exit, max(ta, tb))
    if exit < entry:
        return np.nan, unknown
    point = start + ray*entry
    if _closed_point_occupied(states, origin, voxel, point[0], point[1], point[2]):
        return entry, unknown
    index = np.empty(3, dtype=np.int64)
    crossing, increment = np.empty(3), np.empty(3)
    direction = np.empty(3, dtype=np.int64)
    for axis in range(3):
        coordinate = (point[axis]-origin[axis])/voxel
        nearest = round(coordinate)
        cell = int(math.floor(coordinate))
        if ray[axis] < 0 and abs(coordinate-nearest) <= 1e-10:
            cell = int(nearest)-1
        index[axis] = min(states.shape[axis]-1, max(0, cell))
        direction[axis] = 1 if ray[axis] > 0 else -1
        if abs(ray[axis]) < 1e-15:
            crossing[axis], increment[axis] = np.inf, np.inf
        else:
            boundary = origin[axis]+(index[axis]+(1 if ray[axis]>0 else 0))*voxel
            crossing[axis] = (boundary-start[axis])/ray[axis]
            increment[axis] = voxel/abs(ray[axis])
    current = entry
    for _ in range(states.shape[0]+states.shape[1]+states.shape[2]+8):
        stop = min(crossing[0], crossing[1], crossing[2], exit)
        middle = start + ray*((current+stop)/2.)
        if np.isnan(unknown) and _unknown(states, origin, voxel, middle):
            unknown = current
        if _closed_point_occupied(states, origin, voxel, middle[0], middle[1], middle[2]):
            return current, unknown
        point = start + ray*stop
        if np.isnan(unknown) and _unknown(states, origin, voxel, point):
            unknown = stop
        if _closed_point_occupied(states, origin, voxel, point[0], point[1], point[2]):
            return stop, unknown
        if stop >= exit:
            break
        for axis in range(3):
            if crossing[axis] <= stop+1e-12:
                index[axis] += direction[axis]
                crossing[axis] += increment[axis]
        current = stop
    return np.nan, unknown


@njit(cache=False)
def _raster(states, origin, voxel, K, transform, width, height, stride, max_range):
    occupied = np.full(((height+stride-1)//stride, (width+stride-1)//stride), np.nan)
    unknown = occupied.copy()
    for v in range(0, height, stride):
        for u in range(0, width, stride):
            camera_ray = np.array([(u-K[0,2])/K[0,0], (v-K[1,2])/K[1,1], 1.])
            ray = np.empty(3)
            for axis in range(3):
                ray[axis] = (transform[axis,0]*camera_ray[0] +
                             transform[axis,1]*camera_ray[1] + transform[axis,2]*camera_ray[2])
            tmax = max_range/np.linalg.norm(camera_ray)
            hit, missing = _ray(states, origin, voxel, transform[:3,3], ray, tmax)
            occupied[v//stride,u//stride], unknown[v//stride,u//stride] = hit, missing
    return occupied, unknown


def raycast(collider, pose, K, width, height, *, stride=8, max_range=8.):
    if type(stride) is not int or stride <= 0 or not np.isfinite(max_range) or max_range <= 0:
        raise ValueError('invalid raycast stride/range')
    occupied, unknown = _raster(collider.states, collider.origin, collider.voxel_size,
        np.asarray(K, dtype=float), pose_to_c2w_cv(pose), width, height, stride, max_range)
    def upsample(data):
        return np.repeat(np.repeat(data, stride, axis=0), stride, axis=1)[:height,:width]
    return upsample(occupied), upsample(unknown)


def fixed_views(recipe):
    start = np.asarray(recipe['actual_start_pose'][:3], dtype=float)
    records = [(i, np.asarray(row['origin_yup'], dtype=float))
               for i, row in enumerate(recipe['scan_records'])
               if abs(float(row['origin_yup'][1])-start[1]) <= 1e-6]
    if len(records) < 2:
        raise ValueError('fixed six-view check requires at least two scan origins at start height')
    selected = [len(records)//3, (2*len(records))//3]
    views = [CameraPose.from_xyz_yaw_pitch(start, yaw, 0.) for yaw in (0., math.pi/2, math.pi, 3*math.pi/2)]
    indices = [-1]*4
    for index in selected:
        original_index, origin = records[index]
        delta = start-origin
        yaw = math.atan2(-float(delta[0]), -float(delta[2]))
        views.append(CameraPose.from_xyz_yaw_pitch(origin, yaw, 0.))
        indices.append(original_index)
    return views, indices


def verify_source(collider, config):
    source = collider.metadata['source']
    path = Path(config['habitat']['scene_path']).expanduser().resolve(strict=True)
    if (source.get('scene_path') != str(path) or source.get('scene_sha256') != file_digest(path)
            or source.get('clean_static_gt') is not True or source.get('dynamic_actors_removed') is not True):
        raise ValueError('proxy static clean scene identity mismatch')
    expected = input_file_hashes(dict(config, distractors=[], humans=[]))
    recorded = source.get('scene_files', {})
    if any(recorded.get(path) != sha for path, sha in expected.items()):
        raise ValueError('proxy static scene files mismatch')
    for path, sha in recorded.items():
        if file_digest(path) != sha:
            raise ValueError('proxy source asset changed')
    return expected


def _depth_rgb(depth, maximum):
    valid = np.isfinite(depth) & (depth >= 0)
    t = np.clip(np.nan_to_num(depth, nan=0)/maximum, 0, 1)
    rgb = np.stack([255*t, 255*(1-np.abs(2*t-1)), 255*(1-t)], axis=-1).astype(np.uint8)
    rgb[~valid] = 0
    return rgb


def save_outputs(out, collider, poses, indices, K, rgbs, real, occupied, unknown, probes, metadata):
    """Write new NPZ/PNG only; caller supplies measured arrays without selection."""
    from PIL import Image, ImageDraw
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    clear = np.asarray([collider.clearpose(p.position) for p in poses], dtype=bool)
    metadata = dict(metadata, schema='activebench_collision_fixed_visual_check_v1',
        fixed_view_scan_record_indices=indices, full_sphere_pose_clearance=clear.tolist(),
        clearance_policy='all poses retained, including failed clearance',
        occupied_rays='geometry only; unknown does not occlude occupied raycast',
        unknown_rays='first unknown or outside; runtime additionally blocks unknown and uses swept sphere',
        depth_units='metres, planar camera Z', raycast='closed-boundary supercover; strided rays nearest-neighbor upsampled',
        physical_truth_qualification='not automatically asserted by this visualization')
    metadata['six_axis_probes'] = probes
    np.savez_compressed(out/'validation.npz', poses=np.asarray([p.as_list() for p in poses]), K=K,
        real_depth=np.asarray(real), proxy_hit_depth=np.asarray(occupied),
        proxy_unknown_depth=np.asarray(unknown), pose_full_sphere_clear=clear,
        six_axis_directions=np.asarray(metadata['six_axis_directions']),
        six_axis_fraction=np.asarray([row['fraction'] for row in probes]),
        six_axis_contact_fraction=np.asarray([np.nan if row['contact_fraction'] is None else row['contact_fraction'] for row in probes]),
        six_axis_blocked=np.asarray([row['blocked'] for row in probes]),
        metadata=np.asarray(json.dumps(metadata, sort_keys=True, allow_nan=False)))
    max_range = metadata['max_range_m']
    footer = metadata['geometry_label']
    thumbnails = []
    for i, (rgb, actual, hit, missing) in enumerate(zip(rgbs, real, occupied, unknown)):
        h, w = actual.shape
        # In the final panel magenta is a ray whose first UNKNOWN precedes any
        # occupied geometry; yellow shows occupied geometry on original RGB.
        annotation = rgb.copy()
        geometry = np.isfinite(hit)
        unknown_first = np.isfinite(missing) & (~geometry | (missing < hit))
        annotation[geometry] = (annotation[geometry]*.45 + np.asarray([255,220,0])*.55).astype(np.uint8)
        annotation[unknown_first] = (rgb[unknown_first]*.4 + np.asarray([255,0,255])*.6).astype(np.uint8)
        panels = [rgb, _depth_rgb(actual, max_range), _depth_rgb(hit, max_range), annotation]
        canvas = Image.new('RGB', (4*w, h+90), 'white')
        draw = ImageDraw.Draw(canvas)
        titles = ['Clean RGB', 'Simulator depth (fixed metric color scale)', 'Proxy OCCUPIED depth (geometry only)', 'Yellow=geometry; magenta=UNKNOWN first']
        for column, panel in enumerate(panels):
            canvas.paste(Image.fromarray(np.asarray(panel, dtype=np.uint8)), (column*w, 35))
            draw.text((column*w+5, 5), titles[column], fill='black')
        draw.text((5,h+40), f'View {i}; full sphere clear={bool(clear[i])}; stride={metadata["ray_stride"]}; no clearance-based view filtering', fill='black')
        draw.text((5,h+60), footer, fill='black')
        canvas.save(out/f'view-{i:02d}.png')
        thumb = canvas.copy()
        thumb.thumbnail((1280, 420))
        thumbnails.append(thumb)
    overview = Image.new('RGB', (max(p.width for p in thumbnails), sum(p.height for p in thumbnails)), 'white')
    y = 0
    for image in thumbnails:
        overview.paste(image, (0,y)); y += image.height
    overview.save(out/'overview.png')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--proxy', type=Path, required=True)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--ray-stride', type=int, default=8, choices=[4,8])
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error('choose a NEW output directory; never overwrite previous checks')
    collider = FrozenVoxelCollider.load(args.proxy, args.sha256, body_radius=.15, margin=.005)
    config = load_yaml(args.config)
    sources = verify_source(collider, config)
    recipe = collider.metadata['proxyrecipe']
    width, height = map(int, recipe['render_wh'])
    intrinsics = CameraIntrinsics.from_hfov(width, height, float(recipe['hfov_deg']))
    K = np.asarray(recipe['K'], dtype=float)
    if not np.allclose(K, intrinsics.as_matrix(), rtol=1e-8, atol=1e-8):
        raise ValueError('proxy camera K/HFOV mismatch')
    poses, indices = fixed_views(recipe)
    start = np.asarray(recipe['actual_start_pose'][:3], dtype=float)
    if config.get('start_pose') is not None and not np.allclose(
            np.asarray(config['start_pose'][:3], dtype=float), start, rtol=0., atol=1e-6):
        raise ValueError('configured start differs from the frozen proxy start')
    directions = np.concatenate([np.eye(3), -np.eye(3)])
    probes = [collider.sweep(start, start+3.*direction) for direction in directions]
    from activebench.episode import EpisodeSpec
    from activebench.sim import DynamicSceneConfig, DynamicSceneSim
    spec = EpisodeSpec.from_dict(config)
    clean = DynamicSceneConfig(habitat=replace(spec.scene.habitat, width=width, height=height,
        hfov=float(recipe['hfov_deg'])), distractors=[], humans=[], trajectory_seed=spec.scene.trajectory_seed)
    rgbs, depths, hits, unknowns = [], [], [], []
    sim = DynamicSceneSim(clean)
    try:
        for pose in poses:
            frame = sim.render_clean(pose)
            hit, missing = raycast(collider, pose, K, width, height, stride=args.ray_stride,
                max_range=float(recipe.get('max_depth_m', 8.)))
            rgbs.append(np.asarray(frame['rgb'])[:,:,:3]); depths.append(np.asarray(frame['depth']))
            hits.append(hit); unknowns.append(missing)
    finally:
        sim.close()
    gs = str(config['habitat']['scene_path']).endswith(('.gs.ply', '.3dgs.ply'))
    metadata = dict(proxy_path=str(args.proxy.absolute()), proxy_sha256=args.sha256,
        config_path=str(args.config.absolute()), config_sha256=file_digest(args.config),
        script_sha256=file_digest(__file__), source_assets=sources,
        checker_runtime=dict(executable=sys.executable, version=sys.version),
        proxy_source=collider.metadata['source'], proxyrecipe=recipe,
        geometry_label='GS-derived surrogate, not physical mesh GT' if gs else 'Mesh-derived voxel approximation; not exact mesh collision',
        six_axis_directions=directions.tolist(), six_axis_distance_m=3., body_radius_m=.15, contact_margin_m=.005,
        ray_stride=args.ray_stride, render_wh=[width,height], max_range_m=float(recipe.get('max_depth_m', 8.)))
    save_outputs(args.out, collider, poses, indices, K, rgbs, depths, hits, unknowns, probes, metadata)
    print(str(args.out/'overview.png'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
