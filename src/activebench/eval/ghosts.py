"""CPU-only observed-volume regions and world-center Gaussian diagnostics."""
from pathlib import Path
import json

import numpy as np
from scipy.ndimage import binary_dilation
import yaml

from activebench.common.mask_bundle import load_frame_masks

STRIDE, VOXEL = 5, .1


def _lookup(grid, origin, size, points):
    keys = np.floor((points - origin) / size).astype(np.int64)
    valid = np.all((keys >= 0) & (keys < grid.shape), axis=1)
    result = np.zeros(len(points), dtype=bool)
    result[valid] = grid[tuple(keys[valid].T)]
    return result


def _checked_arrays(centers, opacity):
    centers, opacity = np.asarray(centers), np.asarray(opacity).reshape(-1)
    if (centers.ndim != 2 or centers.shape[1] != 3 or len(centers) != len(opacity)
            or not np.isfinite(centers).all() or not np.isfinite(opacity).all()
            or ((opacity < 0) | (opacity > 1)).any()):
        raise ValueError('Expected finite Nx3 world centers and linear opacity in [0,1]')
    if not len(centers):
        raise ValueError('Empty common Gaussian export')
    return centers, opacity


def build_observed_ghost_regions(episode_dir, exact_episode_config):
    """Build the identical observed/free regions once for paired world maps.

    Uses evaluator-only recorded GT poses/depth/masks, with UNKNOWN excluded.
    Returns arrays for reuse, not a serialized benchmark result or mapper input.
    """
    episode = Path(episode_dir)
    config = (yaml.safe_load(Path(exact_episode_config).read_text())
              if not isinstance(exact_episode_config, dict) else exact_episode_config)
    active = dict(human=bool(config.get('humans')), object=bool(config.get('distractors')))
    active['distractor'] = active['human'] or active['object']
    regions = dict(episode_dir=str(episode), active=active, kinds={})
    if not active['distractor']:
        regions['status'] = 'not_applicable_no_dynamic_actors'
        regions['kinds'] = {k: dict(record=dict(status='not_applicable_no_kind_actors')) for k in active}
        return regions
    proxy_path = Path(config['episode']['collision_config']['proxy_path'])
    with np.load(proxy_path, allow_pickle=False) as proxy:
        states, origin, size = proxy['states'].copy(), proxy['origin'].copy(), float(proxy['voxel_size'])
        metadata = {k: str(proxy[k].item()) for k in ('reference_type', 'geometry_model', 'schema')
                    if k in proxy.files and proxy[k].size == 1}
        recipe = json.loads(str(proxy['proxyrecipe'].item())) if 'proxyrecipe' in proxy.files else {}
        metadata.update({k: recipe[k] for k in ('report_group', 'geometry_model') if k in recipe})
    regions['proxy'] = dict(path=str(proxy_path), metadata=metadata,
        domain=metadata.get('report_group', 'unknown_not_declared_in_proxy'),
        limitation='Voxel proxy defines free/static regions; unknown excluded; GS remains surrogate geometry.')
    near = binary_dilation(states == 2, iterations=max(1, int(round(.2 / size))))
    free = (states == 1) & ~near
    free_centers = origin + (np.argwhere(free) + .5) * size
    regions.update(free_grid=free, origin=origin, voxel_size=size)
    meta = json.loads((episode / 'transforms_stream.json').read_text())
    points = {k: [] for k in active}
    missing, fallbacks = {k: 0 for k in active}, {k: 0 for k in active}
    sampled = meta['frames'][::STRIDE]
    for frame in sampled:
        depth = np.load(episode / frame['depth_path'], allow_pickle=False)
        try:
            masks = load_frame_masks(episode, frame, depth.shape)
        except (OSError, ValueError, KeyError):
            for kind in active:
                missing[kind] += int(active[kind])
            continue
        if 'distractor' not in masks and 'human' in masks and 'object' in masks:
            masks['distractor'] = masks['human'] | masks['object']
            fallbacks['distractor'] += 1
        elif 'distractor' not in masks and active['human'] != active['object']:
            only_kind = 'human' if active['human'] else 'object'
            if only_kind in masks:
                masks['distractor'] = masks[only_kind]
                fallbacks['distractor'] += 1
        for kind in active:
            if not active[kind]:
                continue
            if kind not in masks and kind != 'distractor' and 'distractor' in masks:
                other = 'object' if kind == 'human' else 'human'
                if not active[other]:
                    masks[kind] = masks['distractor']
                    fallbacks[kind] += 1
            if kind not in masks:
                missing[kind] += 1
                continue
            v, u = np.nonzero(masks[kind] & np.isfinite(depth) & (depth > .05))
            if not len(v):
                continue
            z = depth[v, u]
            camera = np.stack(((u-meta['cx'])/meta['fl_x']*z,
                               -(v-meta['cy'])/meta['fl_y']*z, -z), axis=1)
            pose = np.asarray(frame['transform_matrix'])
            points[kind].append(camera @ pose[:3, :3].T + pose[:3, 3])
    for kind in active:
        record = dict(sampled_frames=len(sampled), missing_mask_frames=missing[kind],
                      union_mask_fallback_frames=fallbacks[kind])
        region = regions['kinds'][kind] = dict(record=record)
        if not active[kind]:
            record['status'] = 'not_applicable_no_kind_actors'
            continue
        if not points[kind]:
            record['status'] = ('partial_unknown_missing_masks' if missing[kind]
                                else 'not_applicable_no_observed_dynamic_volume')
            continue
        observed = np.concatenate(points[kind])
        low = observed.min(0) - .5
        keys = np.floor((observed-low)/VOXEL).astype(np.int64)
        grid = np.zeros(keys.max(0)+3, dtype=bool)
        grid[tuple(keys.T)] = True
        grid = binary_dilation(grid)
        dynamic_free = _lookup(grid, low, VOXEL, free_centers)
        region.update(grid=grid, origin=low,
            dynamic_free_m3=float(dynamic_free.sum()*size**3),
            background_free_m3=float((~dynamic_free).sum()*size**3))
        record['status'] = 'partial_unknown_missing_masks' if missing[kind] else 'completed'
    regions['status'] = 'partial_unknown_missing_masks' if any(missing.values()) else 'completed'
    return regions


def score_ghost_regions(regions, world_centers, opacities, *, opacity_threshold=.5, provenance=None):
    """Score caller-aligned world centers; never fit a native gauge or use GT in mapping.

    Strict opacity>.5 is the existing opaque diagnostic. None additionally
    permits all-center reporting, with generic count names rather than opaque.
    """
    centers, opacity = _checked_arrays(world_centers, opacities)
    if opacity_threshold is not None:
        if (isinstance(opacity_threshold, bool) or not isinstance(opacity_threshold, (float, int))
                or not np.isfinite(opacity_threshold) or not 0 <= opacity_threshold <= 1):
            raise ValueError('Invalid opacity threshold')
        centers = centers[opacity > opacity_threshold]
    result = dict(schema='world_center_observed_ghosts_v1', episode_dir=regions['episode_dir'],
        recipe=dict(frame='caller_supplied_benchmark_world_centers', alignment='caller_supplied_evaluator_only',
                    stride=STRIDE, voxel_m=VOXEL, dynamic_dilation='one_scipy_default_connectivity_iteration',
                    static_exclusion_m=.2, opacity_strictly_greater_than=opacity_threshold,
                    center_population='all_centers' if opacity_threshold is None else 'opacity_filtered'),
        scope='Observed dynamic pixels only; not full actor sweep or recognition/avoidance.',
        status=regions['status'], provenance=provenance, kinds={})
    if 'proxy' in regions:
        result['proxy'] = regions['proxy']
        free_flags = _lookup(regions['free_grid'], regions['origin'], regions['voxel_size'], centers)
    for kind, region in regions['kinds'].items():
        record = result['kinds'][kind] = dict(region['record'])
        if 'grid' not in region:
            continue
        inside = _lookup(region['grid'], region['origin'], VOXEL, centers)
        dyn_volume, bg_volume = region['dynamic_free_m3'], region['background_free_m3']
        ghosts, background = int((inside & free_flags).sum()), int((~inside & free_flags).sum())
        dyn_density = ghosts/dyn_volume if dyn_volume else None
        bg_density = background/bg_volume if bg_volume else None
        ratio = dyn_density/bg_density if dyn_density is not None and bg_density else None
        record.update(ghost_gaussians=ghosts, background_floaters=background,
            dynamic_free_m3=dyn_volume, background_free_m3=bg_volume,
            ghost_per_m3=dyn_density, background_per_m3=bg_density, ghost_background_ratio=ratio,
            ratio_status='completed' if ratio is not None else
                'unavailable_zero_free_volume' if not dyn_volume or not bg_volume else
                'undefined_zero_background_density')
    return result


def common_ghost_diagnostic(episode_dir, common_gaussians_npz, exact_episode_config):
    """Preserve the existing GT-camera common-backend diagnostic and its schema."""
    model = Path(common_gaussians_npz)
    with np.load(model, allow_pickle=False) as arrays:
        centers, opacity = _checked_arrays(arrays['centers'].copy(), arrays['opacities'].reshape(-1).copy())
    regions = build_observed_ghost_regions(episode_dir, exact_episode_config)
    score = score_ghost_regions(regions, centers, opacity)
    result = dict(schema='common_observed_ghosts_v1', episode_dir=str(Path(episode_dir)), model=str(model),
        recipe=dict(frame='benchmark_world_y_up_meters_GT_camera_common_backend',
                    alignment='none', stride=STRIDE, voxel_m=VOXEL,
                    dynamic_dilation='one_scipy_default_connectivity_iteration',
                    static_exclusion_m=.2, opacity_strictly_greater_than=.5),
        scope=score['scope'], kinds={}, status=score['status'])
    if 'proxy' in score:
        result['proxy'] = score['proxy']
    for kind, values in score['kinds'].items():
        record = dict(values)
        for generic, legacy in (('ghost_gaussians','opaque_ghost_gaussians'),
                                ('background_floaters','opaque_background_floaters')):
            if generic in record:
                record[legacy] = record.pop(generic)
        result['kinds'][kind] = record
    return result
