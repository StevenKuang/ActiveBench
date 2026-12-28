"""CPU motion and spatial proxies; these statistics do not measure occlusion.

Travel follows native trajectories. Raster areas are unions of cell-center
tests, not summed actor areas or physical collision certificates. No renderer,
native simulator, method process or project mutation is involved.
"""
from __future__ import annotations

import copy
import csv
import io
import math

import numpy as np

from activebench.configuration import file_digest
from activebench.distractors import CircleOrbit, make_trajectory
from activebench.humans import RecordedHumanTrajectory
from campaign_editor.paths import local_path
from .document import DIFFICULTIES, _turning_times
from .measurements import source_fingerprint

SCHEMA = 'campaign_editor_difficulty_statistics_v1'
EPS = 1e-9
MAX_CELLS = 2_000_000


def _positive(value, label):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(label + ' must be positive and finite') from error
    if isinstance(value, (bool, np.bool_)) or np.ndim(value) != 0 or not math.isfinite(result) or result <= 0:
        raise ValueError(label + ' must be positive and finite')
    return result


def _compress(points):
    points = np.asarray(points, float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('trajectory must have finite XYZ points')
    points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 0]]
    if len(points) < 3:
        return points
    direction = np.diff(points, axis=0)
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    return points[np.r_[True, np.linalg.norm(np.diff(direction, axis=0), axis=1) > EPS, True]]


def _unique_segments(points):
    """Merge collinear overlapping edges, including opposite/repeated travel."""
    groups = []
    for start, end in zip(points[:-1], points[1:]):
        direction = end - start
        length = float(np.linalg.norm(direction))
        if not length:
            continue
        unit = direction / length
        for anchor, axis, intervals in groups:
            delta = start - anchor
            if (np.linalg.norm(np.cross(unit, axis)) <= EPS
                    and all(np.linalg.norm(v - np.dot(v, axis)*axis) <= EPS for v in (delta, end-anchor))):
                intervals.append(sorted([float(np.dot(start-anchor, axis)), float(np.dot(end-anchor, axis))]))
                break
        else:
            groups.append((start, unit, [[0., length]]))
    merged = []
    for anchor, axis, intervals in groups:
        intervals.sort()
        low, high = intervals[0]
        for a, b in intervals[1:]:
            if a <= high + EPS:
                high = max(high, b)
            else:
                merged.append((anchor + low*axis, anchor + high*axis))
                low, high = a, b
        merged.append((anchor + low*axis, anchor + high*axis))
    return merged


def _hull_area(points):
    points = sorted(set(map(tuple, np.asarray(points)[:, [0, 2]])))
    def cross(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
    def half(rows):
        hull = []
        for point in rows:
            while len(hull) > 1 and cross(hull[-2], hull[-1], point) <= 0:
                hull.pop()
            hull.append(point)
        return hull[:-1]
    hull = half(points) + half(reversed(points))
    return abs(sum(a[0]*b[1]-a[1]*b[0] for a, b in zip(hull, hull[1:]+hull[:1]))) / 2


def _closed_area(points):
    """XZ shoelace area only for a simple closed polygon, otherwise unknown."""
    p = points[:, [0, 2]]
    n = len(p)-1
    if n < 3:
        return 0.
    if n > 256 or len(set(map(tuple,p[:-1]))) != n:
        return None
    def cross(a,b,c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    for i in range(n):
        for j in range(i+2,n):
            if i == 0 and j == n-1:
                continue
            a,b,c,d = p[i],p[i+1],p[j],p[j+1]
            if (np.all(np.maximum(np.minimum(a,b),np.minimum(c,d)) <= np.minimum(np.maximum(a,b),np.maximum(c,d)))
                    and cross(a,b,c)*cross(a,b,d) <= 0 and cross(c,d,a)*cross(c,d,b) <= 0):
                return None
    return abs(float(np.sum(p[:-1,0]*p[1:,1]-p[:-1,1]*p[1:,0])))/2


def _periodic_count(offset, period, low, high):
    # Events in (0,T]; an event exactly at the start is not counted twice.
    return max(0, math.floor((high-offset)/period) - math.floor((low-offset)/period))


def _turns(points):
    directions = np.diff(points, axis=0)
    lengths = np.linalg.norm(directions, axis=1)
    directions = directions[lengths > 0] / lengths[lengths > 0, None]
    if len(directions) < 2:
        return np.array([])
    return _angles(directions[:-1], directions[1:])


def _angles(before, after):
    angles = np.arccos(np.clip(np.sum(before*after, axis=1), -1., 1.))
    angles[np.linalg.norm(before-after, axis=1) <= EPS] = 0.
    angles[np.linalg.norm(before+after, axis=1) <= EPS] = math.pi
    return angles


def _motion(actor, kind, seed, horizon):
    config = actor['trajectory']
    if config['type'] == 'recorded_crowd':
        config = dict(config, path=str(local_path(config['path'])))  # portable ${VAR} recording path
        actual = file_digest(config['path'])  # Do not reuse an unchecked LRU entry.
        if config.get('sha256', actual) != actual:
            raise ValueError('recorded trajectory hash mismatch')
        config['sha256'] = actual
        track = RecordedHumanTrajectory(config)
        times = track.data[0]
        if times[-1] < horizon - 1e-7:
            raise ValueError('recorded trajectory does not cover statistics horizon')
        times = np.r_[0., times[(times > 0) & (times < horizon)], horizon]
        source_times, positions = track.data[:2]
        raw = np.vstack([track.state_at(0.)[0], positions[(source_times>0)&(source_times<horizon),track.index], track.state_at(horizon)[0]])
        travel = float(np.linalg.norm(np.diff(raw, axis=0), axis=1).sum())
        angles = _turns(_compress(raw))
        points, period, path_type = _compress(raw), None, 'recorded_nonperiodic'
        unique = sum(float(np.linalg.norm(b-a)) for a, b in _unique_segments(points))
        return points, None, dict(unique_route_length_m=unique, cycle_travel_m=None,
            executed_travel_m=travel, speed_m_s=travel/horizon, period_s=period,
            configured_enclosed_area_m2=None,
            reversal_count=int(np.count_nonzero(np.abs(angles-math.pi) <= EPS)),
            direction_turn_count=int(np.count_nonzero(angles > EPS)), trajectory_type=path_type,
            source_recording_sha256=actual)
    trajectory = make_trajectory(config, seed=seed)
    if isinstance(trajectory, CircleOrbit):
        speed = abs(float(trajectory.angular_speed)) * float(trajectory.radius)
        length = 2*math.pi*float(trajectory.radius)
        sweep = min(abs(float(trajectory.angular_speed))*horizon, 2*math.pi)
        arc = dict(center=trajectory.center, radius=float(trajectory.radius), start=float(trajectory.phase),
                   sign=1 if trajectory.angular_speed >= 0 else -1, sweep=sweep)
        angles = [arc['start'], arc['start']+arc['sign']*sweep]
        angles += [a for a in np.arange(4)*math.pi/2 if _on_arc(a, arc)]
        points = np.asarray([trajectory.center + [arc['radius']*math.cos(a), 0, arc['radius']*math.sin(a)] for a in angles])
        return points, arc, dict(unique_route_length_m=length, cycle_travel_m=length,
            executed_travel_m=speed*horizon, speed_m_s=speed, period_s=length/speed if speed else None,
            configured_enclosed_area_m2=math.pi*arc['radius']**2,
            reversal_count=0, direction_turn_count=None, trajectory_type='circle')
    full = np.asarray(trajectory.waypoints)
    if trajectory.mode == 'loop':
        full = np.vstack([full, full[:1]])
    full = _compress(full)
    cycle = full if trajectory.mode == 'loop' else np.vstack([full, full[-2::-1]])
    lengths = np.linalg.norm(np.diff(cycle, axis=0), axis=1)
    cycle_length = float(lengths.sum())
    period = cycle_length / float(trajectory.speed)
    if horizon >= period:
        points = full
    else:
        times = _turning_times(trajectory, horizon)
        points = _compress([trajectory.pose_at(float(t))[0] for t in times])
    # Closed velocity transitions include the final->first direction at offset 0.
    directions = np.diff(cycle, axis=0) / lengths[:, None]
    angles = _angles(np.roll(directions, 1, axis=0), directions)
    events = [_periodic_count(float(offset), cycle_length, trajectory.phase*trajectory.speed,
                             (trajectory.phase+horizon)*trajectory.speed)
              for offset in np.r_[0., np.cumsum(lengths)[:-1]]]
    return points, None, dict(unique_route_length_m=sum(float(np.linalg.norm(b-a)) for a, b in _unique_segments(full)),
        cycle_travel_m=cycle_length, executed_travel_m=float(trajectory.speed)*horizon,
        configured_enclosed_area_m2=_closed_area(full) if trajectory.mode=='loop' else 0.,
        speed_m_s=float(trajectory.speed), period_s=period,
        reversal_count=sum(n for n, a in zip(events, angles) if abs(a-math.pi) <= EPS),
        direction_turn_count=sum(n for n, a in zip(events, angles) if a > EPS),
        trajectory_type='waypoint_'+trajectory.mode)


def _on_arc(angle, arc):
    return (arc['sign']*(angle-arc['start'])) % (2*math.pi) <= arc['sweep'] + EPS


def _distance(centers, points, arc):
    if arc is not None:
        delta = centers - arc['center'][[0, 2]]
        angle = np.arctan2(delta[:, 1], delta[:, 0])
        radial = np.abs(np.linalg.norm(delta, axis=1)-arc['radius'])
        on = (arc['sign']*(angle-arc['start'])) % (2*math.pi) <= arc['sweep'] + EPS
        endpoints = points[:2, [0, 2]]
        return np.where(on, radial, np.minimum(np.linalg.norm(centers-endpoints[0], axis=1), np.linalg.norm(centers-endpoints[1], axis=1)))
    distance = np.full(len(centers), np.inf)
    segments = _unique_segments(points)
    for a, b in segments or [(points[0], points[0])]:
        a, b = a[[0, 2]], b[[0, 2]]
        delta = b-a
        alpha = np.clip((centers-a)@delta/np.dot(delta, delta), 0, 1) if np.dot(delta, delta) else 0.
        nearest = a + np.asarray(alpha)[..., None]*delta
        distance = np.minimum(distance, np.linalg.norm(centers-nearest, axis=1))
    return distance


def _envelope(actor, kind, bounds):
    override = bounds.get(kind+':'+actor['name'])
    if override is not None:
        radius, height = (_positive(override[k], k) if override.get(k) is not None else None
                          for k in ('radius_m', 'height_m'))
        volume = override.get('volume_m3') if 'volume_m3' in override else math.pi*radius*radius*height if radius is not None and height is not None else None
        volume = _positive(volume, 'volume_m3') if volume is not None else None
        return radius, height, volume, copy.deepcopy(override.get('source', 'provided_cylinder_envelope'))
    if kind == 'human':
        radius = _positive(actor.get('body_radius', .3), 'body_radius')
        height = _positive(actor.get('body_height', 1.8), 'body_height')
        return radius, height, math.pi*radius*radius*height, 'declared_human_cylinder_proxy'
    diameter = actor.get('object_diag_m')
    if actor.get('scale') is not None:
        # Native scale overrides the template scale rather than multiplying it.
        # A project-only statistic cannot recover that original scale ratio.
        return None, None, None, 'explicit_object_scale_requires_qualified_bounds'
    if diameter is None:
        return None, None, None, 'unknown_object_bounds'
    radius = _positive(diameter, 'object_diag_m')/2
    return radius, 2*radius, 4*math.pi*radius**3/3, 'declared_origin_sphere_proxy'


def _summary(values):
    known = [float(v) for v in values if v is not None]
    result = dict(count=len(known), missing=len(values)-len(known), sum=float(sum(known)))
    result.update(dict(zip(('min', 'p10', 'median', 'p90', 'p95', 'max'), map(float, np.quantile(known, [0, .1, .5, .9, .95, 1])))) if known else dict.fromkeys(('min', 'p10', 'median', 'p90', 'p95', 'max')))
    result['mean'] = float(np.mean(known)) if known else None
    return result


def scene_statistics(project, scene_or_id, *, grid=None, grid_metadata=None, actor_bounds=None, raster_cell_m=.15):
    """Return JSON-ready per-level proxies without editing or loading assets.

    grid accepts the existing NPZ arrays (origin, cell, nav, floor_supported,
    optional region_labels). grid_metadata records scope/source and may provide
    floor_area_m2 for density normalization. actor_bounds maps kind:name to
    independently known radius_m/height_m/volume_m3/source. A known radius
    permits horizontal coverage even when height/volume remain unknown.
    """
    scene = next(s for s in project['scenes'] if s['id'] == scene_or_id) if isinstance(scene_or_id, str) else scene_or_id
    horizon = _positive(project['budget_seconds'], 'budget_seconds')
    metadata, actor_bounds = dict(grid_metadata or {}), actor_bounds or {}
    levels, geometry, diagnostics = {}, {}, []
    for difficulty in DIFFICULTIES:
        actors, paths = [], []
        for group, kind in (('distractors', 'object'), ('humans', 'human')):
            for index, actor in enumerate(scene['difficulty_profiles'][difficulty][group]):
                points, arc, values = _motion(actor, kind, int(project.get('trajectory_seed', 0))+index, horizon)
                radius, height, volume, source = _envelope(actor, kind, actor_bounds)
                delta = points.max(0)-points.min(0)
                values.update(name=actor['name'], kind=kind, radius_m=radius, height_m=height, envelope_volume_m3=volume,
                    bounds_source=source, reversal_rate_hz=values['reversal_count']/horizon,
                    visited_unique_route_length_m=arc['radius']*arc['sweep'] if arc else sum(float(np.linalg.norm(b-a)) for a,b in _unique_segments(points)),
                    extent_xyz_m=delta.tolist(), horizontal_extent_m=float(np.hypot(delta[0],delta[2])),
                    bbox_area_m2=float(delta[0]*delta[2]),
                    convex_hull_area_m2=.5*arc['radius']**2*(arc['sweep']-math.sin(arc['sweep'])) if arc else _hull_area(points))
                actors.append(values); paths.append((points, arc, radius))
                if radius is None:
                    diagnostics.append(difficulty+'/'+kind+':'+actor['name']+': unknown body envelope')
        levels[difficulty] = dict(actors=actors)
        geometry[difficulty] = paths
    if grid is not None:
        origin, cell = np.asarray(grid['origin'],float), _positive(grid['cell'], 'grid cell')
        nav, support = np.asarray(grid['nav'],bool), np.asarray(grid['floor_supported'],bool)
        if origin.shape != (2,) or not np.isfinite(origin).all() or nav.ndim != 2 or support.shape != nav.shape:
            raise ValueError('invalid statistics support grid')
        shape, valid = nav.shape, nav & support
        regions = np.asarray(grid.get('region_labels', np.zeros(shape)), int)
        if regions.shape != shape:
            raise ValueError('statistics region labels do not match grid')
    else:
        cell = _positive(raster_cell_m, 'raster_cell_m')
        paths = [p for rows in geometry.values() for p in rows]
        if paths:
            low = np.min([p[:,[0,2]].min(0)-(r or 0) for p,_,r in paths],axis=0)
            high = np.max([p[:,[0,2]].max(0)+(r or 0) for p,_,r in paths],axis=0)
            origin = np.floor(low/cell)*cell
            shape = tuple((np.ceil((high-origin)/cell).astype(int)+1).tolist())
        else:
            origin, shape = np.zeros(2), (0,0)
        if math.prod(shape) > MAX_CELLS:
            raise ValueError('statistics raster exceeds bounded cell count')
        valid, regions = np.ones(shape,bool), np.zeros(shape,int)
    if math.prod(shape) > MAX_CELLS:
        raise ValueError('statistics raster exceeds bounded cell count')
    indices = np.indices(shape).reshape(2,-1).T
    centers = origin + indices*cell
    support_area = float(valid.sum()*cell*cell) if grid is not None else None
    area = _positive(metadata['floor_area_m2'],'floor_area_m2') if 'floor_area_m2' in metadata else support_area
    for difficulty, level in levels.items():
        union, lower, upper = (np.zeros(len(centers), bool) for _ in range(3))
        clipped = 0
        for points, arc, radius in geometry[difficulty]:
            if radius is not None:
                clipped += int(grid is not None and (np.any(points[:,[0,2]].min(0)-radius < origin-cell/2)
                    or np.any(points[:,[0,2]].max(0)+radius > origin+(np.asarray(shape)-.5)*cell)))
                distance = _distance(centers,points,arc)
                union |= distance <= radius
                lower |= distance <= radius-cell/math.sqrt(2)
                upper |= distance <= radius+cell/math.sqrt(2)
        known_area = float(union.sum()*cell*cell)
        unknown = sum(a['radius_m'] is None for a in level['actors'])
        unknown_volumes = sum(a['envelope_volume_m3'] is None for a in level['actors'])
        supported = float(np.count_nonzero(union & valid.ravel())*cell*cell)
        points = np.vstack([p for p,_,_ in geometry[difficulty]]) if geometry[difficulty] else np.zeros((1,3))
        root_extent = points.max(0)-points.min(0)
        region_rows = []
        for region in np.unique(regions[valid]):
            if region <= 0:
                continue
            mask = valid & (regions == region)
            count = int(np.count_nonzero(union & mask.ravel()))
            region_rows.append(dict(id=int(region), area_m2=float(mask.sum()*cell*cell), swept_area_m2=count*cell*cell, fraction=count/int(mask.sum())))
        level.update(counts=dict(all=len(level['actors']),humans=sum(a['kind']=='human' for a in level['actors']),objects=sum(a['kind']=='object' for a in level['actors'])),
            summaries={group: {metric: _summary([a[metric] for a in level['actors'] if group=='all' or a['kind']==group]) for metric in
                ('unique_route_length_m','visited_unique_route_length_m','executed_travel_m','speed_m_s','period_s','reversal_rate_hz','radius_m','height_m','envelope_volume_m3','horizontal_extent_m','convex_hull_area_m2','configured_enclosed_area_m2')}
                for group in ('all','human','object')},
            spatial=dict(known_envelope_union_area_m2=known_area, envelope_union_area_m2=None if unknown or clipped else known_area,
                root_extent_xyz_m=root_extent.tolist(),root_bbox_area_m2=float(root_extent[0]*root_extent[2]),
                known_supported_union_area_m2=supported, known_support_coverage_fraction=supported/support_area if support_area else None,
                support_coverage_fraction=supported/support_area if support_area and not unknown else None,
                raster_inner_area_m2=float(lower.sum()*cell*cell),raster_outer_area_m2=float(upper.sum()*cell*cell),
                envelope_complete=not unknown and not clipped, unknown_envelope_count=unknown, domain_clipped_actor_count=clipped, regions=region_rows,
                regions_available=len(region_rows),regions_touched=sum(r['swept_area_m2']>0 for r in region_rows),
                unlabelled_supported_swept_area_m2=float(np.count_nonzero(union & valid.ravel() & (regions.ravel()==0))*cell*cell)),
            density=dict(actors_per_m2=len(level['actors'])/area if area else None,
                actors_per_supported_m2=len(level['actors'])/support_area if support_area else None,
                unknown_volume_count=unknown_volumes,
                envelope_volume_m3_per_m2=sum(a['envelope_volume_m3'] for a in level['actors'])/area if area and not unknown_volumes else None))
    source = dict(scene={k:scene[k] for k in ('id','difficulty_profiles')}, horizon_s=horizon,
        trajectory_seed=project.get('trajectory_seed',0), grid_metadata=metadata, actor_bounds=actor_bounds,
        resolved_recordings={d:{a['kind']+':'+a['name']:a['source_recording_sha256'] for a in v['actors'] if 'source_recording_sha256' in a} for d,v in levels.items()},
        raster=dict(origin=origin.tolist(),cell_m=cell,shape=list(shape),
            masks_fingerprint=source_fingerprint(dict(valid=valid.tolist(),regions=regions.tolist()))))
    return dict(schema=SCHEMA,scene_id=scene['id'],horizon_s=horizon,levels=levels,diagnostics=diagnostics,
        source_fingerprint=source_fingerprint(source), grid=dict(metadata=metadata,cell_m=cell,shape=list(shape),origin_xz_m=origin.tolist(),
            raster_half_diagonal_m=cell/math.sqrt(2),support_area_m2=support_area,normalization_area_m2=area,
            normalization_basis='provided floor_area_m2' if 'floor_area_m2' in metadata else 'supported raster cells' if grid is not None else 'unavailable',
            region_scope='navigation raster labels; not semantic rooms'),
        scope='Kinematic and declared-envelope geometry proxies, not measured camera exposure, physical occupied volume, collision certification or proof of ordered difficulty.',
        definitions=dict(unique_route_length='3D segment union, collinearity tolerance 1e-9 m / normalized direction; ping-pong retracing counted once',
            executed_travel='Native trajectory-center travel over the horizon; excludes limb motion and animated gait root residuals',
            raster_area='XZ cell-center union within the stated raster domain of actual horizon routes dilated by body radii; inner/outer areas use cell half-diagonal',
            volume='Additive declared-envelope volume proxy; not solid material volume or a 3D union',
            summary_sums='Sums of per-actor measurements, not spatial unions; use spatial.envelope_union_area_m2 for the swept footprint union',
            area='Convex hull is root-path spatial extent, not walkable area; configured_enclosed_area only simple closed polygons (<=256 edges) or analytic circles, otherwise null',
            footprint='Body envelopes, not foot-support contact area',region_zero='Unlabelled cells excluded from region counts',
            events='Root velocity direction transitions in (0,horizon]; circle turning is continuous, not discrete events'),
        )


def statistics_rows(statistics):
    """Flat rows for one scene receipt or a list of scene receipts."""
    rows = []
    for stats in statistics if isinstance(statistics,list) else [statistics]:
        for difficulty, level in stats['levels'].items():
            row = dict(scene_id=stats['scene_id'], difficulty=difficulty,horizon_s=stats['horizon_s'])
            def flatten(prefix,value):
                if isinstance(value,dict):
                    for key,item in value.items(): flatten(prefix+'.'+key if prefix else key,item)
                elif not isinstance(value,(list,tuple)):
                    row[prefix]=value
            for key in ('counts','summaries','density'): flatten(key,level[key])
            flatten('spatial',{k:v for k,v in level['spatial'].items() if k!='regions'})
            rows.append(row)
    return rows


def statistics_csv(statistics):
    rows = statistics_rows(statistics)
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
    writer.writeheader(); writer.writerows(rows)
    return stream.getvalue()
