"""CPU-only shared-frame specifications for enabled-scene D1/D2/D3 overviews.

No simulator or ActiveBench import is needed. Cutting a renderer at ``cut_y``
is a presentation instruction; authored scene geometry and actor specs remain
unchanged. Qualified floor rasters provide framing evidence, not mesh truth.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
from pathlib import Path

LEVELS = ('d1', 'd2', 'd3')
PADDING_M = .6


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def _finite(value, label):
    if isinstance(value, bool):
        raise ValueError(label+' must be finite numeric data')
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(label+' must be finite numeric data')
    return value


def _bounds(value, label):
    if not isinstance(value, (list, tuple)) or len(value) != 2 or any(len(row) != 2 for row in value):
        raise ValueError(label+' must be [[xmin,zmin],[xmax,zmax]]')
    result = [[_finite(item,label) for item in row] for row in value]
    if any(result[0][axis] >= result[1][axis] for axis in range(2)):
        raise ValueError(label+' must have positive X/Z extent')
    return result


def _geometry_reference(actor):
    evidence = actor.get('editor_provenance', {}).get('geometry')
    if evidence is None:
        return None
    if not isinstance(evidence, dict):
        raise ValueError('actor geometry provenance must be a hash-bound mapping')
    path = evidence.get('geometry', evidence.get('path'))
    expected = evidence.get('geometry_sha256', evidence.get('sha256'))
    if not path or not isinstance(expected,str) or len(expected) != 64:
        raise ValueError('actor geometry provenance needs path and SHA256')
    return path, expected


def _read_geometry(reference, source_path):
    path, expected = reference
    from campaign_editor.paths import local_path  # imports the platform only for a ${VAR} path
    path = local_path(path)
    if not path.is_absolute():
        if source_path is None:
            raise ValueError('relative geometry provenance requires source_path')
        path = Path(source_path).resolve().parent/path
    path = path.resolve()
    if _sha(path) != expected:
        raise ValueError('overview qualified geometry SHA256 mismatch: '+str(path))
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError('NumPy is required to read qualified overview support.npz rasters') from exc
    with np.load(path,allow_pickle=False) as saved:
        required = ('origin','cell','nav','support_y','floor_supported')
        if any(key not in saved for key in required):
            raise ValueError('overview geometry needs navigation and measured floor support arrays')
        origin = np.asarray(saved['origin'],float)
        cell = float(saved['cell'])
        nav = np.asarray(saved['nav'],bool)
        support = np.asarray(saved['support_y'],float)
        floor = np.asarray(saved['floor_supported'],bool)
    if origin.shape != (2,) or not np.isfinite(origin).all() or not math.isfinite(cell) or cell <= 0 or nav.ndim != 2 or not nav.any():
        raise ValueError('overview qualified navigation raster is invalid or empty')
    if support.shape != nav.shape or floor.shape != nav.shape:
        raise ValueError('overview floor and navigation raster shapes differ')
    known_floor = nav & floor & np.isfinite(support)
    if not known_floor.any():
        raise ValueError('overview qualified raster contains no measured supported floor')
    indices = np.argwhere(nav)
    bounds = [(origin+indices.min(0)*cell-cell/2).tolist(),
              (origin+indices.max(0)*cell+cell/2).tolist()]
    return {'path':str(path),'sha256':expected,'nav_bounds_xz':bounds,
            'origin_xz':origin.tolist(),'cell_m':cell,'nav_cells':int(nav.sum()),
            'measured_floor_cells':int(known_floor.sum()),'floor_y':float(np.median(support[known_floor])),
            'scope':'Framing and median visual floor from a qualified support raster; not exact physical mesh geometry.'}


def _actor(actor, kind):
    if not isinstance(actor,dict) or not actor.get('name'):
        raise ValueError('overview actor needs a named native specification')
    trajectory = actor.get('trajectory', {})
    if trajectory.get('type') != 'waypoint_patrol':
        raise ValueError('overview framing requires explicit waypoint_patrol routes: '+actor['name'])
    points = trajectory.get('waypoints')
    if not isinstance(points,list) or len(points)<2 or any(not isinstance(point,(list,tuple)) or len(point)!=3 for point in points):
        raise ValueError('overview actor route needs finite XYZ waypoints')
    for point in points:
        for value in point:
            _finite(value,'route coordinate')
    result = copy.deepcopy(actor)
    result['kind'] = kind
    # Dense certification samples are not figure-spec data. The exact source
    # project fingerprint binds them; retain native specs and concise provenance.
    provenance = result.get('editor_provenance', {})
    if isinstance(provenance.get('support'),dict):
        omitted = [key for key in ('edges','dense_edges') if key in provenance['support']]
        for key in omitted:
            provenance['support'].pop(key)
        if omitted:
            provenance['overview_omitted_dense_proof_fields'] = omitted
    return result


def build_overview_specs(project, source_path=None, *, width=1000, height=1000,
                         cut_height_m=1.9, time_s=0., bounds_by_scene=None,
                         floor_by_scene=None):
    """Return JSON-serializable, same-camera scene triptych specifications.

    ``levels`` is an ordered list of ``{id, actors, counts, camera}`` for exactly
    D1/D2/D3. X is image-right and -Z image-up. Geometry is read from hash-bound
    actor provenance; scenes without it require explicit ``bounds_by_scene``
    and ``floor_by_scene`` mappings. Overrides never bypass corrupt evidence.
    ``bounds_xz`` includes complete navigation cells, all three route sets and
    the start, padded by 0.6m and expanded to the requested image aspect ratio.
    """
    if isinstance(width,bool) or isinstance(height,bool) or not isinstance(width,int) or not isinstance(height,int) or min(width,height)<=0:
        raise ValueError('overview dimensions must be positive integers')
    cut_height = _finite(cut_height_m,'cut height')
    scene_time = _finite(time_s,'scene time')
    if cut_height<=0 or scene_time<0:
        raise ValueError('cut height must be positive and scene time nonnegative')
    scenes = project.get('scenes')
    if not isinstance(scenes,list):
        raise ValueError('overview project needs scenes')
    selected = [scene for scene in scenes if scene.get('enabled')]
    if not selected or len({scene.get('id') for scene in selected}) != len(selected) or any(not scene.get('id') for scene in selected):
        raise ValueError('overview needs nonempty enabled scenes with unique IDs')
    bounds_by_scene, floor_by_scene = bounds_by_scene or {}, floor_by_scene or {}
    enabled_ids = {scene['id'] for scene in selected}
    if set(bounds_by_scene)-enabled_ids or set(floor_by_scene)-enabled_ids:
        raise ValueError('overview explicit framing includes unknown or disabled scene IDs')
    fingerprint = {'project_sha256':hashlib.sha256(json.dumps(project,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()}
    if source_path is not None:
        source_path = Path(source_path).resolve()
        fingerprint.update(source_path=str(source_path),source_file_sha256=_sha(source_path),
                           scope='Provided project semantic fingerprint and optional source-file byte fingerprint are recorded separately.')
    result, cache = [], {}
    for scene in selected:
        sid = scene['id']
        habitat = scene.get('config',{}).get('habitat')
        if not isinstance(habitat,dict) or not habitat.get('scene_path'):
            raise ValueError('overview scene has no source Habitat asset: '+sid)
        start = scene.get('start_pose')
        if not isinstance(start,(list,tuple)) or len(start)!=5:
            raise ValueError('overview start_pose must contain XYZ/yaw/pitch')
        start = [_finite(value,'start pose') for value in start]
        references, levels, route_xz = set(), [], []
        for level in LEVELS:
            profile = scene.get('difficulty_profiles',{}).get(level)
            if not isinstance(profile,dict) or not all(isinstance(profile.get(key),list) for key in ('humans','distractors')):
                raise ValueError('overview scene needs explicit humans/distractors for '+sid+'/'+level)
            actors = []
            for key,kind in (('humans','human'),('distractors','object')):
                for actor in profile[key]:
                    actors.append(_actor(actor,kind))
                    reference = _geometry_reference(actor)
                    if reference is not None:
                        references.add(reference)
                    route_xz.extend([[float(p[0]),float(p[2])] for p in actor['trajectory']['waypoints']])
            levels.append({'id':level,'counts':{'humans':len(profile['humans']),'objects':len(profile['distractors'])},'actors':actors})
        explicit_framing = None
        if scene.get('overview_geometry') is not None:
            explicit_framing = _geometry_reference({'editor_provenance':{'geometry':scene['overview_geometry']}})
            if explicit_framing is None:
                raise ValueError('explicit overview geometry needs a hash-bound reference')
        if len(references)>1 and explicit_framing is None:
            raise ValueError('overview scene mixes different qualified geometry snapshots: '+sid)
        geometry = None
        # Different actor-placement proofs may legitimately coexist. An explicit
        # framing reference chooses this figure's floor/bounds without relabeling
        # any actor evidence; every original geometry hash is still checked.
        for reference in references | ({explicit_framing} if explicit_framing else set()):
            cache_key = (reference,str(source_path))
            if cache_key not in cache:
                cache[cache_key] = _read_geometry(reference,source_path)
            if explicit_framing is None or reference == explicit_framing:
                geometry = copy.deepcopy(cache[cache_key])
        if explicit_framing:
            geometry['framing_scope'] = 'Explicit scene overview framing only; distinct actor-placement geometry references retain their own roles and were hash-validated.'
        explicit_bounds = _bounds(bounds_by_scene[sid],sid+' bounds') if sid in bounds_by_scene else None
        if geometry is None and (explicit_bounds is None or sid not in floor_by_scene):
            raise ValueError('scene lacks qualified overview geometry; supply explicit bounds and floor: '+sid)
        if geometry is not None:
            floor_y = geometry['floor_y']
            base_bounds = geometry['nav_bounds_xz']
            if sid in floor_by_scene and _finite(floor_by_scene[sid],'explicit floor') != floor_y:
                raise ValueError('explicit floor conflicts with measured qualified floor: '+sid)
            floor_source = 'median_measured_supported_navigation_floor'
        else:
            floor_y = _finite(floor_by_scene[sid],'explicit floor')
            base_bounds = explicit_bounds
            floor_source = 'explicit_caller_floor'
        points = [*base_bounds,[start[0],start[2]],*route_xz]
        if explicit_bounds is not None:
            points.extend(explicit_bounds)
        lo = [min(p[axis] for p in points)-PADDING_M for axis in range(2)]
        hi = [max(p[axis] for p in points)+PADDING_M for axis in range(2)]
        center = [(lo[axis]+hi[axis])/2 for axis in range(2)]
        span_x,span_z = hi[0]-lo[0],hi[1]-lo[1]
        if span_x/span_z < width/height:
            span_x = span_z*width/height
        else:
            span_z = span_x*height/width
        bounds = [[center[0]-span_x/2,center[1]-span_z/2],[center[0]+span_x/2,center[1]+span_z/2]]
        cut_y = floor_y+cut_height
        camera = {'projection':'orthographic','width':width,'height':height,'bounds_xz':bounds,
            'position':[center[0],cut_y+10.,center[1]],'look_at':[center[0],floor_y,center[1]],
            'up':[0.,0.,-1.],'world_axes':{'image_right':'+X','image_up':'-Z'},
            'shared_across_levels':list(LEVELS)}
        for level in levels:
            level['camera'] = copy.deepcopy(camera)
        result.append({'schema':'campaign_editor_overview_spec_v1','scene_id':sid,'label':scene.get('label',sid),
            'levels':levels,'habitat':copy.deepcopy(habitat),'bounds_xz':bounds,'floor_y':floor_y,
            'floor_source':floor_source,'cut_y':cut_y,'cut_height_m':cut_height,'time_s':scene_time,
            'start_pose':copy.deepcopy(start),'camera':camera,'padding_m':PADDING_M,
            'geometry':copy.deepcopy(geometry),'source_fingerprint':copy.deepcopy(fingerprint),
            'presentation_scope':'Top-down original-scene overview, clip above cut_y to remove ceiling; no authored geometry or actors are changed.'})
    json.dumps(result,allow_nan=False)  # Fail before handoff on unsupported data.
    return result
