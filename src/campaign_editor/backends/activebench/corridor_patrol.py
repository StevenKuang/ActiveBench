"""Bounded qualified tree-path patrols, explicitly permitting repeated bridge traversals."""
from __future__ import annotations
from collections import Counter, deque
import math
import numpy as np
from .route_generation import (_Grid, _points, _geometry, _cross, _sparse_support_checks,
                               FLATNESS_M, GAP_M, START_RADIUS_M)


def _open_turns(indices):
    if len(indices) <= 2:
        return indices
    incoming, outgoing = indices[1:-1]-indices[:-2], indices[2:]-indices[1:-1]
    keep = (_cross(incoming,outgoing) != 0) | (np.sum(incoming*outgoing,axis=1) <= 0)
    return indices[np.r_[True,keep,True]]


def _bfs_path(adjacency, root):
    parents={root:None}
    queue=deque([root])
    last=root
    while queue:
        last=queue.popleft()
        for node in adjacency[last]:
            if node not in parents:
                parents[node]=last
                queue.append(node)
    path=[]
    while last is not None:
        path.append(last)
        last=parents[last]
    return path[::-1]


def _closed_support(route, grid, mode):
    proofs=[]
    # Unlike polygon helpers, a two-point walk has TWO checked edges.
    for edge,(a,b) in enumerate(zip(route,np.roll(route,-1,axis=0))):
        if mode == 'sparse_follow_support_y_v2':
            local,reason=_sparse_support_checks(np.array([a,b]),grid)
            if reason:
                return None,reason
            for proof in local:
                proof['sparse_edge_index']=edge
            proofs.extend(local)
        else:
            proof,reason=grid.capsule(a,b)
            if reason:
                return None,reason
            proofs.append(proof)
    lo=min(p['support_min_y'] for p in proofs)
    hi=max(p['support_max_y'] for p in proofs)
    nlo=min(p['nav_min_y'] for p in proofs)
    nhi=max(p['nav_max_y'] for p in proofs)
    if mode == 'constant' and (hi-lo > FLATNESS_M or nhi-nlo > FLATNESS_M):
        return None,'whole_loop_uneven'
    measured=np.concatenate([p.pop('_support') for p in proofs])
    native=np.concatenate([p.pop('_nav') for p in proofs])
    indices=np.rint((route-grid.origin)/grid.cell).astype(int)
    result=dict(nav_y=grid.nav_y[tuple(indices.T)].tolist(),
        endpoint_support_y=grid.support_y[tuple(indices.T)].tolist(),
        support_y=float(np.median(measured)),visual_nav_offset_m=float(np.median(measured-native)),
        support_range_m=hi-lo,nav_range_m=nhi-nlo,height_mode=mode,
        static_contact_margin_m=grid.static_contact_margin_m,local_flatness_m=FLATNESS_M,
        max_local_support_range_m=max(p['support_max_y']-p['support_min_y'] for p in proofs),
        max_local_nav_range_m=max(p['nav_max_y']-p['nav_min_y'] for p in proofs),
        whole_loop_constant_height_required=mode == 'constant',closing_edge_checked=True)
    if mode == 'constant':
        result['edges']=proofs
    else:
        result.update(dense_edges=proofs,dense_validation_waypoint_count=len(proofs),
            sparse_waypoint_count=len(route),validation_spacing_m=grid.cell,
            floor_following_residual_bound_m=FLATNESS_M,
            max_floor_following_residual_m=max(p['interpolation_residual_m'] for p in proofs),
            floor_following_residual_scope='Interpolated endpoint Y against every support cell in each complete local body capsule; caller-qualified raster proxy.')
    return result,None


def plan_corridor_patrol(grid_data,radius,start_xz,occupied_routes,min_unique_length_m=4.,
                         min_extent_m=2.5,target_length_m=18.,seed=0,*,height_mode='constant',
                         static_contact_margin_m=.02,simplify_tolerance_m=.4,route_filter=None):
    """Return a qualified there-and-back walk, or an explicit bounded shortfall.

    Each proposal is one simple BFS tree path: no repeated small edge can inflate
    its unique length. The output returns along that path, passing interiors again.
    Only exact integer forward-collinear vertices are removed; optional further
    LOS simplification is deliberately not applied. Closure is checked even for
    the two-endpoint straight-corridor representation. No polygon-area claim.
    """
    radius,minimum,extent,target,tolerance=map(float,(radius,min_unique_length_m,min_extent_m,target_length_m,simplify_tolerance_m))
    if not all(math.isfinite(v) for v in (radius,minimum,extent,target,tolerance)) or radius < 0 or minimum <= 0 or extent <= 0 or target < minimum or tolerance < 0:
        raise ValueError('invalid corridor patrol geometry requirements')
    if height_mode not in ('constant','sparse_follow_support_y_v2'):
        raise ValueError('corridor patrol requires constant or sparse v2 support heights')
    if route_filter is not None and not callable(route_filter):
        raise ValueError('route_filter must be callable')
    start=np.asarray(start_xz,float)
    if start.shape != (2,) or not np.isfinite(start).all():
        raise ValueError('start_xz must be finite XZ')
    occupied=[]
    for old in occupied_routes:
        old_radius=float(old['radius'])
        if not math.isfinite(old_radius) or old_radius < 0:
            raise ValueError('invalid occupied radius')
        occupied.append((_points(old['route'],'occupied route'),old_radius,bool(old.get('closed',True))))
    grid=_Grid(grid_data,radius,start,occupied,static_contact_margin_m=static_contact_margin_m)
    ex,ez=grid.edge_mask((1,0)),grid.edge_mask((0,1))
    nz=grid.shape[1]
    adjacency={}
    for mask,step in ((ex,nz),(ez,1)):
        for x,z in np.argwhere(mask):
            a=int(x*nz+z);b=a+step
            adjacency.setdefault(a,[]).append(b)
            adjacency.setdefault(b,[]).append(a)
    remaining=set(adjacency)
    components=[]
    while remaining:
        root=min(remaining);queue=[root];remaining.remove(root);component=[]
        while queue:
            a=queue.pop();component.append(a)
            for b in adjacency[a]:
                if b in remaining:
                    remaining.remove(b);queue.append(b)
        components.append(sorted(component))
    components.sort(key=lambda c:(-len(c),c[0]))
    rng=np.random.default_rng(seed)
    proposals=[];seen=set();rejected=Counter()
    for component in components[:64]:
        for root in dict.fromkeys([component[0],component[int(rng.integers(len(component)))]]):
            endpoint=_bfs_path(adjacency,root)[-1]
            path=_bfs_path(adjacency,endpoint)
            key=tuple(path) if path[0] < path[-1] else tuple(path[::-1])
            if key in seen:
                continue
            seen.add(key)
            indices=_open_turns(np.array([[node//nz,node%nz] for node in path]))
            open_route=grid.origin+indices*grid.cell
            unique=float(np.linalg.norm(np.diff(open_route,axis=0),axis=1).sum())
            route=np.concatenate([open_route,open_route[-2:0:-1]])
            metrics=_geometry(route)
            if unique < minimum:
                rejected['minimum_unique_length']+=1
                continue
            if metrics['extent_m'] < extent:
                rejected['minimum_extent']+=1
                continue
            proposals.append((route,unique,metrics))
    proposals.sort(key=lambda row:(abs(row[2]['length_m']-target),-row[1],-row[2]['extent_m']))
    capsule_budget=sum((len(route) if height_mode == 'constant' else
        sum(int(np.abs(np.rint((b-a)/grid.cell)).sum()) for a,b in zip(route,np.roll(route,-1,axis=0))))
        for route,_,_ in proposals[:64])
    evidence=dict(schema='campaign_editor_corridor_patrol_v1',success=False,seed=int(seed),
        route_topology='closed_corridor_walk_v1',min_unique_length_m=minimum,minimum_length_m=2*minimum,
        min_area_per_length_m=0.,
        minimum_extent_m=extent,target_length_m=target,static_contact_margin_m=grid.static_contact_margin_m,
        required_nav_clearance_m=grid.required,gap_m=GAP_M,start_radius_m=START_RADIUS_M,
        height_mode=height_mode,closed=True,whole_loop_constant_height_required=height_mode == 'constant',
        qualified_graph_edges=int(ex.sum()+ez.sum()),component_count=len(components),
        component_search_budget=64,proposal_count=len(proposals),exact_candidate_budget=64,
        capsule_check_budget=capsule_budget,exact_candidates=0,
        simplification=dict(requested_tolerance_m=tolerance,applied='exact_integer_collinear_only'),
        bounded_search=True,support_scope='caller-qualified raster cell-square complete-capsule proxy')
    for route,unique,metrics in proposals[:64]:
        evidence['exact_candidates']+=1
        support,reason=_closed_support(route,grid,height_mode)
        if reason:
            rejected[reason]+=1
            continue
        if route_filter is not None and not route_filter(route,support):
            rejected['additional_route_constraint']+=1
            continue
        evidence.update(metrics,support=support,success=True,unique_spatial_length_m=unique,
            area_m2=0.,area_per_length_m=0.,capsule_checks=grid.capsule_checks,rejections=dict(rejected),
            open_path_waypoint_count=len(route)//2+1,dense_edge_count=len(support.get('dense_edges',[])))
        return route,evidence
    evidence.update(shortfall='no_qualified_corridor_walk_in_bounded_search',capsule_checks=grid.capsule_checks,rejections=dict(rejected))
    return None,evidence
