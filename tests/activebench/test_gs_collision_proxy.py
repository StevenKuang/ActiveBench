import numpy as np
import pytest
from activebench.gs_collision_proxy import voxelize_gs_ply, fuse_free_visibility, FIELDS, _intersects


def ply(tmp_path, rows):
    p=tmp_path/'test.ply'
    header='ply\nformat binary_little_endian 1.0\nelement vertex %d\n'%len(rows)
    header+=''.join('property float '+n+'\n' for n in FIELDS)+'end_header\n'
    p.write_bytes(header.encode()+np.asarray(rows,dtype='<f4').tobytes())
    return p


def test_parameters_and_closed_cell_coverage(tmp_path):
    # Very thin ellipsoid crossing a cell despite center outside the surface.
    row=[.5,.5,.5,0.,np.log(.3),np.log(.001),np.log(.001),1,0,0,0]
    p=ply(tmp_path,[row]); a=np.zeros((10,10,10),np.uint8)
    stats=voxelize_gs_ply(p,a,[0,0,0],.1)
    assert stats['selected_splats']==1
    assert a[5,4,4]==2 and a[5,5,5]==2
    assert a[5,3,5]==0
    b=np.zeros_like(a); voxelize_gs_ply(p,b,[0,0,0],.1)
    assert np.array_equal(a,b)


def test_rotation_and_exact_intersection():
    theta=.7; R=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1]])
    Q=R@np.diag([1,10000,10000])@R.T
    # Point on rotated major axis must be covered by its small surrounding box.
    x=R[:,0]*.8
    assert _intersects(Q,x-.01,x+.01)
    assert not _intersects(Q,np.array([.8,-.8,.1]),np.array([.9,-.7,.2]))


@pytest.mark.parametrize('index,value',[(0,np.nan),(4,-1000),(7,0)])
def test_invalid_raw_fail_before_mutation(tmp_path,index,value):
    row=[.5,.5,.5,0.,-2,-2,-2,1,0,0,0]; row[index]=value
    p=ply(tmp_path,[row]); a=np.zeros((10,10,10),np.uint8)
    with pytest.raises(ValueError): voxelize_gs_ply(p,a,[0,0,0],.1)
    assert not a.any()


def test_peak_threshold(tmp_path):
    p=ply(tmp_path,[[.5,.5,.5,-3,-2,-2,-2,1,0,0,0]])
    a=np.zeros((10,10,10),np.uint8)
    assert voxelize_gs_ply(p,a,[0,0,0],.1)['selected_splats']==0
    assert not a.any()


def test_visibility_stops_at_geometry_and_invalid_stays_unknown():
    a=np.zeros((1,1,10),np.uint8); a[0,0,4]=2
    pose=np.eye(4); pose[:3,3]=[.05,.05,.05]
    K=np.eye(3)
    result=fuse_free_visibility(a,[0,0,0],.1,np.array([[.9]]),K,pose,surface_band=0)
    assert np.all(a[0,0,:4]==1) and a[0,0,4]==2 and not a[0,0,5:].any()
    assert result['occupied_stops']==1
    before=a.copy()
    for d in [np.nan,np.inf,0,-1]:
        fuse_free_visibility(a,[0,0,0],.1,np.array([[d]]),K,pose)
    assert np.array_equal(a,before)


def test_visibility_never_creates_occupied_or_clears_behind():
    a=np.zeros((1,1,10),np.uint8); pose=np.eye(4); pose[:3,3]=[.05,.05,.05]
    fuse_free_visibility(a,[0,0,0],.1,np.array([[.3]]),np.eye(3),pose)
    assert np.any(a==1) and not np.any(a==2) and not a[0,0,4:].any()


def test_extended_opacity_and_candidate_budget(tmp_path):
    rows=[[.5,.5,.5,-np.inf,-2,-2,-2,1,0,0,0],
          [.5,.5,.5,np.inf,-2,-2,-2,1,0,0,0]]
    p=ply(tmp_path,rows); a=np.zeros((10,10,10),np.uint8)
    with pytest.raises(ValueError,match='budget'):
        voxelize_gs_ply(p,a,[0,0,0],.1,max_candidates=1)
    assert not a.any()
    stats=voxelize_gs_ply(p,a,[0,0,0],.1)
    assert stats['selected_splats']==1
    assert stats['negative_infinite_opacity_excluded']==1
    assert stats['positive_infinite_opacity_activated']==1


def test_nan_opacity_rejected_and_closed_box_boundary(tmp_path):
    p=ply(tmp_path,[[.5,.5,.5,np.nan,-2,-2,-2,1,0,0,0]])
    a=np.zeros((10,10,10),np.uint8)
    with pytest.raises(ValueError,match='nonfinite'):
        voxelize_gs_ply(p,a,[0,0,0],.1)
    assert not a.any()
    Q=np.eye(3)
    assert _intersects(Q,np.array([1.,-.1,-.1]),np.array([1.1,.1,.1]))
    assert not _intersects(Q,np.array([1.01,-.1,-.1]),np.array([1.1,.1,.1]))


def cast_ray(states, start, direction):
    direction=np.asarray(direction,dtype=float); direction/=np.linalg.norm(direction)
    auxiliary=np.array([0.,0.,1.]) if abs(direction[2])<.9 else np.array([0.,1.,0.])
    x=np.cross(auxiliary,direction); x/=np.linalg.norm(x)
    y=np.cross(direction,x)
    pose=np.eye(4); pose[:3,:3]=np.column_stack([x,y,direction]); pose[:3,3]=start
    return fuse_free_visibility(states,[0,0,0],1.,np.array([[7.]]),np.eye(3),pose)


@pytest.mark.parametrize('start,direction,occupied,behind',[
    ([.5,.5,.5],[1,1,0],[1,0,0],[2,2,0]),
    ([.5,.5,.5],[1,1,1],[1,0,0],[2,2,2]),
    ([2.5,2.5,.5],[-1,-1,0],[1,2,0],[0,0,0]),
    ([1.,.5,.5],[0,1,0],[0,1,0],[1,3,0]),
    ([1.,1.,.5],[0,0,1],[0,0,1],[1,1,3]),
    ([1.,.5,.5],[1,0,0],[0,0,0],[3,0,0]),
    ([1.,1.,1.],[1,1,1],[0,0,0],[3,3,3]),
    ([1.,.5,.5],[-1,0,0],[1,0,0],[0,0,0]),
])
def test_closed_supercover_ties_parallel_and_boundary(start,direction,occupied,behind):
    a=np.zeros((5,5,5),np.uint8); a[tuple(occupied)]=2
    stats=cast_ray(a,start,direction)
    assert stats['occupied_stops']==1
    assert stats['visibility_cell_contract']=='closed_supercover_v1'
    assert a[tuple(behind)]==0
    assert a[tuple(occupied)]==2


# Frozen pre-optimization implementation for deterministic CPU differential checks.
import math
from numba import njit
from activebench.gs_collision_proxy import UNKNOWN, FREE, OCCUPIED
@njit(cache=False)
def _reference_closed_point_occupied(states, origin, voxel, point):
    """Inspect all closed cells containing a point, including tangent neighbors."""
    low = np.empty(3,dtype=np.int64)
    high = np.empty(3,dtype=np.int64)
    for a in range(3):
        coordinate = (point[a]-origin[a])/voxel
        nearest = round(coordinate)
        if abs(coordinate-nearest) <= 1e-10:
            low[a],high[a] = int(nearest)-1,int(nearest)
        else:
            low[a] = int(math.floor(coordinate)); high[a] = low[a]
    for i in range(low[0],high[0]+1):
        for j in range(low[1],high[1]+1):
            for k in range(low[2],high[2]+1):
                if (0 <= i < states.shape[0] and 0 <= j < states.shape[1]
                        and 0 <= k < states.shape[2] and states[i,j,k] == OCCUPIED):
                    return True
    return False


@njit(cache=False)
def _reference_free(states, origin, voxel, depth, K, pose, max_depth, band, stride):
    counts = np.zeros(6, dtype=np.int64)  # valid, invalid, range-clipped, visits, new-free, new-occupied
    for v in range(0, depth.shape[0], stride):
        for u in range(0, depth.shape[1], stride):
            z = depth[v, u]
            if not np.isfinite(z) or z <= 0:
                counts[1] += 1
                continue
            ray = np.empty(3, dtype=np.float64)
            cx, cy = (u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1]
            norm = math.sqrt(cx*cx+cy*cy+1.)
            for a in range(3):
                ray[a] = (pose[a, 0]*cx+pose[a, 1]*cy+pose[a, 2])/norm
            surface = z*norm
            counts[0] += 1
            clipped = surface > max_depth
            if clipped:
                counts[2] += 1
            stop = max(0., min(max_depth, surface-band))
            free_end = max(0., min(max_depth, surface-band))
            entry, exit = 0., stop
            inside = True
            for a in range(3):
                low, high = origin[a], origin[a]+states.shape[a]*voxel
                if abs(ray[a]) < 1e-15:
                    if pose[a, 3] < low or pose[a, 3] > high:
                        inside = False
                else:
                    t0, t1 = (low-pose[a, 3])/ray[a], (high-pose[a, 3])/ray[a]
                    entry, exit = max(entry, min(t0, t1)), min(exit, max(t0, t1))
            if not inside or exit <= entry:
                continue
            index = np.empty(3, dtype=np.int64)
            crossing = np.empty(3, dtype=np.float64)
            increment = np.empty(3, dtype=np.float64)
            direction = np.empty(3, dtype=np.int64)
            for a in range(3):
                coord = (pose[a, 3]+ray[a]*entry-origin[a])/voxel
                nearest = round(coord)
                cell = int(math.floor(coord))
                if ray[a] < 0 and abs(coord-nearest) <= 1e-10:
                    cell = int(nearest)-1
                index[a] = min(states.shape[a]-1, max(0,cell))
                direction[a] = 1 if ray[a] > 0 else -1
                if abs(ray[a]) < 1e-15:
                    crossing[a], increment[a] = np.inf, np.inf
                else:
                    boundary = origin[a]+(index[a]+(1 if ray[a] > 0 else 0))*voxel
                    crossing[a] = (boundary-pose[a, 3])/ray[a]
                    increment[a] = voxel/abs(ray[a])
            current = entry
            while current < exit:
                # Both endpoints inspect every adjacent closed cell. At a tied
                # crossing this includes all 2**k combinations, not only the
                # diagonal successor; parallel face/edge neighbors are included.
                if _reference_closed_point_occupied(states,origin,voxel,pose[:3,3]+ray*current):
                    counts[5] += 1
                    break
                end = min(crossing[0], crossing[1], crossing[2], exit)
                if end > current:
                    counts[3] += 1
                    previous = states[index[0], index[1], index[2]]
                    if previous == OCCUPIED:
                        counts[5] += 1
                        break
                    if end < free_end and previous == UNKNOWN:
                        states[index[0], index[1], index[2]] = FREE
                        counts[4] += 1
                if _reference_closed_point_occupied(states,origin,voxel,pose[:3,3]+ray*end):
                    counts[5] += 1
                    break
                if end >= exit:
                    break
                for a in range(3):
                    if crossing[a] <= end+1e-12:
                        index[a] += direction[a]
                        crossing[a] += increment[a]
                if (index[0] < 0 or index[0] >= states.shape[0] or index[1] < 0
                        or index[1] >= states.shape[1] or index[2] < 0 or index[2] >= states.shape[2]):
                    break
                current = end
    return counts



def test_optimized_visibility_matches_frozen_reference():
    from activebench.gs_collision_proxy import _free
    rng=np.random.default_rng(314159)
    for iteration in range(50):
        a=rng.choice(np.array([0,1,2],np.uint8),size=(7,8,6),p=[.75,.2,.05])
        b=a.copy()
        pose=np.eye(4)
        # Exact half/whole-grid origins stress faces, edges and corners.
        pose[:3,3]=rng.integers(-2,10,size=3)*.25
        direction=rng.integers(-1,2,size=3).astype(float)
        if not direction.any(): direction[2]=1
        direction/=np.linalg.norm(direction)
        aux=np.array([0.,0.,1.]) if abs(direction[2])<.9 else np.array([0.,1.,0.])
        x=np.cross(aux,direction);x/=np.linalg.norm(x)
        pose[:3,:3]=np.column_stack([x,np.cross(direction,x),direction])
        depth=rng.uniform(0,4,size=(5,6));depth[0,:4]=[0,np.inf,np.nan,-1]
        K=np.array([[3.,0,2.5],[0,3.,2.],[0,0,1.]])
        origin=np.zeros(3)
        old=_reference_free(a,origin,.25,depth,K,pose,3.,0.,1)
        new=_free(b,origin,.25,depth,K,pose,3.,0.,1)
        assert np.array_equal(old,new), iteration
        assert np.array_equal(a,b), iteration
