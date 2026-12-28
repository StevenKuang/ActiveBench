"""Frozen approximate GS ellipsoid geometry; never equivalent to mesh GT.

Peak alpha and ellipsoid isosurface are fixed. Voxel coverage uses a conservative
closed-box quadratic minimum over 27 active sets. Numerically uncertain
ill-conditioned boundaries are occupied conservatively. Visibility
rays only add FREE before the first occupied cell; unknown remains unknown.
"""
import math
from pathlib import Path
import numpy as np
from numba import njit
from activebench.collision_proxy import UNKNOWN, FREE, OCCUPIED

RECIPE = 'gs_ellipsoid_union_v1'
VISIBILITY_CELL_CONTRACT = 'closed_supercover_v1'
FIELDS = ('x','y','z','opacity','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3')


def _read_ply(path):
    with Path(path).open('rb') as stream:
        if stream.readline() != b'ply\n':
            raise ValueError('requires PLY header')
        properties, count, vertex = [], None, False
        for _ in range(4096):
            line = stream.readline()
            if not line or len(line) > 4096:
                raise ValueError('invalid bounded PLY header')
            tokens = line.decode('ascii').strip().split()
            if tokens == ['end_header']:
                offset = stream.tell()
                break
            if not tokens or tokens[0] in ('comment','obj_info'):
                continue
            if tokens[0] == 'format':
                if tokens != ['format','binary_little_endian','1.0']:
                    raise ValueError('requires binary_little_endian PLY')
                fmt = True
            elif tokens[0] == 'element':
                if tokens[1] != 'vertex' or count is not None:
                    raise ValueError('only vertex element supported')
                count, vertex = int(tokens[2]), True
            elif tokens[0] == 'property':
                if not vertex or len(tokens) != 3 or tokens[1] not in ('float','float32'):
                    raise ValueError('requires scalar float32 properties')
                properties.append((tokens[2], '<f4'))
            else:
                raise ValueError('unsupported PLY header')
        else:
            raise ValueError('PLY header too long')
    if not locals().get('fmt') or count is None or count <= 0:
        raise ValueError('missing PLY format/vertices')
    names = [p[0] for p in properties]
    if len(set(names)) != len(names) or not set(FIELDS).issubset(names):
        raise ValueError('missing or duplicated GS properties')
    dtype = np.dtype(properties)
    if Path(path).stat().st_size != offset+count*dtype.itemsize:
        raise ValueError('PLY size does not match header')
    return np.memmap(path, mode='r', offset=offset, dtype=dtype, shape=(count,))


def _grid(states, origin, voxel):
    origin = np.asarray(origin, dtype=np.float64)
    if (not isinstance(states,np.ndarray) or states.dtype != np.uint8 or states.ndim != 3
            or not states.flags.c_contiguous or not states.flags.writeable or min(states.shape)<=0
            or np.any(states>OCCUPIED) or origin.shape!=(3,) or not np.isfinite(origin).all()
            or not np.isfinite(voxel) or voxel<=0):
        raise ValueError('invalid xyz collision grid')
    return origin


@njit(cache=False)
def _intersects(Q, low, high):
    # Exact convex quadratic minimum on a closed box, enumerating its faces.
    # Every minimizer is stationary on one of 27 free/lower/upper active sets.
    if np.all(low <= 0) and np.all(high >= 0):
        return True
    for code in range(27):
        choice, x = code, np.zeros(3)
        free = np.empty(3,dtype=np.int64)
        n = 0
        for a in range(3):
            mode = choice % 3; choice //= 3
            if mode == 0:
                free[n] = a; n += 1
            else:
                x[a] = low[a] if mode == 1 else high[a]
        if n == 3:
            continue  # Origin is outside this box.
        if n == 1:
            a = free[0]
            x[a] = -(Q[a,0]*x[0]+Q[a,1]*x[1]+Q[a,2]*x[2])/Q[a,a]
        elif n == 2:
            a,b = free[0],free[1]
            ra = -(Q[a,0]*x[0]+Q[a,1]*x[1]+Q[a,2]*x[2])
            rb = -(Q[b,0]*x[0]+Q[b,1]*x[1]+Q[b,2]*x[2])
            det = Q[a,a]*Q[b,b]-Q[a,b]*Q[b,a]
            if det <= 1e-14*Q[a,a]*Q[b,b]:
                return 2  # Ill-conditioned boundary is conservatively occupied.
            x[a] = (ra*Q[b,b]-rb*Q[a,b])/det
            x[b] = (rb*Q[a,a]-ra*Q[b,a])/det
        feasible = True
        for i in range(n):
            a = free[i]
            if x[a] < low[a]-1e-12 or x[a] > high[a]+1e-12:
                feasible = False
        if feasible and x@Q@x <= 1+1e-10:
            return True
    return False


@njit(cache=False)
def _voxelize(rows, states, origin, h, budget, dry_run=False):
    visits, added, selected, uncertain = 0, 0, 0, 0
    for row in rows:
        logit = row[3]
        alpha = 1/(1+math.exp(-logit)) if logit>=0 else math.exp(logit)/(1+math.exp(logit))
        if alpha < .10:
            continue
        selected += 1
        radius = np.exp(row[4:7])*math.sqrt(2*math.log(alpha/.05))
        q = row[7:11]/np.linalg.norm(row[7:11])
        w,x,y,z = q
        R = np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                      [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                      [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
        extent = np.sqrt((R*R)@(radius*radius))
        lo = (np.ceil((row[:3]-extent-origin)/h)-1).astype(np.int64)
        hi = np.floor((row[:3]+extent-origin)/h).astype(np.int64)
        for a in range(3):
            lo[a] = max(0,lo[a]); hi[a] = min(states.shape[a]-1,hi[a])
        volume = 1
        for a in range(3):
            volume *= max(0, hi[a]-lo[a]+1)
        if volume > budget-visits:
            raise ValueError('GS candidate voxel budget exceeded')
        if dry_run:
            visits += volume
            continue
        Q = (R/(radius*radius))@R.T
        for i in range(lo[0],hi[0]+1):
            for j in range(lo[1],hi[1]+1):
                for k in range(lo[2],hi[2]+1):
                    visits += 1
                    if visits>budget:
                        raise ValueError('GS candidate voxel budget exceeded')
                    delta = origin+h*(np.array([i,j,k])+0.5)-row[:3]
                    low = delta-h*.5
                    high = delta+h*.5
                    intersection = _intersects(Q,low,high)
                    if intersection == 2:
                        uncertain += 1
                    if intersection:
                        if states[i,j,k] != OCCUPIED:
                            added += 1
                        states[i,j,k] = OCCUPIED
    return visits,added,selected,uncertain


def voxelize_gs_ply(path, states, origin, voxel_size, *, peak_alpha_min=.10,
                      iso_alpha=.05, max_candidates=2_000_000_000):
    origin = _grid(states,origin,voxel_size)
    if peak_alpha_min != .10 or iso_alpha != .05 or type(max_candidates) is not int or max_candidates<=0:
        raise ValueError('requires fixed gs_ellipsoid_union_v1 recipe and positive budget')
    raw = _read_ply(path)
    # Validate all parameters before touching the output, including filtered splats.
    # Bounded chunks avoid loading the full raw PLY into RAM.
    for start in range(0,len(raw),65536):
        rows = np.column_stack([raw[n][start:start+65536] for n in FIELDS]).astype(np.float64)
        if (not np.isfinite(rows[:,:3]).all() or not np.isfinite(rows[:,4:]).all()
                or np.isnan(rows[:,3]).any()):
            raise ValueError('nonfinite GS parameter')
        sigma = np.exp(rows[:,4:7])
        if not np.isfinite(sigma).all() or np.any(sigma<=0) or np.any(sigma>1e12) or np.any(sigma<1e-12):
            raise ValueError('unsupported degenerate GS scale')
        if np.any(np.linalg.norm(rows[:,7:11],axis=1)<1e-12):
            raise ValueError('invalid GS quaternion')
    checked = 0
    for start in range(0,len(raw),65536):
        rows = np.column_stack([raw[n][start:start+65536] for n in FIELDS]).astype(np.float64)
        result = _voxelize(rows,states,origin,float(voxel_size),max_candidates-checked,True)
        checked += int(result[0])
    totals = np.zeros(4,dtype=np.int64)
    for start in range(0,len(raw),65536):
        rows = np.column_stack([raw[n][start:start+65536] for n in FIELDS]).astype(np.float64)
        result = _voxelize(rows,states,origin,float(voxel_size),max_candidates-int(totals[0]))
        totals += result
    return dict(recipe=RECIPE, raw_splats=len(raw), candidate_visits=int(totals[0]),
                new_occupied=int(totals[1]), selected_splats=int(totals[2]),
                numerical_uncertainty_occupied_candidates=int(totals[3]),
                negative_infinite_opacity_excluded=int(np.count_nonzero(np.isneginf(raw['opacity']))),
                positive_infinite_opacity_activated=int(np.count_nonzero(np.isposinf(raw['opacity']))),
                peak_alpha_min=.10, iso_alpha=.05, quaternion_order='wxyz_normalized',
                cell_test='closed_box_quadratic_minimum_27_active_sets_conservative_numeric_boundary',
                geometry='approximate_gaussian_ellipsoid_union_not_mesh_gt')


@njit(cache=False, inline='always')
def _closed_span(coordinate):
    nearest = round(coordinate)
    if abs(coordinate-nearest) <= 1e-10:
        return int(nearest)-1,int(nearest)
    cell = int(math.floor(coordinate))
    return cell,cell


@njit(cache=False, inline='always')
def _closed_point_occupied(states, origin, voxel, px, py, pz):
    """All closed cells containing a scalar point, without temporary arrays."""
    lx,hx = _closed_span((px-origin[0])/voxel)
    ly,hy = _closed_span((py-origin[1])/voxel)
    lz,hz = _closed_span((pz-origin[2])/voxel)
    for i in range(lx,hx+1):
        for j in range(ly,hy+1):
            for k in range(lz,hz+1):
                if (0 <= i < states.shape[0] and 0 <= j < states.shape[1]
                        and 0 <= k < states.shape[2] and states[i,j,k] == OCCUPIED):
                    return True
    return False


@njit(cache=False)
def _free(states, origin, voxel, depth, K, pose, max_depth, band, stride):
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
            # Entry is checked once. Every later current was already inspected
            # as the preceding endpoint, and this operation only adds FREE.
            if _closed_point_occupied(states,origin,voxel,
                    pose[0,3]+ray[0]*entry,pose[1,3]+ray[1]*entry,pose[2,3]+ray[2]*entry):
                counts[5] += 1
                continue
            while current < exit:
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
                if _closed_point_occupied(states,origin,voxel,
                        pose[0,3]+ray[0]*end,pose[1,3]+ray[1]*end,pose[2,3]+ray[2]*end):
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


def fuse_free_visibility(states, origin, voxel_size, depth, K, c2w_cv, *, max_depth=8., surface_band=0., ray_stride=1):
    _grid(states, origin, voxel_size)
    states, depth = np.asarray(states), np.asarray(depth)
    origin, K, pose = (np.asarray(value, dtype=np.float64) for value in (origin, K, c2w_cv))
    if states.dtype != np.uint8 or states.ndim != 3 or any(n <= 0 for n in states.shape) or not states.flags.c_contiguous:
        raise ValueError('states must be a nonempty contiguous uint8 xyz grid')
    if (origin.shape != (3,) or K.shape != (3, 3) or pose.shape != (4, 4)
            or depth.ndim != 2 or not np.isfinite(origin).all() or not np.isfinite(K).all()
            or not np.isfinite(pose).all() or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(K[2], [0., 0., 1.], atol=1e-12) or K[0, 1] != 0 or K[1, 0] != 0
            or not np.allclose(pose[3], [0., 0., 0., 1.], atol=1e-12)
            or not np.allclose(pose[:3, :3].T@pose[:3, :3], np.eye(3), atol=1e-9)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1., atol=1e-9)):
        raise ValueError('fusion requires calibrated pinhole K and finite rigid OpenCV c2w')
    if (not np.isfinite(voxel_size) or voxel_size <= 0 or not np.isfinite(max_depth) or max_depth <= 0
            or not np.isfinite(surface_band) or surface_band < 0 or type(ray_stride) is not int or ray_stride < 1):
        raise ValueError('fusion distances and integer ray stride must be positive')
    counts = _free(states, origin, float(voxel_size), np.asarray(depth, dtype=np.float64),
                   K, pose, float(max_depth), float(surface_band), ray_stride)
    result = {key: int(value) for key, value in zip(
        ('valid_rays', 'invalid_rays', 'range_clipped_rays', 'voxel_visits', 'new_free', 'occupied_stops'), counts)}
    result['visibility_cell_contract'] = VISIBILITY_CELL_CONTRACT
    result['cell_contract'] = VISIBILITY_CELL_CONTRACT
    return result

