"""Bounded CPU routing on qualified floor rasters, without simulator imports.

The raster is a caller-qualified support proxy, not a new physical certificate.
No missing support, clearance, height or route-length gate is relaxed when a
scene has insufficient room. Returned routes omit a repeated final waypoint;
callers must use closed-loop playback and preserve the supplied floor heights.
"""
from __future__ import annotations

from collections import Counter, deque
import math

import numpy as np


GAP_M = 0.12
FLATNESS_M = 0.03
START_RADIUS_M = 0.35


def _points(value, name, minimum=1):
    out = np.asarray(value, dtype=float)
    if out.ndim != 2 or out.shape[1] != 2 or len(out) < minimum or not np.isfinite(out).all():
        raise ValueError(f"{name} must contain finite X/Z pairs")
    return out


def _point_segment(points, a, b):
    delta = b - a
    squared = np.sum(delta * delta, axis=-1)
    numerator = np.sum((points - a) * delta, axis=-1)
    t = np.divide(numerator, squared,
                  out=np.zeros_like(numerator, dtype=float), where=squared > 0)
    return np.linalg.norm(points - (a + np.clip(t, 0, 1)[..., None] * delta), axis=-1)


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _segment_distances(a, b, c, d):
    """Distances from batches of segments a/b to one segment c/d."""
    a, b = np.asarray(a), np.asarray(b)
    result = np.minimum.reduce((_point_segment(c, a, b), _point_segment(d, a, b),
                                _point_segment(a, c, d), _point_segment(b, c, d)))
    ab, cd = b - a, d - c
    ca, da = _cross(ab, c - a), _cross(ab, d - a)
    ac, bc = _cross(cd, a - c), _cross(cd, b - c)
    intersects = (((ca <= 0) & (da >= 0)) | ((ca >= 0) & (da <= 0)))
    intersects &= (((ac <= 0) & (bc >= 0)) | ((ac >= 0) & (bc <= 0)))
    # Collinear disjoint segments must retain their positive endpoint distance.
    overlaps = (np.maximum(np.minimum(a, b), np.minimum(c, d)) <=
                np.minimum(np.maximum(a, b), np.maximum(c, d))).all(axis=-1)
    return np.where(intersects & overlaps, 0., result)


def _segments(route, closed=True):
    if len(route) == 1:
        return [(route[0], route[0])]
    result = list(zip(route[:-1], route[1:]))
    if closed and len(route) > 2 and not np.array_equal(route[-1], route[0]):
        result.append((route[-1], route[0]))
    return result


def _shift(array, offset, fill):
    """out[i,j] = array[i+offset[0],j+offset[1]], with explicit padding."""
    result = np.full(array.shape, fill, dtype=array.dtype)
    source, target = [], []
    for size, delta in zip(array.shape, offset):
        if abs(delta) >= size:
            return result
        source.append(slice(max(0, delta), min(size, size + delta)))
        target.append(slice(max(0, -delta), min(size, size - delta)))
    result[tuple(target)] = array[tuple(source)]
    return result


class _Grid:
    def __init__(self, data, radius, start, occupied, *, static_contact_margin_m=GAP_M):
        self.origin = np.asarray(data['origin'], float)
        self.cell = float(np.asarray(data['cell']))
        if self.origin.shape != (2,) or not np.isfinite(self.origin).all() or not math.isfinite(self.cell) or self.cell <= 0:
            raise ValueError('invalid grid origin/cell')
        self.nav = np.asarray(data['nav'], bool)
        if self.nav.ndim != 2 or not all(self.nav.shape):
            raise ValueError('nav must be a nonempty two-dimensional grid')
        self.shape = self.nav.shape
        self.floor = np.asarray(data['floor_supported'], bool)
        self.nav_y = np.asarray(data['nav_y'], float)
        self.support_y = np.asarray(data['support_y'], float)
        self.distance = np.asarray(data['nav_distance'], float)
        for name in ('floor', 'nav_y', 'support_y', 'distance'):
            if getattr(self, name).shape != self.shape:
                raise ValueError('inconsistent support grid: ' + name)
        self.static_contact_margin_m = float(static_contact_margin_m)
        if not math.isfinite(self.static_contact_margin_m) or self.static_contact_margin_m < 0:
            raise ValueError('static_contact_margin_m must be finite and nonnegative')
        self.radius, self.start, self.occupied = radius, start, occupied
        self.half_diagonal = self.cell / math.sqrt(2)
        self.coverage = radius + self.half_diagonal
        self.required = radius + self.static_contact_margin_m + self.half_diagonal + self.cell / 8
        self.finite = np.isfinite(self.nav_y) & np.isfinite(self.support_y)
        self.base = self.nav & self.floor & self.finite
        self.indices = np.indices(self.shape).transpose(1, 2, 0)
        self.world = self.origin + self.indices * self.cell
        self.capsule_checks = 0

    def separation_mask(self, a, b):
        valid = _point_segment(self.start, a, b) > self.radius + START_RADIUS_M + GAP_M
        for route, radius, closed in self.occupied:
            for c, d in _segments(route, closed):
                valid &= _segment_distances(a, b, c, d) > self.radius + radius + GAP_M
        return valid

    def edge_mask(self, direction):
        """Qualify every unit cardinal edge with raster shifts, not Python scans.

        Integer cardinal edges have only their endpoint cells in the original
        dense nearest-cell centerline sampling. Capsule support still includes
        every cell square touched by the complete radius-expanded edge.
        """
        direction = np.asarray(direction, int)
        q = self.coverage / self.cell
        lo = np.floor(np.minimum(0, direction) - q).astype(int)
        hi = np.ceil(np.maximum(0, direction) + q).astype(int)
        valid = np.isfinite(self.distance) & (self.distance > self.required)
        valid &= _shift(valid, direction, False)
        ones = np.ones(self.shape, bool)
        valid &= _shift(ones, lo, False) & _shift(ones, hi, False)
        smin, nmin = np.full(self.shape, np.inf), np.full(self.shape, np.inf)
        smax, nmax = np.full(self.shape, -np.inf), np.full(self.shape, -np.inf)
        for x in range(lo[0], hi[0] + 1):
            for z in range(lo[1], hi[1] + 1):
                offset = np.array([x, z])
                if float(_point_segment(offset, np.zeros(2), direction)) > q:
                    continue
                valid &= _shift(self.base, offset, False)
                s = _shift(self.support_y, offset, np.nan)
                n = _shift(self.nav_y, offset, np.nan)
                smin, smax = np.minimum(smin, s), np.maximum(smax, s)
                nmin, nmax = np.minimum(nmin, n), np.maximum(nmax, n)
        valid &= (smax - smin <= FLATNESS_M) & (nmax - nmin <= FLATNESS_M)
        valid &= self.separation_mask(self.world, self.world + direction * self.cell)
        return valid

    def capsule(self, a, b):
        """Original continuous capsule support gate, including boundary padding."""
        self.capsule_checks += 1
        route = np.asarray([a, b])
        lo = np.floor((route.min(0) - self.coverage - self.origin) / self.cell).astype(int)
        hi = np.ceil((route.max(0) + self.coverage - self.origin) / self.cell).astype(int)
        if np.any(lo < 0) or np.any(hi >= self.shape):
            return None, 'grid_boundary'
        indices = np.stack(np.meshgrid(np.arange(lo[0], hi[0] + 1),
                                      np.arange(lo[1], hi[1] + 1), indexing='ij'), -1).reshape(-1, 2)
        points = self.origin + indices * self.cell
        indices = indices[_point_segment(points, a, b) <= self.coverage]
        keys = tuple(indices.T)
        if not np.all(self.nav[keys] & self.floor[keys]):
            return None, 'unsupported_capsule'
        support, nav = self.support_y[keys], self.nav_y[keys]
        if not np.isfinite(support).all() or not np.isfinite(nav).all():
            return None, 'unknown_height'
        if np.ptp(support) > FLATNESS_M or np.ptp(nav) > FLATNESS_M:
            return None, 'uneven_capsule'
        count = max(2, math.ceil(np.linalg.norm(b - a) / (self.cell / 4)) + 1)
        samples = np.linspace(a, b, count)
        samples_i = np.rint((samples - self.origin) / self.cell).astype(int)
        distances = self.distance[tuple(samples_i.T)]
        if not np.isfinite(distances).all() or not np.all(distances > self.required):
            return None, 'wall_clearance'
        if not bool(self.separation_mask(a, b)):
            return None, 'start_or_pair_clearance'
        return {'support_min_y': float(support.min()), 'support_max_y': float(support.max()),
                'nav_min_y': float(nav.min()), 'nav_max_y': float(nav.max()),
                'covered_cells': len(indices), '_support': support, '_nav': nav}, None


def _simplify(route):
    """Remove only exactly collinear forward grid steps, never cut corners."""
    prev, following = route - np.roll(route, 1, axis=0), np.roll(route, -1, axis=0) - route
    keep = (_cross(prev, following) != 0) | (np.sum(prev * following, axis=1) <= 0)
    return route[keep]


def _densify_cardinal(route, grid):
    """Restore unit-grid steps so each waypoint can carry measured floor Y.

    Geometric simplicity was already checked on the simplified proposal. This
    only subdivides those same segments; it creates no new chord or crossing.
    """
    indices = np.rint((route - grid.origin) / grid.cell).astype(int)
    dense = []
    for a, b in _segments(indices):
        delta = b - a
        if np.count_nonzero(delta) != 1:
            raise ValueError('floor-following proposals must have nonzero cardinal edges')
        count = int(np.abs(delta).sum())
        dense.append(a + np.arange(count)[:, None] * np.sign(delta))
    return grid.origin + np.concatenate(dense) * grid.cell


def _sparse_support_checks(route, grid):
    """Check local swept capsules while retaining only authored XZ turns.

    Each local interval carries linear Y from the original sparse endpoints.
    Comparing both interval endpoint heights with all covered support cells
    bounds every interpolated height over that complete interval capsule.
    """
    supports = []
    for edge_index, (a, b) in enumerate(_segments(route)):
        indices = np.rint((np.array([a, b]) - grid.origin) / grid.cell).astype(int)
        heights = grid.support_y[tuple(indices.T)]
        count = int(np.abs(indices[1] - indices[0]).sum())
        samples = np.linspace(a, b, count + 1)
        ys = np.linspace(*heights, count + 1)
        for local_index, (c, d) in enumerate(zip(samples[:-1], samples[1:])):
            support, reason = grid.capsule(c, d)
            if reason:
                return None, reason
            residual = float(np.max(np.abs(
                ys[local_index:local_index + 2, None] - support['_support'][None, :])))
            if residual > FLATNESS_M:
                return None, 'sparse_support_interpolation_residual'
            support.update(sparse_edge_index=edge_index,
                           edge_fraction=[local_index / count, (local_index + 1) / count],
                           interpolation_residual_m=residual)
            supports.append(support)
    return supports, None


def _geometry(route):
    delta = np.roll(route, -1, axis=0) - route
    length = float(np.linalg.norm(delta, axis=1).sum())
    span = np.ptp(route, axis=0)
    # Use two actual route points, not an unvisited bounding-box diagonal.
    extent = float(np.sqrt(np.max(np.sum((route[:, None] - route[None, :]) ** 2, axis=-1))))
    # Translation avoids losing the small area of a distant-world-coordinate loop.
    local = route - route[0]
    area = abs(float(_cross(local, np.roll(local, -1, axis=0)).sum())) / 2
    return {'length_m': length, 'extent_m': extent, 'span_xz_m': span.tolist(), 'area_m2': area}


def _simple(route):
    if len(route) < 3 or len(np.unique(route, axis=0)) != len(route):
        return False
    edges = list(_segments(route))
    for i, (a, b) in enumerate(edges):
        for j in range(i + 2, len(edges)):
            if i == 0 and j == len(edges) - 1:
                continue
            if float(_segment_distances(a, b, *edges[j])) <= 0:
                return False
    return True


def _simplify_supported(route, grid, tolerance, mode, minimum, extent, area, stats, min_area_per_length_m=0.):
    """Remove small bends only, bounding drift against the original subchain.

    Every shortcut retains its original endpoint vertices. The maximum distance
    of all original subchain vertices to the chord bounds the whole polyline,
    since distance to a segment is convex on each original straight edge.
    Independent shortcut budgets never consume final candidate capsule checks.
    """
    original = route.copy()
    retained = list(range(len(route)))
    original_ranges = None
    if mode == 'constant':
        if grid.capsule_checks + len(route) > 4096:
            stats['budget_exhausted'] = True
            return route
        bounds = []
        for a, b in _segments(route):
            proof, reason = grid.capsule(a, b)
            if reason:
                return route
            bounds.append(proof)
        original_ranges = {key: (min(p[low] for p in bounds), max(p[high] for p in bounds))
            for key, low, high in (('support', 'support_min_y', 'support_max_y'), ('nav', 'nav_min_y', 'nav_max_y'))}
    changed = True
    while changed and len(retained) > 3:
        changed = False
        for position in range(len(retained)):
            if stats['shortcut_checks'] >= 256 or grid.capsule_checks >= 4096:
                stats['budget_exhausted'] = True
                return original[retained]
            left, right = retained[position-1], retained[(position+1) % len(retained)]
            chain = np.arange(left, left + (right-left) % len(original) + 1) % len(original)
            a, b = original[left], original[right]
            if np.max(_point_segment(original[chain], a, b)) > tolerance:
                continue
            proposed = original[retained[:position]+retained[position+1:]]
            metrics = _geometry(proposed)
            if (metrics['length_m'] < minimum or metrics['extent_m'] < extent or
                    metrics['area_m2'] < area or metrics['area_m2'] < min_area_per_length_m*metrics['length_m'] or not _simple(proposed)):
                continue
            stats['shortcut_checks'] += 1
            needed = int(np.abs(np.rint((b-a)/grid.cell)).sum()) if mode == 'sparse_follow_support_y_v2' else 1
            if grid.capsule_checks + needed > 4096:
                stats['budget_exhausted'] = True
                return original[retained]
            if mode == 'sparse_follow_support_y_v2':
                _, reason = _sparse_support_checks(np.asarray([a,b]), grid)
            else:
                proof, reason = grid.capsule(a,b)
                if reason is None and any(proof[key+'_min_y'] < low or proof[key+'_max_y'] > high
                                          for key, (low,high) in original_ranges.items()):
                    reason = 'shortcut_changes_constant_height_envelope'
            if reason:
                stats['rejections'][reason] = stats['rejections'].get(reason, 0)+1
                continue
            del retained[position]
            stats['vertices_removed'] += 1
            changed = True
            break
    return original[retained]


def _longest_true_run(mask, axis):
    """Maximum uninterrupted cardinal edge run, with no graph approximation."""
    rows = np.moveaxis(np.asarray(mask, bool), axis, 0)
    indices = np.arange(1, rows.shape[0]+1).reshape((-1,)+(1,)*(rows.ndim-1))
    last_false = np.maximum.accumulate(np.where(rows, 0, indices), axis=0)
    return int(np.max(np.where(rows, indices-last_false, 0), initial=0))


def _rectangle_candidates(grid, ex, ez, minimum, target, rng=None, limit=512,
                          *, min_extent_m=0., min_area_m2=0., stats=None, min_area_per_length_m=0.):
    """Enumerate every axis rectangle in the bounded perimeter range.

    For each integer size, prefix arrays test *all* lower-left coordinates at
    once, including isolated off-origin components. Only the best ``limit``
    proposals are retained, ranked by target-distance, area and coordinates.
    Working memory is O(grid cells + retained proposals), never the number of
    all rectangles. ``rng`` remains an unused compatibility argument for audit
    tools; axis enumeration is independent of random draws.
    """
    if stats is None:
        stats = {}
    stats.update(strategy='all_axis_rectangles_vectorized_topk_v1', limit=int(limit),
                 dimensions_evaluated=0, graph_qualified_rectangles=0,
                 proposals_retained=0, maximum_perimeter_m=float(target * 1.5),
                 min_area_per_length_m=float(min_area_per_length_m), area_per_length_dimensions_rejected=0)
    px = np.pad(np.cumsum(~ex, axis=0), ((1, 0), (0, 0)))
    pz = np.pad(np.cumsum(~ez, axis=1), ((0, 0), (1, 0)))
    max_dx, max_dz = _longest_true_run(ex, 0), _longest_true_run(ez, 1)
    stats.update(maximum_true_run_x=max_dx, maximum_true_run_z=max_dz,
                 dimension_run_pruning='Exact necessary full-side edge-run bounds',
                 size_pairs_before_run_bounds=0, size_pairs_after_run_bounds=0,
                 size_pairs_pruned_by_run_bounds=0)
    if not max_dx or not max_dz:
        return
    nx, nz = grid.shape
    maximum_sum = math.floor(target * 1.5 / (2 * grid.cell))
    minimum_sum = max(2, math.ceil(minimum / (2 * grid.cell)))
    def size_pairs(xbound, zbound):
        return sum(max(0, min(zbound, maximum_sum-dx)-max(1, minimum_sum-dx)+1)
                   for dx in range(1, min(xbound, maximum_sum-1)+1))
    stats['size_pairs_before_run_bounds'] = size_pairs(nx-1, nz-1)
    stats['size_pairs_after_run_bounds'] = size_pairs(min(nx-1,max_dx), min(nz-1,max_dz))
    stats['size_pairs_pruned_by_run_bounds'] = stats['size_pairs_before_run_bounds']-stats['size_pairs_after_run_bounds']
    dimensions = []
    for dx in range(1, min(nx - 1, max_dx, maximum_sum - 1) + 1):
        for dz in range(max(1, minimum_sum - dx), min(nz - 1, max_dz, maximum_sum - dx) + 1):
            perimeter = 2 * (dx + dz) * grid.cell
            area = dx * dz * grid.cell ** 2
            if area < min_area_per_length_m * perimeter:
                stats['area_per_length_dimensions_rejected'] += 1
                continue
            if math.hypot(dx, dz) * grid.cell >= min_extent_m and area >= min_area_m2:
                dimensions.append((abs(perimeter - target), -area, dx, dz))
    dimensions.sort()
    retained = []
    for _, _, dx, dz in dimensions:
        stats['dimensions_evaluated'] += 1
        wx, wz = nx - dx, nz - dz
        valid = px[dx:nx, :wz] == px[:wx, :wz]
        valid &= px[dx:nx, dz:nz] == px[:wx, dz:nz]
        valid &= pz[:wx, dz:nz] == pz[:wx, :wz]
        valid &= pz[dx:nx, dz:nz] == pz[dx:nx, :wz]
        stats['graph_qualified_rectangles'] += int(valid.sum())
        if len(retained) >= limit:
            continue
        # Row-wise extraction avoids allocating coordinates for every passing
        # rectangle on large open grids when only a small top-k is retained.
        for x in np.flatnonzero(valid.any(axis=1)):
            for z in np.flatnonzero(valid[x])[:limit - len(retained)]:
                retained.append(np.array([[x, z], [x + dx, z],
                                          [x + dx, z + dz], [x, z + dz]]))
            if len(retained) >= limit:
                break
    stats['proposals_retained'] = len(retained)
    yield from retained


def _graph_candidates(grid, ex, ez, rng, limit=192):
    """Bounded simple fundamental cycles supplement rectangular room circuits."""
    nx, nz = grid.shape
    adjacency = {}
    edges = []
    for mask, step in ((ex, nz), (ez, 1)):
        for x, z in np.argwhere(mask):
            a = int(x * nz + z)
            b = a + step
            adjacency.setdefault(a, []).append(b)
            adjacency.setdefault(b, []).append(a)
            edges.append((a, b))
    parent, depth = {}, {}
    roots = list(adjacency)
    rng.shuffle(roots)
    for root in roots:
        if root in parent:
            continue
        parent[root], depth[root] = root, 0
        queue = deque([root])
        while queue:
            a = queue.popleft()
            neighbors = adjacency[a].copy()
            rng.shuffle(neighbors)
            for b in neighbors:
                if b not in parent:
                    parent[b], depth[b] = a, depth[a] + 1
                    queue.append(b)
    alternatives = [(a, b) for a, b in edges if parent[a] != b and parent[b] != a]
    rng.shuffle(alternatives)
    for a, b in alternatives[:limit]:
        left, right = [a], [b]
        while depth[left[-1]] > depth[right[-1]]:
            left.append(parent[left[-1]])
        while depth[right[-1]] > depth[left[-1]]:
            right.append(parent[right[-1]])
        while left[-1] != right[-1]:
            left.append(parent[left[-1]])
            right.append(parent[right[-1]])
        ids = left + right[-2::-1]
        yield np.array([[node // nz, node % nz] for node in ids])


def _split_face_walk(nodes):
    """Split articulation/bridge repeats into genuinely simple closed cycles."""
    if not nodes:
        return
    stack, positions = [], {}
    for node in [*nodes, nodes[0]]:
        if node in positions:
            index = positions[node]
            if len(stack) - index >= 3:
                yield stack[index:].copy()
            for removed in stack[index + 1:]:
                del positions[removed]
            del stack[index + 1:]
        else:
            positions[node] = len(stack)
            stack.append(node)


def _boundary_candidates(grid, ex, ez, minimum, target, extent_min, area_min,
                         *, limit=192, stats=None, min_area_per_length_m=0.):
    """Deterministic planar half-edge faces, including every outer boundary.

    Cardinal edges do not cross. Turning consistently at each directed edge
    visits both bounded faces and outer faces in O(graph edges). Repeated
    articulation vertices are split, so several tiny lobes cannot masquerade
    as one long patrol. Only qualifying geometric cycles are retained; exact
    support and separation validation still happens in the common final gate.
    """
    if stats is None:
        stats = {}
    stats.update(strategy='planar_half_edge_split_faces_v1', faces_traversed=0,
                 simple_cycles=0, qualifying_geometry_cycles=0, proposals_retained=0,
                 min_area_per_length_m=float(min_area_per_length_m), area_per_length_cycles_rejected=0)
    nz = grid.shape[1]
    adjacency = {}
    # Counterclockwise directions: +X, +Z, -X, -Z.
    for mask, step, direction in ((ex, nz, 0), (ez, 1, 1)):
        for x, z in np.argwhere(mask):
            a = int(x * nz + z)
            b = a + step
            adjacency.setdefault(a, []).append((direction, b))
            adjacency.setdefault(b, []).append((direction + 2, a))
    neighbors = {a: [b for _, b in sorted(entries)] for a, entries in adjacency.items()}
    visited, proposals, seen_cycles = set(), [], set()
    for start in sorted(neighbors):
        for end in neighbors[start]:
            if (start, end) in visited:
                continue
            a, b, walk = start, end, []
            while (a, b) not in visited:
                visited.add((a, b))
                walk.append(a)
                around = neighbors[b]
                a, b = b, around[(around.index(a) - 1) % len(around)]
            if (a, b) != (start, end):
                continue
            stats['faces_traversed'] += 1
            for cycle in _split_face_walk(walk):
                stats['simple_cycles'] += 1
                if len(cycle) * grid.cell < minimum:
                    continue
                indices = _simplify(np.array([[node // nz, node % nz] for node in cycle]))
                route = grid.origin + indices * grid.cell
                metrics = _geometry(route)
                if metrics['area_m2'] < min_area_per_length_m * metrics['length_m']:
                    stats['area_per_length_cycles_rejected'] += 1
                    continue
                if (metrics['length_m'] < minimum or metrics['extent_m'] < extent_min or
                        metrics['area_m2'] < area_min):
                    continue
                key = tuple(sorted(map(tuple, indices.tolist())))
                if key in seen_cycles:
                    continue
                seen_cycles.add(key)
                stats['qualifying_geometry_cycles'] += 1
                proposals.append((abs(metrics['length_m'] - target), -metrics['area_m2'], key, indices))
    proposals.sort(key=lambda item: item[:3])
    stats['proposals_retained'] = min(len(proposals), limit)
    for *_, indices in proposals[:limit]:
        yield indices


def plan_route(grid_data, radius, start_xz, occupied_routes, min_length_m,
               target_length_m, seed, *, min_extent_m=None, min_area_m2=None,
               height_mode='constant', route_filter=None, simplify_tolerance_m=0.,
               static_contact_margin_m=GAP_M, min_area_per_length_m=0.):
    """Return ``(closed_route_xz, evidence)`` or ``(None, explicit_shortfall)``.

    ``grid_data`` uses the original support.npz arrays (origin, cell, nav,
    nav_y, nav_distance, support_y, floor_supported). Occupied entries contain
    ``route`` (N x 2), ``radius`` and optional ``closed`` (default True). Human
    minimums >=4 m default to 1.5 m extent/.5 m² area; smaller-object minimums
    use .5 m extent/.05 m² area. Explicit keyword limits may override defaults.
    ``constant`` preserves the original whole-loop .03 m absolute-height band.
    ``follow_support_y_v1`` returns unit-grid waypoints and their actual support
    heights; every local body capsule must still pass the same .03 m gate, but
    a whole circuit can follow gradual terrain. The caller must encode those
    support heights into actor trajectories rather than use one median floor.
    ``sparse_follow_support_y_v2`` retains only turn waypoints (including optional diagonal shortcuts). Dense
    complete-body capsules are evidence only; endpoint Y interpolation must
    remain within .03 m of every support cell in each dense interval capsule.
    ``min_area_per_length_m`` optionally requires area >= value * perimeter,
    rejecting thin go/return loops before rectangular proposal retention.
    ``static_contact_margin_m`` separates static boundary contact padding from
    the unchanged .12 m actor/actor and actor/start gap. Its legacy default is
    .12 m; callers must declare any alternate recipe explicitly.
    ``simplify_tolerance_m`` optionally removes small bends, retaining full
    support, start/pair clearance and geometry gates. Drift is bounded against
    every original subchain, not accumulated per deletion. The default zero
    preserves legacy behavior; dense v1 does not support this option.
    Search is bounded and deterministic for a seed. A shortfall is an incomplete
    bounded search result, never a certificate that no feasible loop exists.
    """
    radius, minimum, target = float(radius), float(min_length_m), float(target_length_m)
    area_per_length_min = float(min_area_per_length_m)
    if not math.isfinite(area_per_length_min) or area_per_length_min < 0:
        raise ValueError('min_area_per_length_m must be finite and nonnegative')
    tolerance = float(simplify_tolerance_m)
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('simplify_tolerance_m must be finite and nonnegative')
    if tolerance > 0 and height_mode == 'follow_support_y_v1':
        raise ValueError('simplification requires constant or sparse v2 height mode')
    if route_filter is not None and not callable(route_filter):
        raise ValueError('route_filter must be callable')
    if height_mode not in ('constant', 'follow_support_y_v1', 'sparse_follow_support_y_v2'):
        raise ValueError('unsupported route height_mode')
    extent_min = float(min_extent_m if min_extent_m is not None else (1.5 if minimum >= 4 else .5))
    area_min = float(min_area_m2 if min_area_m2 is not None else (.5 if minimum >= 4 else .05))
    if not all(math.isfinite(v) for v in (radius, minimum, target, extent_min, area_min)) or radius < 0 or minimum <= 0 or target < minimum or extent_min <= 0 or area_min <= 0:
        raise ValueError('invalid radius, minimum/target length or minimum extent')
    start = np.asarray(start_xz, float)
    if start.shape != (2,) or not np.isfinite(start).all():
        raise ValueError('start_xz must be one finite X/Z pair')
    occupied = []
    for item in occupied_routes:
        old_radius = float(item['radius'])
        if not math.isfinite(old_radius) or old_radius < 0:
            raise ValueError('invalid occupied radius')
        occupied.append((_points(item['route'], 'occupied route'), old_radius, bool(item.get('closed', True))))
    grid = _Grid(grid_data, radius, start, occupied, static_contact_margin_m=static_contact_margin_m)
    shortcut_grid = _Grid(grid_data, radius, start, occupied, static_contact_margin_m=static_contact_margin_m) if tolerance > 0 else None
    simplify_stats = dict(tolerance_m=tolerance, shortcut_checks=0, shortcut_check_budget=256,
        capsule_check_budget=4096, vertices_removed=0, budget_exhausted=False, rejections={})
    rng = np.random.default_rng(seed)
    ex, ez = grid.edge_mask((1, 0)), grid.edge_mask((0, 1))
    rejected, candidates, checked = Counter(), [], 0
    seen = set()
    rectangle_stats, boundary_stats = {}, {}
    for source, certified_simple in ((_rectangle_candidates(grid, ex, ez, minimum, target,
                                        min_extent_m=extent_min, min_area_m2=area_min,
                                        stats=rectangle_stats, min_area_per_length_m=area_per_length_min), False),
                   (_boundary_candidates(grid, ex, ez, minimum, target, extent_min,
                                         area_min, stats=boundary_stats, min_area_per_length_m=area_per_length_min), True),
                   (_graph_candidates(grid, ex, ez, rng), False)):
        for indices in source:
            indices = _simplify(indices)
            route = grid.origin + indices * grid.cell
            metrics = _geometry(route)
            checked += 1
            if metrics['area_m2'] <= 0 or (not certified_simple and not _simple(route)):
                rejected['non_simple_or_zero_area'] += 1
                continue
            # Canonical vertex set removes repeated search discoveries without
            # treating a different traversal as additional length.
            key = tuple(sorted(map(tuple, indices.tolist())))
            if key in seen:
                continue
            seen.add(key)
            if metrics['extent_m'] < extent_min:
                rejected['minimum_extent'] += 1
            if metrics['area_m2'] < area_min:
                rejected['minimum_area'] += 1
            if metrics['area_m2'] < area_per_length_min * metrics['length_m']:
                rejected['minimum_area_per_length'] += 1
            candidates.append((route, metrics))
    # Prefer target proximity and area, then shorter simple circuits. Full
    # capsule scans are bounded independently of the number of graph cells.
    candidates.sort(key=lambda item: (item[1]['length_m'] < minimum or
                    item[1]['extent_m'] < extent_min or item[1]['area_m2'] < area_min or
                    item[1]['area_m2'] < area_per_length_min * item[1]['length_m'],
                    abs(item[1]['length_m'] - target), -item[1]['area_m2']))
    best, best_metrics, accepted = None, None, None
    exact_candidates = 0
    # Legacy modes retain their exact budget. Sparse mode budgets complete
    # candidates in advance, so long circuits cannot be cut off at 512 cells.
    # At most 64 ranked candidates, each with length/cell local capsules.
    capsule_budget = 512
    if height_mode == 'sparse_follow_support_y_v2':
        capsule_budget = max(512, sum(int(round(item[1]['length_m'] / grid.cell))
                                      for item in candidates[:64]))
    for route, metrics in candidates:
        if exact_candidates >= 64 or grid.capsule_checks >= capsule_budget:
            break
        exact_candidates += 1
        if tolerance > 0:
            route = _simplify_supported(route, shortcut_grid, tolerance, height_mode,
                                        minimum, extent_min, area_min, simplify_stats, area_per_length_min)
            metrics = _geometry(route)
        if height_mode == 'follow_support_y_v1':
            route = _densify_cardinal(route, grid)
        supports = []
        reason = None
        if height_mode == 'sparse_follow_support_y_v2':
            supports, reason = _sparse_support_checks(route, grid)
        else:
            for a, b in _segments(route):
                if grid.capsule_checks >= capsule_budget:
                    reason = 'capsule_check_budget'
                    break
                support, reason = grid.capsule(a, b)
                if reason:
                    break
                supports.append(support)
        if reason:
            rejected[reason] += 1
            continue
        if supports:
            smin = min(s['support_min_y'] for s in supports)
            smax = max(s['support_max_y'] for s in supports)
            nmin = min(s['nav_min_y'] for s in supports)
            nmax = max(s['nav_max_y'] for s in supports)
            if height_mode == 'constant' and (smax - smin > FLATNESS_M or nmax - nmin > FLATNESS_M):
                rejected['whole_loop_uneven'] += 1
                continue
            if best_metrics is None or metrics['length_m'] > best_metrics['length_m']:
                best, best_metrics = route, metrics
            if metrics['length_m'] < minimum:
                rejected['minimum_length'] += 1
                continue
            if (metrics['extent_m'] < extent_min or metrics['area_m2'] < area_min or
                    metrics['area_m2'] < area_per_length_min * metrics['length_m']):
                continue
            indices = np.rint((route - grid.origin) / grid.cell).astype(int)
            all_s = np.concatenate([s.pop('_support') for s in supports])
            all_n = np.concatenate([s.pop('_nav') for s in supports])
            accepted = {'nav_y': grid.nav_y[tuple(indices.T)].tolist(),
                        'endpoint_support_y': grid.support_y[tuple(indices.T)].tolist(),
                        'support_y': float(np.median(all_s)),
                        'visual_nav_offset_m': float(np.median(all_s - all_n)),
                        'support_range_m': smax - smin, 'nav_range_m': nmax - nmin,
                        'height_mode': height_mode,
                        'static_contact_margin_m': grid.static_contact_margin_m,
                        'local_flatness_m': FLATNESS_M,
                        'max_local_support_range_m': max(s['support_max_y'] - s['support_min_y'] for s in supports),
                        'max_local_nav_range_m': max(s['nav_max_y'] - s['nav_min_y'] for s in supports),
                        'whole_loop_constant_height_required': height_mode == 'constant',
                        'edges': supports, 'closing_edge_checked': True}
            if height_mode in ('follow_support_y_v1', 'sparse_follow_support_y_v2'):
                accepted.update(floor_following_residual_bound_m=FLATNESS_M,
                    floor_following_residual_scope='Interpolated endpoint support height versus all support cells in each local complete body capsule; caller-qualified raster proxy, not exact mesh/skin contact.')
            if height_mode == 'sparse_follow_support_y_v2':
                accepted.update(dense_edges=accepted.pop('edges'),
                    dense_validation_waypoint_count=len(supports),
                    sparse_waypoint_count=len(route),
                    max_floor_following_residual_m=max(s['interpolation_residual_m'] for s in supports),
                    validation_spacing_m=grid.cell)
            # An optional authoring constraint may reject an otherwise fully
            # qualified route (for example, continuous-time crowd separation).
            # It cannot bypass support, physical clearance or minimum geometry.
            if route_filter is not None and not route_filter(route, accepted):
                rejected['additional_route_constraint'] += 1
                accepted = None
                continue
            best, best_metrics = route, metrics
            break
    evidence = {'schema': 'campaign_editor_route_plan_v1', 'success': accepted is not None,
                'seed': int(seed), 'closed': True, 'minimum_length_m': minimum,
                'target_length_m': target, 'minimum_extent_m': extent_min,
                'minimum_area_m2': area_min, 'min_area_per_length_m': area_per_length_min,
                'height_mode': height_mode, 'local_flatness_m': FLATNESS_M,
                'additional_route_constraint': route_filter is not None,
                'whole_loop_constant_height_required': height_mode == 'constant',
                'dense_edge_count': len(best) if accepted is not None and height_mode == 'follow_support_y_v1' else 0,
                'gap_m': GAP_M, 'start_radius_m': START_RADIUS_M,
                'static_contact_margin_m': grid.static_contact_margin_m,
                'flatness_m': FLATNESS_M, 'required_nav_clearance_m': grid.required,
                'qualified_graph_edges': int(ex.sum() + ez.sum()),
                'candidate_cycles': checked, 'unique_candidates': len(candidates),
                'exact_candidates': exact_candidates, 'capsule_checks': grid.capsule_checks,
                'capsule_check_budget': capsule_budget,
                'proposal_strategy': rectangle_stats,
                'boundary_strategy': boundary_stats,
                'rejections': dict(rejected), 'bounded_search': True,
                'support_scope': 'caller-qualified raster cell-square capsule proxy'}
    if tolerance > 0:
        simplify_stats['capsule_checks'] = shortcut_grid.capsule_checks
        evidence['simplification'] = simplify_stats
    if accepted is not None:
        if height_mode == 'sparse_follow_support_y_v2':
            evidence['dense_edge_count'] = len(accepted['dense_edges'])
        evidence.update(best_metrics)
        evidence['area_per_length_m'] = best_metrics['area_m2']/best_metrics['length_m']
        evidence['support'] = accepted
        return best, evidence
    evidence['shortfall'] = 'no_qualified_loop_meeting_minimums_in_bounded_search'
    evidence['best_available'] = None if best is None else {
        'route': best.tolist(), **best_metrics,
        'support_start_pair_clearance_checked': True,
        'failed_minimums': [name for name, actual, limit in (
            ('length_m', best_metrics['length_m'], minimum),
            ('extent_m', best_metrics['extent_m'], extent_min),
            ('area_m2', best_metrics['area_m2'], area_min),
            ('area_per_length_m', best_metrics['area_m2']/best_metrics['length_m'], area_per_length_min)) if actual < limit]}
    return None, evidence
