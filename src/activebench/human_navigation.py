"""Human-only floor routing with hard, swept-body clearance constraints.

The source NavMesh remains unchanged for the aircraft and all method adapters.
Bounds are relative to obstacles represented by that NavMesh; missing visual
geometry requires fixing the scene's navigation/collision asset separately.
"""

from collections import deque
import heapq

import numpy as np


class HumanNavigation:
    def __init__(self, pathfinder, floor, clearance, cell_size=0.1, floor_tolerance=0.2):
        if not all(np.isfinite(v) and v > 0 for v in (clearance, cell_size, floor_tolerance)):
            raise ValueError("human navigation dimensions must be positive and finite")
        self.pf = pathfinder
        self.floor = floor
        self.floor_tolerance = floor_tolerance
        self.clearance = clearance
        self.cell_size = cell_size
        lo, hi = (np.asarray(v, float) for v in pathfinder.get_bounds())
        self.origin = lo[[0, 2]]
        self.shape = tuple((np.ceil((hi - lo)[[0, 2]] / cell_size).astype(int) + 1).tolist())
        if np.prod(self.shape) > 2_000_000:
            raise ValueError("human navigation grid too large; increase --human-grid-cell")
        self.free = np.zeros(self.shape, bool)
        self.heights = np.full(self.shape, floor, dtype=float)
        # The distance-to-obstacle field is 1-Lipschitz. This cell margin
        # protects its whole square, not just the sampled centre.
        margin = cell_size / np.sqrt(2) + 1e-4
        for ix in range(self.shape[0]):
            for iz in range(self.shape[1]):
                point = self.project_floor(self.point((ix, iz)))
                if point is None:
                    continue
                self.heights[ix, iz] = point[1]
                point = point.astype(np.float32)
                if pathfinder.distance_to_closest_obstacle(point, clearance + margin + 1.) >= clearance + margin:
                    self.free[ix, iz] = True
        # Retain all usable floor regions. A narrow doorway can disconnect
        # two rooms for the full gait envelope without making either room
        # unsuitable for a person who starts there.
        remaining = self.free.copy()
        regions = []
        for start in zip(*np.nonzero(remaining)):
            if not remaining[start]:
                continue
            region, queue = [], deque([start])
            remaining[start] = False
            while queue:
                node = queue.popleft()
                region.append(node)
                for nxt, _ in self.neighbors(node, remaining, diagonals=False):
                    remaining[nxt] = False
                    queue.append(nxt)
            if len(region) >= 2:
                regions.append(region)
        regions.sort(key=len, reverse=True)
        self.free[:] = False
        self.components = np.full(self.shape, -1, dtype=int)
        for component, region in enumerate(regions):
            for node in region:
                self.free[node] = True
                self.components[node] = component
        if not regions:
            raise ValueError("no connected floor area fits the human walking envelope")
        self._distance_cache = {}

    def point(self, node):
        x, z = self.origin + np.asarray(node) * self.cell_size
        return np.array([x, self.heights[tuple(node)], z])

    def project_floor(self, point):
        """Use local floor height without shifting XZ through a wall or gap."""
        point = np.asarray(point, float)
        snapped = np.asarray(self.pf.snap_point(point.astype(np.float32)), float)
        if (not np.isfinite(snapped).all()
                or np.linalg.norm(snapped[[0, 2]] - point[[0, 2]]) > 1e-4
                or abs(snapped[1] - self.floor) > self.floor_tolerance):
            return None
        return np.array([point[0], snapped[1], point[2]])

    def node(self, point):
        return tuple(np.rint((np.asarray(point)[[0, 2]] - self.origin) / self.cell_size).astype(int))

    def contains(self, node, mask=None):
        mask = self.free if mask is None else mask
        return all(0 <= v < n for v, n in zip(node, self.shape)) and bool(mask[node])

    def neighbors(self, node, mask=None, diagonals=True):
        mask = self.free if mask is None else mask
        x, z = node
        offsets = [(1, 0), (-1, 0), (0, 1), (0, -1)]
        if diagonals:
            offsets += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
        for dx, dz in offsets:
            nxt = (x + dx, z + dz)
            if not self.contains(nxt, mask):
                continue
            if dx and dz and not (self.contains((x + dx, z), mask) and self.contains((x, z + dz), mask)):
                continue
            yield nxt, self.cell_size * np.hypot(dx, dz)

    def component_at(self, point):
        node = self.node(point)
        return int(self.components[node]) if self.contains(node) else -1

    def sample_points(self, component=None):
        mask = self.free if component is None else self.components == component
        return np.asarray([self.point(n) for n in zip(*np.nonzero(mask))])

    def distance_field(self, goal):
        """Shortest walking distances; unreachable components stay infinite."""
        end = self.node(goal)
        if not self.contains(end):
            raise ValueError("human goal is outside its certified clearance grid")
        if end not in self._distance_cache:
            dist = np.full(self.shape, np.inf)
            dist[end] = 0.
            queue = [(0., end)]
            while queue:
                value, node = heapq.heappop(queue)
                if value > dist[node]:
                    continue
                for nxt, length in self.neighbors(node):
                    candidate = value + length
                    if candidate < dist[nxt]:
                        dist[nxt] = candidate
                        heapq.heappush(queue, (candidate, nxt))
            if len(self._distance_cache) >= 8:
                self._distance_cache.pop(next(iter(self._distance_cache)))
            self._distance_cache[end] = dist
        return self._distance_cache[end]

    def target(self, position, goal):
        """Follow a cached shortest-path distance field to a reachable goal."""
        end = self.node(goal)
        dist = self.distance_field(goal)
        node = self.node(position)
        if not self.contains(node):
            raise ValueError("human left its certified clearance grid")
        if not np.isfinite(dist[node]):
            raise ValueError("human goal is in a disconnected clearance region")
        if node == end:
            return self.point(end)
        # Look ahead along the field to avoid steering towards every grid
        # centre. Each shortcut must satisfy the same swept clearance check.
        target = self.point(node)
        for _ in range(6):
            if node == end:
                break
            nxt = min(self.neighbors(node), key=lambda v: (round(dist[v[0]] + v[1], 8), dist[v[0]]))[0]
            candidate = self.point(nxt)
            if not self.segment_safe(position, candidate):
                break
            target, node = candidate, nxt
        return target

    def segment_safe(self, start, end):
        """Check root sweep and the actual NavMesh step, not endpoint snapping."""
        start, end = np.asarray(start, float), np.asarray(end, float)
        if not np.isfinite([start, end]).all():
            return False
        if self.component_at(start) < 0 or self.component_at(start) != self.component_at(end):
            return False
        # Enumerate every crossed grid cell, including arbitrarily short
        # corner crossings. Fixed-rate point sampling alone can miss these.
        a = (start[[0, 2]] - self.origin) / self.cell_size
        b = (end[[0, 2]] - self.origin) / self.cell_size
        breaks = [0., 1.]
        for x, y in zip(a, b):
            if abs(y - x) > 1e-12:
                for k in range(int(np.ceil(min(x, y) - .5)), int(np.floor(max(x, y) - .5)) + 1):
                    alpha = (k + .5 - x) / (y - x)
                    if 0 < alpha < 1:
                        breaks.append(alpha)
        breaks = sorted(breaks)
        probes = [0., 1.] + [(x + y) / 2 for x, y in zip(breaks[:-1], breaks[1:])]
        if any(not self.contains(self.node(start + alpha * (end - start))) for alpha in probes):
            return False
        distance = float(np.linalg.norm(end - start))
        steps = max(1, int(np.ceil(distance / (self.cell_size / 4))))
        # Direct distance checks with half-sample-spacing padding also cover
        # tiny corner crossings between grid samples (including interpolation).
        required = self.clearance + distance / (2 * steps) + 1e-5
        for alpha in np.linspace(0, 1, steps + 1):
            p = start + alpha * (end - start)
            if self.pf.distance_to_closest_obstacle(p.astype(np.float32), required + 1.) < required:
                return False
        actual = np.asarray(self.pf.try_step_no_sliding(start.astype(np.float32), end.astype(np.float32)), float)
        return bool(np.isfinite(actual).all() and np.linalg.norm(actual - end) < 1e-3)

    def metadata(self):
        import hashlib
        return {"source": "source_navmesh_obstacles", "floor": self.floor,
                "required_clearance_m": self.clearance, "cell_size_m": self.cell_size,
                "origin_xz_m": self.origin.tolist(), "shape": list(self.shape),
                "free_area_m2": int(self.free.sum()) * self.cell_size ** 2,
                "components": [
                    {"id": i, "area_m2": int(np.sum(self.components == i)) * self.cell_size ** 2}
                    for i in range(int(self.components.max()) + 1)
                ],
                "free_grid_sha256": hashlib.sha256(self.free.tobytes()).hexdigest(),
                "floor_heights_sha256": hashlib.sha256(self.heights.astype("<f8").tobytes()).hexdigest(),
                "source_navmesh_sha256": hashlib.sha256(
                    np.asarray(self.pf.build_navmesh_vertices(), dtype="<f4").tobytes()
                    + np.asarray(self.pf.build_navmesh_vertex_indices(), dtype="<i4").tobytes()).hexdigest(),
                "limitation": "does not infer obstacles absent from the source NavMesh"}
