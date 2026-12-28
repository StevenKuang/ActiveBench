"""Prepare shared pedestrian tracks using the upstream RVO2 ORCA solver.

Only preparation needs rvo2; rendering and replay use the saved NumPy tracks.
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np


@dataclass
class CrowdSettings:
    seed: int = 0
    duration: float = 300.0
    frequency: float = 30.0
    speed_min: float = 0.8
    speed_max: float = 1.2
    radius: float = 0.3
    clearance_margin: float = 0.05
    grid_cell: float = 0.1
    neighbor_distance: float = 5.0
    time_horizon: float = 2.5
    obstacle_time_horizon: float = 2.5
    goal_tolerance: float = 0.2
    goal_distance: float = 1.0
    floor_tolerance: float = 0.2
    stall_timeout: float = 3.0

    def __post_init__(self):
        if self.seed < 0 or any(not np.isfinite(v) or v <= 0 for k, v in asdict(self).items() if k != "seed"):
            raise ValueError("crowd parameters must be positive and finite; seed nonnegative")
        if self.speed_min > self.speed_max:
            raise ValueError("crowd minimum speed exceeds maximum speed")
        if self.goal_distance <= self.goal_tolerance:
            raise ValueError("human goal distance must exceed arrival tolerance")


def population_from_area(navigation, square_metres_per_person, maximum):
    """Use certified centre-position area, not the room's bounding rectangle.

    Count selection is independent of the planner, evaluation exposure and seed.
    Placement still has to pass the ordinary body-clearance/separation checks.
    """
    if not np.isfinite(square_metres_per_person) or square_metres_per_person <= 0 or maximum < 1:
        raise ValueError("area per person and population cap must be positive")
    area = float(navigation.free.sum()) * navigation.cell_size ** 2
    if area <= 0:
        raise ValueError("no certified walking area for a human")
    count = min(maximum, max(1, int(np.ceil(area / square_metres_per_person - 1e-12))))
    return count, {"policy": "gait_clearance_area_capped_v1", "safe_area_m2": area,
                   "square_metres_per_person": square_metres_per_person,
                   "maximum": maximum, "count": count,
                   "reference_clearance_m": navigation.clearance,
                   "grid_cell_m": navigation.cell_size, "floor_y_m": navigation.floor}


def navmesh_walls(pathfinder, floor, tolerance):
    """Boundary edges of the selected floor, projected onto ORCA's XZ plane."""
    vertices = np.asarray(pathfinder.build_navmesh_vertices(), float)
    faces = np.asarray(pathfinder.build_navmesh_vertex_indices(), int).reshape(-1, 3)
    # Weld repeated vertices before counting boundary edges.
    _, inverse = np.unique(np.round(vertices, 5), axis=0, return_inverse=True)
    edges = {}
    for face in faces:
        if np.max(np.abs(vertices[face, 1] - floor)) > tolerance:
            continue
        for a, b in zip(face, np.roll(face, -1)):
            key = tuple(sorted((int(inverse[a]), int(inverse[b]))))
            count, pair = edges.get(key, (0, (a, b)))
            edges[key] = (count + 1, pair)
    return [(vertices[a, [0, 2]], vertices[b, [0, 2]])
            for count, (a, b) in edges.values()
            if count == 1 and np.linalg.norm(vertices[a] - vertices[b]) > 1e-5]


def spread_starts(navigation, count, rng, minimum_separation, goal_distance=1.0):
    """Cover usable clearance regions, then spread within each by walking distance.

    Components are geometric walking regions, not semantic room labels. Small
    stranded patches are excluded: a diameter of at least twice the goal
    distance guarantees a sufficiently distant goal from any interior point.
    """
    pools = {}
    for component in range(int(navigation.components.max()) + 1):
        points = navigation.sample_points(component)
        anchor = points[np.argmax(np.linalg.norm(points - points.mean(axis=0), axis=1))]
        if np.linalg.norm(points - anchor, axis=1).max() >= 2 * goal_distance - 1e-6:
            pools[component] = points
    if not pools:
        raise ValueError("no clearance region has enough walking space for human goals")
    occupancy = {component: 0 for component in pools}
    starts, components = [], []
    for _ in range(count):
        # Empty regions first; subsequent people go to the least crowded
        # region by walkable area. Seeded tie-breaking remains repeatable.
        order = sorted(pools, key=lambda c: (occupancy[c] / len(pools[c]), -len(pools[c]), c))
        for component in order:
            points = pools[component]
            if not starts:
                index = int(rng.integers(len(points)))
            else:
                distance = np.linalg.norm(points[:, None] - np.asarray(starts)[None, :], axis=2).min(axis=1)
                safe = distance > minimum_separation
                if not safe.any():
                    continue
                own_starts = [p for p, c in zip(starts, components) if c == component]
                if own_starts:
                    nodes = np.asarray([navigation.node(p) for p in points]).T
                    distance = np.minimum.reduce([
                        navigation.distance_field(p)[tuple(nodes)] for p in own_starts])
                best = np.max(distance[safe])
                index = int(rng.choice(np.flatnonzero(safe & np.isclose(distance, best, atol=1e-8, rtol=0))))
            starts.append(points[index].copy())
            components.append(component)
            occupancy[component] += 1
            break
        else:
            raise ValueError("cannot place requested people without overlap; reduce count")
    return np.asarray(starts), components, pools


def generate_crowd(sim, points, count, settings, output, *, gait_envelopes=None):
    """Random start/goal navigation with reciprocal pedestrian avoidance.

    Sampled positions are NavMesh floor points. A fixed-rate ORCA simulation
    is prepared once, independently of camera paths, object count and renders.
    A human-only clearance grid routes the whole gait envelope around floor
    boundaries. Unsafe ORCA steps stop rather than snapping across obstacles.
    """
    if count <= 0:
        raise ValueError("crowd count must be positive")
    try:
        import rvo2
    except ImportError as exc:
        raise RuntimeError("install Python-RVO2 in the scene preparation environment") from exc
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    pf = sim.env.sim.pathfinder
    from activebench.human_navigation import HumanNavigation
    points = np.asarray(points, float)
    floor = float(np.median(points[:, 1]))
    navigation = HumanNavigation(pf, floor, settings.radius + settings.clearance_margin,
                                 settings.grid_cell, settings.floor_tolerance)
    rng = np.random.default_rng(settings.seed)
    starts, components, point_pools = spread_starts(
        navigation, count, rng, 2 * settings.radius + .1, settings.goal_distance)
    positions = starts.copy()
    speeds = rng.uniform(settings.speed_min, settings.speed_max, count)
    dt = 1 / settings.frequency
    solver = rvo2.PyRVOSimulator(dt, settings.neighbor_distance, max(count-1, 1),
                               settings.time_horizon, settings.obstacle_time_horizon,
                               settings.radius, settings.speed_max)
    for i, p in enumerate(positions):
        solver.addAgent(tuple(p[[0, 2]]))
        solver.setAgentMaxSpeed(i, float(speeds[i]))
    walls = navmesh_walls(pf, floor, settings.floor_tolerance)
    for a, b in walls:
        solver.addObstacle([tuple(a), tuple(b)])
    solver.processObstacles()
    goals, events = [None] * count, []

    def new_goal(i, t, reason="arrived"):
        points = point_pools[components[i]]
        candidates = np.flatnonzero(np.linalg.norm(points - positions[i], axis=1) >= settings.goal_distance - 1e-6)
        if not len(candidates):
            raise RuntimeError("cannot find connected pedestrian start/goal")
        goal = points[rng.choice(candidates)]
        goals[i] = goal.copy()
        events.append({"time": float(t), "human": i, "goal": goal.tolist(), "reason": reason})

    nsteps = int(np.ceil(settings.duration * settings.frequency))
    times = np.arange(nsteps + 1, dtype=float) * dt
    tracks = np.empty((nsteps + 1, count, 3), dtype=np.float64)
    headings = np.zeros((nsteps + 1, count), dtype=np.float64)
    tracks[0] = positions
    stalled = np.zeros(count)
    for i in range(count):
        new_goal(i, 0., "start")
        direction = goals[i] - positions[i]
        headings[0, i] = np.arctan2(direction[0], direction[2])
    minimum_separation = float("inf")
    rejected_steps = 0
    pair_stops = 0
    for step in range(nsteps):
        for i in range(count):
            if np.linalg.norm(positions[i] - goals[i]) < settings.goal_tolerance:
                new_goal(i, times[step])
                stalled[i] = 0.
            elif stalled[i] >= settings.stall_timeout:
                new_goal(i, times[step], "stalled")
                stalled[i] = 0.
            ahead = navigation.target(positions[i], goals[i])
            delta = (ahead - positions[i])[[0, 2]]
            norm = np.linalg.norm(delta)
            velocity = delta / max(norm, 1e-9) * min(speeds[i], norm / dt)
            solver.setAgentPrefVelocity(i, tuple(velocity))
        solver.doStep()
        updated = positions.copy()
        headings[step + 1] = headings[step]
        for i in range(count):
            desired = positions[i].copy()
            desired[[0, 2]] = solver.getAgentPosition(i)
            desired = navigation.project_floor(desired)
            if desired is not None and navigation.segment_safe(positions[i], desired):
                updated[i] = desired
            else:
                rejected_steps += 1
        # Stopping a wall-bound agent changes ORCA's reciprocal prediction.
        # Reject conflicting simultaneous sweeps, including interpolation.
        for _ in range(count):
            stop = set()
            for i in range(count):
                for j in range(i):
                    relative = positions[i] - positions[j]
                    delta = updated[i] - positions[i] - updated[j] + positions[j]
                    alpha = np.clip(-np.dot(relative, delta) / max(np.dot(delta, delta), 1e-20), 0., 1.)
                    if np.linalg.norm(relative + alpha * delta) < 2 * settings.radius - 1e-6:
                        stop.update((i, j))
            if not stop:
                break
            for i in stop:
                updated[i] = positions[i]
            pair_stops += len(stop)
        for i, actual in enumerate(updated):
            velocity = (actual - positions[i])[[0, 2]] / dt
            solver.setAgentPosition(i, tuple(actual[[0, 2]]))
            solver.setAgentVelocity(i, tuple(velocity))
            stalled[i] = stalled[i] + dt if np.linalg.norm(velocity) < .05 else 0.
            if np.linalg.norm(velocity) > .01:
                headings[step + 1, i] = np.arctan2(velocity[0], velocity[1])
        positions = updated
        tracks[step + 1] = positions
        if count > 1:
            d = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=-1)
            minimum_separation = min(minimum_separation, float(d[np.triu_indices(count, 1)].min()))
    metadata = {"protocol": "activebench-orca-humans-v3", "backend": "rvo2",
                "settings": asdict(settings), "count": count, "speeds": speeds.tolist(),
                "spawn": {"policy": "component_balanced_geodesic_farthest",
                          "positions": starts.tolist(), "components": components,
                          "eligible_components": list(point_pools),
                          "minimum_goal_distance_m": settings.goal_distance,
                          "region_definition": "connected gait-clearance regions, not semantic room labels"},
                "goal_events": events, "wall_segments": len(walls),
                "rejected_obstacle_steps": rejected_steps, "pair_sweep_stops": pair_stops,
                "human_navigation": navigation.metadata(), "gait_envelopes": gait_envelopes or [],
                "minimum_separation_m": minimum_separation if count > 1 else None,
                "robot_interaction": "none_shared_camera_independent_tracks",
                "dynamic_object_interaction": "none",
                "rvo2_source": "https://github.com/sybrenstuvel/Python-RVO2"}
    from activebench.configuration import file_digest
    metadata["rvo2_binary_sha256"] = file_digest(rvo2.__file__)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, times=times, positions=tracks, headings=headings,
                        metadata=json.dumps(metadata, allow_nan=False))
    return {"type": "recorded_crowd", "path": str(output.resolve()), "sha256": file_digest(output)}
