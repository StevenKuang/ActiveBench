"""The pruned static voxel scan returns exactly what the per-voxel argwhere scan returned."""
import numpy as np
import pytest

from activebench.collision import FREE, OCCUPIED, UNKNOWN, FrozenVoxelCollider, _contact


def reference_sweep(world, start_xyz, end_xyz):
    """The original static part of FrozenVoxelCollider.sweep: every non-free voxel in argwhere order."""
    start, end = np.asarray(start_xyz, float), np.asarray(end_xyz, float)
    first, kind, identifier = None, None, None
    flags = dict(static_collision=False, dynamic_collision=False, unknown_or_outside=False)

    def retain(contact, candidate_kind, candidate_id):
        nonlocal first, kind, identifier
        if contact is not None:
            flags['static_collision' if candidate_kind == 'static_occupied' else 'unknown_or_outside'] = True
        if contact is not None and (first is None or contact < first):
            first, kind, identifier = contact, candidate_kind, candidate_id
    lower, upper = world.origin + world.radius, world.upper - world.radius
    if np.any(start <= lower) or np.any(start >= upper):
        retain(0., 'outside', None)
    else:
        direction = end - start
        for axis in range(3):
            if end[axis] <= lower[axis] and direction[axis] < 0:
                retain(float((lower[axis] - start[axis]) / direction[axis]), 'outside', None)
            if end[axis] >= upper[axis] and direction[axis] > 0:
                retain(float((upper[axis] - start[axis]) / direction[axis]), 'outside', None)
    lo = np.floor((np.minimum(start, end) - world.radius - world.origin) / world.voxel_size).astype(np.int64)
    hi = np.floor((np.maximum(start, end) + world.radius - world.origin) / world.voxel_size).astype(np.int64)
    lo = np.maximum(lo - 1, 0)
    hi = np.minimum(hi, np.asarray(world.states.shape) - 1)
    if np.all(hi >= lo):
        slices = tuple(slice(int(lo[i]), int(hi[i]) + 1) for i in range(3))
        for local in np.argwhere(world.states[slices] != FREE):
            index = local + lo
            cell_lower = world.origin + index * world.voxel_size
            contact = _contact(start, end, cell_lower, cell_lower + world.voxel_size, world.radius)
            cell_kind = 'static_occupied' if world.states[tuple(index)] == OCCUPIED else 'unknown'
            retain(contact, cell_kind, 'voxel:' + ','.join(map(str, index.tolist())))
    return dict(contact_fraction=first, kind=kind, obstacle_id=identifier, **flags)


def world(seed, voxel):
    rng = np.random.default_rng(seed)
    n = int(round(2 / voxel))  # a 2 x 1.2 x 2 m box at either resolution
    states = np.full((n, int(.6 * n), n), FREE, np.uint8)
    # A wall, an unknown slab, a ceiling and scattered clutter of both non-free kinds.
    states[rng.integers(n // 4, 3 * n // 4), :, :] = OCCUPIED
    states[:, :, rng.integers(n // 4, 3 * n // 4)] = UNKNOWN
    states[:, int(.5 * n):, :] = rng.choice([OCCUPIED, UNKNOWN])
    clutter = rng.random(states.shape) < rng.choice([.001, .004]) * (voxel / .05) ** 3  # per volume
    states[clutter] = rng.choice([OCCUPIED, UNKNOWN], size=int(clutter.sum()))
    return FrozenVoxelCollider(states, rng.normal(size=3), voxel)


def segments(collider, rng, count):
    free = np.argwhere(collider.states == FREE)
    inside = collider.origin + (free + .5) * collider.voxel_size
    free = free[((inside > collider.origin + .2) & (inside < collider.upper - .2)).all(axis=1)]
    for _ in range(count):
        start = collider.origin + (free[rng.integers(len(free))] + rng.random(3)) * collider.voxel_size
        shape = rng.integers(6)
        if shape == 0:
            end = start.copy()
        elif shape == 1:
            end = start.copy()
            end[rng.integers(3)] += rng.uniform(-.5, .5)
        elif shape == 2:  # endpoints on voxel planes
            start = collider.origin + np.round((start - collider.origin) / collider.voxel_size) * collider.voxel_size
            end = start + collider.voxel_size * rng.integers(-12, 13, size=3)
        elif shape == 3:  # proposal-like polyline stepping into geometry
            step = rng.normal(size=3) * .04
            for _ in range(6):
                yield start, start + step
                start = start + step
            continue
        else:
            end = start + rng.normal(size=3) * rng.choice([.05, .15, .3])
        yield start, end


@pytest.mark.parametrize('seed, voxel', [(0, .05), (1, .05), (2, .05), (3, .05), (0, .015), (1, .015)])
def test_static_scan_matches_per_voxel_reference(seed, voxel):
    collider = world(seed, voxel)
    rng = np.random.default_rng(100 + seed)
    hits = set()
    for start, end in segments(collider, rng, 120):
        expected = reference_sweep(collider, start, end)
        result = collider.sweep(start, end, classify=True)
        assert {key: result[key] for key in expected} == expected
        hits.add((expected['kind'], expected['contact_fraction'] == 0.))
    # The cases exercise first contacts of every kind, including contact at the start.
    assert {('static_occupied', False), ('unknown', False), ('static_occupied', True), (None, False)} <= hits


def test_start_contact_tie_keeps_first_voxel_in_scan_order():
    states = np.full((30, 30, 30), FREE, np.uint8)
    states[14:17, 14:17, 14:17] = UNKNOWN
    states[15, 15, 15] = OCCUPIED
    collider = FrozenVoxelCollider(states, [0, 0, 0], .05)
    for end in ([.775, .775, .775], [1.2, .775, .775], [.3, .3, .3]):
        expected = reference_sweep(collider, [.775, .775, .775], end)
        result = collider.sweep([.775, .775, .775], end, classify=True)
        assert expected['contact_fraction'] == 0. and expected['obstacle_id'] == 'voxel:14,14,14'
        assert {key: result[key] for key in expected} == expected
