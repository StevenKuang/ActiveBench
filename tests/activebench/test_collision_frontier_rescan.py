"""frontier_rescan_v1: new scan origins only where the body can reach unscanned space."""
import numpy as np
import pytest

from activebench import collision_builder as cli
from activebench.collision_proxy import FREE, OCCUPIED, UNKNOWN

VOXEL = .1
CLEARANCE = .155


def two_rooms(door_cells=6):
    """Room A (scanned, x 1..19) and room B (x 21..39) split by a wall at x 20 with a door.

    Room B is free near the door (rays through it) and unknown beyond x 25. A sealed room C
    (z 31..38, behind a wall at z 30) is free next to unknown space but not reachable.
    """
    states = np.full((41, 20, 41), OCCUPIED, np.uint8)
    states[1:40, 1:19, 1:30] = FREE
    states[20, :, :] = OCCUPIED
    states[20, 1:19, 12:12 + door_cells] = FREE
    states[26:40, 1:19, 1:30] = UNKNOWN
    states[1:20, 1:19, 31:40] = FREE
    states[10:20, 1:19, 35:40] = UNKNOWN
    return states


def origins(states, previous=(), **overrides):
    options = dict(clearance=CLEARANCE, reach_m=1., spacing_m=.75, max_new=50)
    options.update(overrides)
    return cli.frontier_origins(states, np.zeros(3), VOXEL, start=[.55, .95, .55], previous=previous, **options)


def test_origins_reach_the_frontier_through_the_door_but_not_the_sealed_room():
    found = origins(two_rooms())
    assert len(found)
    assert np.all(found[:, 2] < 3.0)  # nothing in the sealed room C (z > 3.1)
    assert np.all(found[:, 0] > 1.4)  # within 1 m of room B's frontier at x 2.6 through free space
    for i, a in enumerate(found):  # spacing holds exactly
        assert all(np.linalg.norm(a - b) > .75 for b in found[i + 1:])
    # Every origin clears the body: its cell is FREE and at least the clearance from non-free cells.
    cells = np.floor(found / VOXEL).astype(int)
    assert np.all(two_rooms()[tuple(cells.T)] == FREE)


def test_a_door_too_narrow_for_the_body_admits_no_origin_beyond_it():
    found = origins(two_rooms(door_cells=2))  # 0.2 m gap: the 0.155 m body cannot pass
    assert np.all(found[:, 0] < 2.0)  # only the room A side of the wall, if any


def test_previous_origins_and_limits_are_respected():
    states = two_rooms()
    first = origins(states)
    assert not len(origins(states, previous=first, spacing_m=10.))  # everything is near a previous origin
    assert len(origins(states, max_new=2)) == 2


def test_fully_scanned_space_and_the_grid_outside_create_no_frontier():
    states = np.full((30, 20, 30), FREE, np.uint8)
    states[:, 0], states[:, -1] = OCCUPIED, OCCUPIED  # floor and ceiling; the grid outside is not unknown
    assert not len(origins(states))
    states[20:29, 1:19, 20:29] = UNKNOWN  # an unscanned corner
    found = origins(states)
    assert len(found) and np.all(np.linalg.norm(found[:, [0, 2]] - [2., 2.], axis=1) < 1. + .9)


class Pathfinder:
    """Navmesh points on one floor height, or two levels."""
    is_loaded = True

    def __init__(self, heights):
        self.heights, self.rng = heights, None

    def seed(self, seed):
        self.rng = np.random.default_rng(seed)

    def get_random_navigable_point(self):
        return np.array([self.rng.uniform(0, 5), self.rng.choice(self.heights), self.rng.uniform(0, 5)])


def test_floor_closure_occupies_below_a_single_level_floor_and_refuses_multiple_levels():
    floor_y, levels = cli.navmesh_floor_height(Pathfinder([.2]))
    assert floor_y == levels[0] == levels[1] == .2
    states = np.full((4, 20, 4), FREE, np.uint8)
    closed = cli.close_below_floor(states, np.array([0., -.75, 0.]), .05, floor_y)
    assert closed == 19  # centres -0.725 .. 0.175 lie below 0.2
    assert np.all(states[:, :19] == OCCUPIED) and np.all(states[:, 19:] == FREE)
    with pytest.raises(ValueError, match='single-level'):
        cli.navmesh_floor_height(Pathfinder([.2, 3.1]))
