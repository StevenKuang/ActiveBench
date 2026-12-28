"""Reference v2 viewpoints lie only in start-connected space a body fits through."""
import numpy as np
import pytest

from activebench.eval.surface_samples import FlyableViewpointConfig, flyable_poses, flyable_viewpoints


def two_rooms(door_cells):
    """5 cm grid: two 3 m rooms (x) split by a wall with a door of the given width."""
    states = np.full((130, 50, 70), 1, np.uint8)
    states[:, :2], states[:, -2:], states[:2], states[-2:], states[:, :, :2], states[:, :, -2:] = 2, 2, 2, 2, 2, 2
    states[64:66] = 2
    states[64:66, 2:40, 35 - door_cells // 2:35 + (door_cells + 1) // 2] = 1
    return states, np.zeros(3)


@pytest.mark.parametrize('door_cells,both', [(4, False), (12, True)])
def test_viewpoints_follow_body_feasible_connectivity(door_cells, both):
    states, origin = two_rooms(door_cells)  # 0.2 m door: too narrow for a 0.155 m body; 0.6 m: passable
    cfg = FlyableViewpointConfig(spacing_m=.5, heights_above_start_m=(0., .5))
    positions = flyable_viewpoints(states, origin, .05, [1.5, 1.0, 1.75], cfg)
    assert len(positions) and np.all(positions[:, 1] >= 1.0)
    assert (positions[:, 0] > 3.3).any() == both
    assert np.all(positions[:, 0] > .1 + cfg.clearance_m) and np.all(positions[:, 0] < 6.4 - cfg.clearance_m)


def test_lattice_anchored_at_start_and_unknown_is_blocked():
    states, origin = two_rooms(12)
    states[90:, :, :] = 0  # unknown east part: never a viewpoint
    cfg = FlyableViewpointConfig(spacing_m=.5, heights_above_start_m=(0.,))
    positions = flyable_viewpoints(states, origin, .05, [1.5, 1.0, 1.75], cfg)
    assert np.allclose(((positions[:, [0, 2]] - [1.5, 1.75]) / .5) % 1, 0, atol=1e-9)
    assert positions[:, 0].max() < 4.5 - cfg.clearance_m
    assert len(flyable_poses(positions, cfg)) == len(positions) * cfg.yaw_bins * len(cfg.pitches_deg)


def test_start_far_from_free_space_is_refused():
    states, origin = two_rooms(12)
    with pytest.raises(ValueError, match='start'):
        flyable_viewpoints(states, origin, .05, [10., 1.0, 1.75], FlyableViewpointConfig())
