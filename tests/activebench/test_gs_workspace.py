"""Per-scene GS workspace rule gs_stage_workspace_v1 (CPU)."""
from pathlib import Path

import numpy as np
import pytest

from activebench.gs_workspace import gs_workspace_aabb, read_gs_positions

LOGIT_OPAQUE, LOGIT_FAINT = 4.0, -5.0  # alpha 0.98 / 0.007


def synthetic_room(rng, ceiling=7.0):
    floor = np.column_stack([rng.uniform(0, 10, 4000), rng.normal(0, .02, 4000), rng.uniform(0, 8, 4000)])
    roof = np.column_stack([rng.uniform(0, 10, 4000), rng.normal(ceiling, .02, 4000), rng.uniform(0, 8, 4000)])
    walls = np.column_stack([np.full(2000, -.3), rng.uniform(0, ceiling, 2000), rng.uniform(0, 8, 2000)])
    basement = np.column_stack([rng.uniform(0, 10, 3000), rng.uniform(-4.5, -1, 3000), rng.uniform(0, 8, 3000)])
    floaters = np.column_stack([rng.uniform(0, 10, 10), rng.uniform(9, 30, 10), rng.uniform(0, 8, 10)])
    faint = np.column_stack([rng.uniform(0, 10, 500), rng.uniform(8, 9, 500), rng.uniform(0, 8, 500)])
    outside = np.column_stack([rng.uniform(30, 40, 500), rng.uniform(0, 20, 500), rng.uniform(0, 8, 500)])
    xyz = np.vstack([floor, roof, walls, basement, floaters, faint, outside])
    opacity = np.r_[np.full(len(xyz) - 1000, LOGIT_OPAQUE), np.full(500, LOGIT_FAINT), np.full(500, LOGIT_OPAQUE)]
    return xyz, opacity


def test_rule_keeps_walls_and_ceiling_and_drops_basement_floaters_faint_and_outside():
    xyz, opacity = synthetic_room(np.random.default_rng(0))
    box, receipt = gs_workspace_aabb(xyz, opacity, [0., 0., 0.], [10., 1.6, 8.])
    assert np.allclose(box[0], [-.5, -.5, -.5]) and np.allclose(box[1, [0, 2]], [10.5, 8.5])
    assert 7.1 < box[1, 1] < 7.4  # ceiling 7.0 + 0.2 margin; floaters and faint splats ignored
    assert receipt['rule'] == 'gs_stage_workspace_v1'


def test_low_rooms_keep_at_least_the_navmesh_top_margin():
    rng = np.random.default_rng(1)
    xyz = np.column_stack([rng.uniform(0, 4, 1000), rng.normal(0, .01, 1000), rng.uniform(0, 4, 1000)])
    box, _ = gs_workspace_aabb(xyz, np.full(1000, LOGIT_OPAQUE), [0., 0., 0.], [4., 1.6, 4.])
    assert box[1, 1] == pytest.approx(2.1)


SCENES = Path.home() / 'Projects/habitat-gs/data/scene_datasets/gs_scenes/train'
H200_NAVMESH = {  # proxy source_aabb_yup of the H200 campaign with the historical +3.0 / -0.5 m padding removed
    'interior_0007_840137': ([-2.846, 0.0, -1.4065], [12.854, 1.6, 21.3435]),
    'interior_0044_839926': ([0.817, 0.0, -23.948], [21.067, 1.6, -1.898]),
}


@pytest.mark.parametrize('folder', sorted(H200_NAVMESH))
def test_campaign_gs_scenes(folder):
    path = SCENES / folder / (folder + '.gs.ply')
    if not path.is_file():
        pytest.skip('GS stage not present')
    xyz, opacity = read_gs_positions(path)
    box, receipt = gs_workspace_aabb(xyz, opacity, *H200_NAVMESH[folder])
    old_top = 4.6
    if folder.startswith('interior_0044'):
        assert box[1, 1] > 7.0 > old_top  # the hall ceiling the historical box cut at 4.6 m
    else:
        assert 4.6 <= box[1, 1] < 5.5  # interior_0007 ceiling about 4.5 m
    assert box[0, 1] == pytest.approx(-.5)  # nothing below the floor margin


def test_declared_workspace_is_validated_and_labelled():
    from activebench.gs_workspace import DECLARED_RULE, declared_workspace
    box, receipt = declared_workspace([[-3.35, 0.0, 0.0], [13.35, 4.96, 16.95]])
    assert box.shape == (2, 3) and receipt['rule'] == DECLARED_RULE == 'scene_declared_workspace_v1'
    for bad in ([[0, 0, 0], [1, 1]], [[0, 0, 0], [1, 0, 1]], [[0, 0, 0], [1, float('nan'), 1]], [[1, 0, 0], [0, 1, 1]]):
        with pytest.raises(ValueError):
            declared_workspace(bad)


def test_habitat_config_carries_the_declared_box():
    from activebench.common.habitat_env import HabitatEnvConfig
    assert HabitatEnvConfig(scene_path='stage.gs.ply').workspace_aabb is None
    config = HabitatEnvConfig(scene_path='stage.gs.ply', workspace_aabb=[[0, 0, 0], [1, 2, 3]])
    assert config.workspace_aabb == [[0, 0, 0], [1, 2, 3]]


def test_workspace_closure_occupies_exactly_the_cells_outside_the_box():
    from activebench.collision_builder import close_outside_box
    from activebench.collision_proxy import FREE, OCCUPIED, UNKNOWN
    voxel, origin = 0.1, np.array([-0.25, -0.25, -0.25])
    states = np.full((20, 15, 30), UNKNOWN, dtype=np.uint8)
    states[5, 5, 5] = FREE
    box = np.array([[0.0, 0.0, 0.0], [1.5, 1.0, 2.5]])
    closed = close_outside_box(states, origin, voxel, box)
    centres = [origin[a] + (np.arange(states.shape[a]) + .5) * voxel for a in range(3)]
    inside = [(c >= box[0, a]) & (c <= box[1, a]) for a, c in enumerate(centres)]
    keep = inside[0][:, None, None] & inside[1][None, :, None] & inside[2][None, None, :]
    assert closed == states.size - keep.sum()
    assert np.all(states[~keep] == OCCUPIED)
    assert states[5, 5, 5] == FREE and np.count_nonzero(states[keep] == OCCUPIED) == 0
