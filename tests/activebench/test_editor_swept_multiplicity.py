"""Identity, within-actor deduplication and spatial multiplicity contracts."""
import copy

import pytest

from campaign_editor.backends.activebench.swept_multiplicity import scene_swept_multiplicity
from campaign_editor.backends.activebench.swept_volume import scene_swept_volume


def actor(name, origin=(0, 0, 0), *, repeat=False):
    a = list(origin)
    b = [a[0] + 1, a[1], a[2]]
    return dict(kind='object', name=name, shape='box', local_min=[0, 0, 0], local_max=[1, 1, 1],
        actor=dict(name=name, trajectory=dict(type='waypoint_patrol',
            waypoints=[a, b, a, b] if repeat else [a, b], speed=1.,
            mode='pingpong', phase=0., face_motion=False)))


def envelope(rows):
    return dict(scene_id='fixture', complete=True, errors=[],
                levels=dict(d0=[], d1=rows, d2=[], d3=[]))


PROJECT = dict(budget_seconds=30.)


def measure(rows, cell=.1, **kwargs):
    return scene_swept_multiplicity(PROJECT, envelope(rows), cell, **kwargs)['levels']['d1']


def test_identical_distinct_actors_double_sum_without_changing_union():
    result = measure([actor('first'), actor('second')])
    assert result['union_m3'] == pytest.approx(2.)
    assert result['sum_actor_swept_m3'] == pytest.approx(4.)
    assert result['mean_actor_multiplicity'] == 2.
    assert result['multi_actor_m3_ge2'] == pytest.approx(2.)
    assert result['fractions_ge2_of_union'] == 1.
    assert result['multi_actor_m3_ge3'] == 0.
    assert len(result['actors']) == 2


def test_repeated_passes_by_one_actor_count_once():
    regular = measure([actor('single')])
    repeated = measure([actor('single', repeat=True)])
    assert regular == repeated
    assert repeated['mean_actor_multiplicity'] == 1.
    assert repeated['multi_actor_m3_ge2'] == 0.


def test_disjoint_actors_have_unit_multiplicity():
    result = measure([actor('first'), actor('second', (3, 0, 0))])
    assert result['union_m3'] == pytest.approx(4.)
    assert result['sum_actor_swept_m3'] == pytest.approx(4.)
    assert result['mean_actor_multiplicity'] == 1.
    assert result['fractions_ge2_of_union'] == 0.


def test_partial_overlap_has_analytic_union_sum_and_shared_volume():
    rows = [actor('first'), actor('second', (1, 0, 0))]
    result = measure(rows)
    assert result['union_m3'] == pytest.approx(3.)
    assert result['sum_actor_swept_m3'] == pytest.approx(4.)
    assert result['multi_actor_m3_ge2'] == pytest.approx(1.)
    assert result['mean_actor_multiplicity'] == pytest.approx(4 / 3)
    assert result['fractions_ge2_of_union'] == pytest.approx(1 / 3)
    reference = scene_swept_volume(PROJECT, envelope(rows), .1)
    assert result['union_m3'] == reference['levels']['d1']['volume_m3']


def test_three_distinct_actors_and_negative_coordinates_keep_multiplicity():
    rows = [actor(name, (-3, -2, -4)) for name in ('a', 'b', 'c')]
    result = measure(rows, .05)
    assert result['union_m3'] == pytest.approx(2.)
    assert result['sum_actor_swept_m3'] == pytest.approx(6.)
    assert result['multi_actor_m3_ge3'] == pytest.approx(2.)
    assert result['fractions_ge3_of_union'] == 1.
    assert result['maximum_actor_multiplicity'] == 3


def test_all_levels_share_grid_and_empty_ratio_is_undefined():
    data = envelope([actor('a')])
    data['levels']['d2'] = [actor('a'), actor('b')]
    data['levels']['d3'] = [actor('a'), actor('b'), actor('c', (3, 0, 0))]
    original = copy.deepcopy(data)
    result = scene_swept_multiplicity(PROJECT, data, .1)
    assert data == original
    assert result['levels']['d0']['union_m3'] == 0.
    assert result['levels']['d0']['mean_actor_multiplicity'] is None
    assert result['levels']['d0']['fractions_ge2_of_union'] is None
    assert result['levels']['d1']['sum_actor_swept_m3'] == pytest.approx(2.)
    assert result['levels']['d2']['sum_actor_swept_m3'] == pytest.approx(4.)
    assert result['levels']['d3']['sum_actor_swept_m3'] == pytest.approx(6.)
    reference = scene_swept_volume(PROJECT, data, .1)
    assert all(result['levels'][level]['union_m3'] == reference['levels'][level]['volume_m3']
               for level in data['levels'])


def test_no_actors_require_no_dense_allocation():
    result = scene_swept_multiplicity(PROJECT, envelope([]), .05, max_mask_bytes=1)
    assert result['grid']['cells'] == 0
    assert result['diagnostics']['peak_dense_mask_bytes'] == 0
    assert all(row['sum_actor_swept_m3'] == 0. for row in result['levels'].values())


@pytest.mark.parametrize('damage', ['incomplete', 'errors', 'motion'])
def test_unqualified_geometry_and_unsupported_motion_fail_explicitly(damage):
    data = envelope([actor('a')])
    if damage == 'incomplete':
        data['complete'] = False
    elif damage == 'errors':
        data['errors'] = ['unresolved actor']
    else:
        data['levels']['d1'][0]['actor']['trajectory']['type'] = 'circle'
    with pytest.raises(ValueError, match='qualified|waypoint_patrol'):
        scene_swept_multiplicity(PROJECT, data, .1)


def test_allocation_limits_and_nonfinite_cell_are_explicit():
    data = envelope([actor('a')])
    with pytest.raises(ValueError, match='cell limit'):
        scene_swept_multiplicity(PROJECT, data, .1, max_cells=1)
    with pytest.raises(ValueError, match='byte limit'):
        scene_swept_multiplicity(PROJECT, data, .1, max_mask_bytes=1)
    with pytest.raises(ValueError, match='positive'):
        scene_swept_multiplicity(PROJECT, data, float('nan'))
    with pytest.raises(ValueError, match='chunk size'):
        scene_swept_multiplicity(PROJECT, data, .1, chunk_size=0)
