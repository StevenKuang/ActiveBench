"""Count distinct actors sharing swept envelope space on a CPU voxel grid.

Each actor contributes at most once to a spatial cell across the whole horizon.
Different actors always remain distinct, even when their geometry and paths are
identical. Shared space may have been visited at different times: these metrics
do not measure simultaneous crowding, visual occlusion, or solid mesh volume.
"""
from __future__ import annotations

import math

import numpy as np

from .swept_volume import _batches, _positive, actor_sweeps

SCHEMA = 'campaign_editor_swept_actor_multiplicity_v1'


def _empty_level():
    # Ratios with an empty union have no denominator; do not interpret them as
    # measured zero multiplicity/overlap.
    return dict(union_m3=0., sum_actor_swept_m3=0., mean_actor_multiplicity=None,
                multi_actor_m3_ge2=0., multi_actor_m3_ge3=0.,
                fractions_ge2_of_union=None, fractions_ge3_of_union=None,
                occupied_voxel_count=0, summed_actor_voxel_count=0,
                maximum_actor_multiplicity=0, actors=[])


def scene_swept_multiplicity(project, envelopes, cell_m, *, max_cells=120_000_000,
                             max_mask_bytes=512 * 1024 * 1024, chunk_size=32768):
    """Measure per-actor swept unions and their spatial multiplicity.

    All levels share world-zero-aligned voxel centres and the same membership
    tests as ``scene_swept_volume``. One bool actor mask is reused per level;
    the uint16 level counter records how many distinct actors ever visit each
    centre. The byte limit includes a temporary bool threshold mask (4 bytes
    per grid cell in total), but not the bounded coordinate-test batches.
    Dense voxel arrays are discarded on return; outputs are scalar receipts.
    """
    if envelopes.get('complete') is not True or envelopes.get('errors'):
        raise ValueError('Every actor must have qualified analysis geometry before computing multiplicity')
    cell = _positive(cell_m, 'voxel cell size')
    horizon = _positive(project['budget_seconds'], 'horizon')
    if (isinstance(chunk_size, bool) or not isinstance(chunk_size, int)
            or not 1 <= chunk_size <= 1_000_000):
        raise ValueError('Multiplicity chunk size must be an integer within [1, 1000000]')
    levels = envelopes['levels']
    if any(len(rows) > np.iinfo(np.uint16).max for rows in levels.values()):
        raise ValueError('Multiplicity actor count exceeds the uint16 counter limit')
    groups = {level: [(row, actor_sweeps(row, horizon)) for row in rows]
              for level, rows in levels.items()}
    sweeps = [sweep for actors in groups.values() for _, pieces in actors for sweep in pieces]
    metadata = dict(schema=SCHEMA, scene_id=envelopes['scene_id'], cell_m=cell,
        horizon_s=horizon,
        geometry_scope='Model-derived rigid OBB and full-gait upright-cylinder sweeps; not solid mesh volume',
        time_scope='Distinct actors ever visiting a voxel over the horizon; not simultaneous occupation or camera occlusion',
        ratio_empty_union='null: undefined denominator')
    if not sweeps:
        return dict(**metadata, levels={level: _empty_level() for level in levels},
                    grid=dict(origin=[0., 0., 0.], shape=[0, 0, 0], cells=0),
                    diagnostics=dict(candidate_point_tests=0, peak_dense_mask_bytes=0))
    lower = np.min([s.minimum for s in sweeps], axis=0)
    upper = np.max([s.maximum for s in sweeps], axis=0)
    low = np.floor(lower / cell - .5).astype(np.int64)
    high = np.ceil(upper / cell - .5).astype(np.int64)
    shape = high - low + 1
    cells = math.prod(map(int, shape))
    if cells > max_cells:
        raise ValueError('Multiplicity grid exceeds the explicit CPU cell limit: ' + str(cells))
    mask_bytes = cells * 4  # uint16 counter + bool actor mask + bool comparison.
    if mask_bytes > max_mask_bytes:
        raise ValueError('Multiplicity masks exceed the explicit CPU byte limit: ' + str(mask_bytes))
    counter = np.zeros(cells, dtype=np.uint16)
    actor_mask = np.zeros(cells, dtype=bool)
    results, candidates = {}, 0
    voxel_volume = cell ** 3
    for level, actors in groups.items():
        if not actors:
            results[level] = _empty_level()
            continue
        counter.fill(0)
        receipts, summed_voxels = [], 0
        for row, pieces in actors:
            actor_mask.fill(False)
            for sweep in pieces:
                for ids, points in _batches(sweep, cell, 0., low, shape, chunk_size):
                    candidates += len(ids)
                    actor_mask[ids[sweep.contains(points)]] = True
            occupied = int(np.count_nonzero(actor_mask))
            summed_voxels += occupied
            counter += actor_mask
            receipts.append(dict(kind=row['kind'], name=row['name'],
                                 occupied_voxel_count=occupied, swept_m3=occupied * voxel_volume))
        union_voxels = int(np.count_nonzero(counter))
        ge2 = int(np.count_nonzero(counter >= 2))
        ge3 = int(np.count_nonzero(counter >= 3))
        if int(counter.sum(dtype=np.uint64)) != summed_voxels:
            raise RuntimeError('Per-actor voxel totals do not match the multiplicity counter')
        results[level] = dict(union_m3=union_voxels * voxel_volume,
            sum_actor_swept_m3=summed_voxels * voxel_volume,
            mean_actor_multiplicity=summed_voxels / union_voxels if union_voxels else None,
            multi_actor_m3_ge2=ge2 * voxel_volume, multi_actor_m3_ge3=ge3 * voxel_volume,
            fractions_ge2_of_union=ge2 / union_voxels if union_voxels else None,
            fractions_ge3_of_union=ge3 / union_voxels if union_voxels else None,
            occupied_voxel_count=union_voxels, summed_actor_voxel_count=summed_voxels,
            maximum_actor_multiplicity=int(counter.max(initial=0)), actors=receipts)
    return dict(**metadata, levels=results,
        grid=dict(origin=[0., 0., 0.], convention='world voxel centre = (integer index + 0.5) * cell_m',
                  lower_integer_index=low.tolist(), shape=shape.tolist(), cells=cells),
        diagnostics=dict(candidate_point_tests=candidates, peak_dense_mask_bytes=mask_bytes,
                         reused_actor_mask=True, counter_dtype='uint16'))
