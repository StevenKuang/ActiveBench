"""CPU geometry contracts, including continuous contact and immutable provenance."""
import hashlib
import json

import numpy as np
import pytest

from activebench.collision import FrozenVoxelCollider, FREE, OCCUPIED, UNKNOWN, SCHEMA


def collider(states=None, **kwargs):
    return FrozenVoxelCollider(np.full((30, 30, 30), FREE, dtype=np.uint8) if states is None else states,
                               [0, 0, 0], .05, **kwargs)


def test_thin_wall_endpoint_free_does_not_tunnel():
    states = np.full((30, 30, 30), FREE, dtype=np.uint8)
    states[15, :, :] = OCCUPIED
    world = collider(states)
    start, end = [.3, .7, .7], [1.2, .7, .7]
    assert world.clearpose(start) and world.clearpose(end)
    result = world.sweep(start, end)
    expected = (.75 - .155 - .3) / .9
    assert result['blocked'] and result['kind'] == 'static_occupied'
    assert result['contact_fraction'] == pytest.approx(expected)
    assert result['fraction'] < result['contact_fraction']
    assert world.clearpose(np.array(start) + (np.array(end) - start) * (expected - 1e-6))


def test_diagonal_exact_sphere_corner_not_expanded_cube():
    states = np.full((30, 30, 30), FREE, dtype=np.uint8)
    states[15, 15, 15] = OCCUPIED
    world = collider(states, body_radius=.1, margin=0.)
    # Distance to voxel's corner is sqrt(2)*.09 > radius. An expanded
    # box would incorrectly mark this point as colliding.
    assert world.clearpose([.66, .66, .775])
    assert not world.clearpose([.69, .69, .775])
    result = world.sweep([.4, .4, .775], [.9, .9, .775])
    expected = (.75 - .1 / np.sqrt(2) - .4) / .5
    assert result['contact_fraction'] == pytest.approx(expected)


def test_body_radius_and_margin_and_initial_contact():
    states = np.full((30, 30, 30), FREE, dtype=np.uint8)
    states[15, :, :] = OCCUPIED
    world = collider(states)
    assert not world.clearpose([.6, .7, .7])
    small = collider(states, body_radius=.1, margin=0.)
    assert small.clearpose([.6, .7, .7])
    result = small.sweep([.65, .7, .7], [.4, .7, .7])
    assert result['blocked'] and result['fraction'] == 0.
    assert result['contact_fraction'] == 0.


def test_unknown_is_not_free_and_first_contact_wins():
    states = np.full((30, 30, 30), FREE, dtype=np.uint8)
    states[12, :, :] = UNKNOWN
    states[20, :, :] = OCCUPIED
    world = collider(states)
    result = world.sweep([.3, .7, .7], [1.2, .7, .7])
    assert result['kind'] == 'unknown'
    assert result['contact_fraction'] == pytest.approx((.6 - .155 - .3) / .9)
    assert world.sweep([1.2, .7, .7], [.3, .7, .7])['kind'] == 'static_occupied'


def test_outside_and_sphere_boundary():
    world = collider()
    assert not world.clearpose([-.1, .7, .7])
    assert not world.clearpose([.154, .7, .7])
    result = world.sweep([.5, .7, .7], [2., .7, .7])
    assert result['kind'] == 'outside'
    assert result['contact_fraction'] == pytest.approx((1.5 - .155 - .5) / 1.5)
    assert collider(body_radius=1.).sweep([.7, .7, .7], [.7, .7, .7])['fraction'] == 0


def test_moving_obstacle_crosses_stationary_sphere():
    world = collider(body_radius=.1, margin=0.)
    result = world.sweep([.75, .75, .75], [.75, .75, .75], dynamic_obstacles=[{
        'bounds_start': [[0., .5, .5], [.25, 1., 1.]],
        'bounds_end': [[1., .5, .5], [1.25, 1., 1.]], 'id': 'moving-human'}])
    assert result['kind'] == 'dynamic' and result['obstacle_id'] == 'moving-human'
    assert result['dynamic_model'] == 'exact_translating_aabb'
    assert result['contact_fraction'] == pytest.approx(.4)
    assert .39 < result['fraction'] < result['contact_fraction']
    assert result['collision_point'] == [.75, .75, .75]
    json.dumps(result, allow_nan=False)


def test_changing_box_declares_conservative_model():
    result = collider(body_radius=.1, margin=0.).sweep([.75, .75, .75], [.75, .75, .75],
        dynamic_obstacles=[dict(bounds_start=[[0., .5, .5], [.25, 1., 1.]],
                                bounds_end=[[1., .5, .5], [1.4, 1., 1.]], id=1)])
    assert result['dynamic_model'] == 'conservative_swept_aabb_for_changing_bounds'
    assert result['fraction'] == 0.


def test_free_no_collision_and_immutable_grid():
    states = np.full((30, 30, 30), FREE, dtype=np.uint8)
    world = collider(states)
    states[:] = OCCUPIED
    assert world.sweep([.3, .7, .7], [1.2, .7, .7])['fraction'] == 1.
    with pytest.raises(ValueError):
        world.states[0, 0, 0] = 0


def test_frozen_load_hash_and_metadata(tmp_path):
    path = tmp_path/'proxy.npz'
    np.savez_compressed(path, states=np.full((20, 20, 20), FREE, dtype=np.uint8),
        origin=np.zeros(3), voxel_size=.05, schema=SCHEMA,
        source=json.dumps({'scene_sha256': 'scene'}), proxyrecipe=json.dumps({'voxel_size': .05}))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    world = FrozenVoxelCollider.load(path, digest)
    assert world.sha256 == digest and world.metadata['source']['scene_sha256'] == 'scene'
    assert world.clearpose([.5, .5, .5])
    with pytest.raises(ValueError, match='hash mismatch'):
        FrozenVoxelCollider.load(path, '0'*64)
    path.write_bytes(path.read_bytes() + b'mutation')
    with pytest.raises(ValueError, match='hash mismatch'):
        FrozenVoxelCollider.load(path, digest)


@pytest.mark.parametrize('states,origin,size', [
    (np.ones((2, 2, 2)), [0, 0, 0], .05),
    (np.full((2, 2, 2), 3, dtype=np.uint8), [0, 0, 0], .05),
    (np.ones((2, 2), dtype=np.uint8), [0, 0, 0], .05),
    (np.ones((2, 2, 2), dtype=np.uint8), [0, np.nan, 0], .05),
    (np.ones((2, 2, 2), dtype=np.uint8), [0, 0, 0], 0),
])
def test_invalid_grid_rejected(states, origin, size):
    with pytest.raises(ValueError):
        FrozenVoxelCollider(states, origin, size)


def test_three_axis_corner_and_tangent_segment():
    states = np.full((30, 30, 30), FREE, dtype=np.uint8)
    states[15, 15, 15] = OCCUPIED
    world = collider(states, body_radius=.125, margin=0.)
    result = world.sweep([.4, .4, .4], [.9, .9, .9])
    assert result['contact_fraction'] == pytest.approx((.75 - .125 / np.sqrt(3) - .4) / .5)
    # Touching the face edge tangentially still terminates the free prefix.
    result = world.sweep([.4, .625, .775], [.9, .625, .775])
    assert result['contact_fraction'] == pytest.approx(.7)


@pytest.mark.parametrize('field,value', [('schema', 'wrong-schema'),
                                        ('origin', np.array([0., np.inf, 0.])),
                                        ('states', np.ones((3, 3, 3), dtype=object)),
                                        ('proxyrecipe', np.array(['not scalar']))])
def test_load_rejects_bad_schema_geometry_and_pickle(tmp_path, field, value):
    path = tmp_path/'invalid.npz'
    data = dict(schema=SCHEMA, origin=np.zeros(3), voxel_size=.05,
                states=np.ones((3, 3, 3), dtype=np.uint8),
                source='{}', proxyrecipe='{}')
    data[field] = value
    np.savez_compressed(path, **data)
    with pytest.raises(ValueError):
        FrozenVoxelCollider.load(path, hashlib.sha256(path.read_bytes()).hexdigest())
