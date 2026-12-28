"""Generic observer boundary: projection, bounded IO and explicit schema plugin."""
import hashlib
import json
import numpy as np
import pytest
from activebench.ros_observer import (
    BASE_FROM_OPTICAL, JsonlTail, LedgerObserver, body_from_optical_pose,
    executed_optical, quaternion_xyzw, checked_json)
from activebench.visualization.mesh import HABITAT_WORLD_FROM_GLB
from activebench.convention import WORLD_YUP_TO_ZUP


def test_renderer_landmark_mesh_axes_and_full_roll():
    optical = executed_optical([1, 2, 3, 0, 0])
    np.testing.assert_allclose(optical[:3, 3], [1, -3, 2])
    camera_point = np.linalg.inv(optical) @ [1, -2, 2, 1]
    np.testing.assert_allclose(camera_point[:3], [0, 0, 1])
    np.testing.assert_allclose(body_from_optical_pose(optical)[:3, :3] @ BASE_FROM_OPTICAL, optical[:3, :3])
    np.testing.assert_allclose(WORLD_YUP_TO_ZUP @ HABITAT_WORLD_FROM_GLB, np.eye(4))
    angle = .38
    matrix = np.eye(4)
    matrix[:3, :3] = [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    np.testing.assert_allclose(np.abs(quaternion_xyzw(matrix)), [0, 0, np.sin(angle/2), np.cos(angle/2)], atol=1e-7)


def test_tail_split_oversize_and_rotation_keep_bounded_state(tmp_path):
    path = tmp_path / 'rows.jsonl'
    tail = JsonlTail(path, max_read_bytes=32, max_line_bytes=40)
    assert tail.poll() == []
    path.write_bytes(b'{"a":')
    assert tail.poll() == []
    with path.open('ab') as stream:
        stream.write(b'1}\ninvalid\n' + b'x' * 80 + b'\n{"a":2}\n')
    rows = []
    for _ in range(8):
        rows.extend(tail.poll())
        assert len(tail.partial) <= 40
    assert rows == [{'a': 1}, {'a': 2}] and tail.malformed == 1 and tail.oversized == 1
    replacement = tmp_path / 'replacement'
    replacement.write_text('{"new":true}\n')
    replacement.replace(path)
    assert tail.poll() == [{'new': True}] and tail.resets == 1


def test_estimate_requires_explicit_decoder_and_never_falls_back_to_gt(tmp_path):
    payload = tmp_path / 'state.json'
    payload.write_text('{"schema":"fixture_only"}')
    with pytest.raises(ValueError, match='byte bound'):
        checked_json(payload, tmp_path, limit=2)
    with pytest.raises(ValueError, match='escaped'):
        checked_json(tmp_path.parent / 'outside.json', tmp_path)
    publication = {'type': 'state_validated', 'eligible_online': True,
        'state_ref': {'revision': 1, 'payload_ref': str(payload), 'source_watermark_s': .5},
        'payload_sha256': hashlib.sha256(payload.read_bytes()).hexdigest()}
    events = tmp_path / 'runtime-events.jsonl'
    events.write_text(json.dumps(publication) + '\n')
    generic = LedgerObserver(tmp_path)
    generic.poll()
    assert generic.estimate is None and 'no explicit' in generic.estimated_status
    matrix = np.eye(4)
    def decoder(pub, *, episode_root, epoch_monotonic_s, episode_id):
        return {'episode_id': 'fixture', 'revision': 1, 'status': 'fixture unaligned',
            'estimate': {'revision': 1, 'matrix': matrix, 'time_s': .5, 'frame': 'map_fixture', 'kind': 'fixture'}}
    observer = LedgerObserver(tmp_path, max_path_points=2, estimate_decoder=decoder)
    observer.poll()
    assert observer.estimate['frame'] == 'map_fixture'
    # A committed newer corrupt payload must clear the prior display estimate.
    publication['state_ref']['revision'] = 2
    publication['payload_sha256'] = '0' * 64
    with events.open('a') as stream:
        stream.write(json.dumps(publication) + '\n')
    observer.pose = executed_optical([1, 2, 3, 0, 0])
    observer.poll()
    assert observer.estimate is None and observer.pose is not None
    assert 'SHA256' in observer.estimated_status
