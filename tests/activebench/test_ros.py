"""Real CPU DDS boundary, plus corruption and absent-peer failure contracts."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid

import pytest
from activebench.ros_wire import (RosWireEndpoint, RosWireError, RosWireOverflow,
    RosWireProtocolError, encode_frame, validate_frame)


def test_wire_identity_corruption_order_and_size_fail_closed():
    data = b'{"op":"sensor","imu":[[0,1,2,3,4,5,6]]}'
    text = encode_frame(data, 'episode', 'host', 1, 128)
    options = dict(episode_id='episode', role='host', sequence=1, max_bytes=128)
    assert validate_frame(text, **options)[0] == data
    for changes in ({'episode_id': 'other'}, {'role': 'worker'}, {'sequence': True},
                    {'sequence': 2}, {'sha256': '0' * 64}, {'payload_b64': '%%%='}):
        with pytest.raises((RosWireProtocolError, RosWireOverflow)):
            validate_frame(json.dumps(dict(json.loads(text), **changes)), **options)
    with pytest.raises(RosWireOverflow):
        encode_frame(b'x' * 129, 'episode', 'host', 1, 128)


def test_real_two_process_dds_sensor_anchored_action_and_feedback(tmp_path):
    pytest.importorskip('rclpy')
    episode = 'platform-test-' + uuid.uuid4().hex
    script = Path(__file__).parent / 'fixtures/ros_peer.py'
    peer = subprocess.Popen([sys.executable, str(script), '--episode', episode, '--out', str(tmp_path)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    endpoint = None
    try:
        endpoint = RosWireEndpoint('host', episode, 4, 16384, time.monotonic()+8, tmp_path/'host-wire.jsonl')
        endpoint.send(json.dumps({'op': 'sensor', 'anchor_id': 'original-anchor',
            'measurement_time_s': 0., 'rgb8': [10, 20, 30], 'imu': [[0, 1, 2, 3, 4, 5, 6]]}).encode())
        action = json.loads(endpoint.receive())
        assert action['anchor_id'] == 'original-anchor' and action['action']['kind'] == 'hover'
        endpoint.send(json.dumps({'op': 'feedback', 'event': 'command_completed', 'anchor_id': 'original-anchor'}).encode())
        assert json.loads(endpoint.receive())['op'] == 'feedback_received'
        output = peer.communicate(timeout=5)[0]
        assert peer.returncode == 0, output
    finally:
        if endpoint is not None:
            endpoint.close(deadline_monotonic_s=time.monotonic()+1.)
        if peer.poll() is None:
            peer.kill()
            peer.communicate(timeout=2)


def test_absent_dds_peer_obeys_original_setup_deadline(tmp_path):
    pytest.importorskip('rclpy')
    started = time.monotonic()
    with pytest.raises(RosWireError, match='discovery|deadline'):
        RosWireEndpoint('host', 'absent-' + uuid.uuid4().hex, 2, 1024,
            started+.3, tmp_path/'absent-peer.jsonl')
    assert time.monotonic()-started < 2.
