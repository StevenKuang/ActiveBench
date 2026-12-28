"""Storage reuse stays optional, episode-scoped, and behind typed DDS."""
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
import time

import pytest

from activebench import realtime_rpc, ros_wire


class LocalEndpoint(ros_wire.RosWireEndpoint):
    def _create_ros(self):
        pass

    def _discover(self):
        pass


@pytest.mark.parametrize('explicit,payloads,expected', [
    (None, True, True), (False, True, False), ('', True, False),
    (None, False, False),
])
def test_wire_storage_optout_and_inherited_bridge_environment(
        tmp_path, monkeypatch, explicit, payloads, expected):
    root = tmp_path / 'episode' / 'stream'
    monkeypatch.setenv('ACTIVEBENCH_ROS_CANONICAL_SENSOR_DIR', str(root))
    endpoint = LocalEndpoint('worker', 'storage-test', 8, 4096,
        time.monotonic()+5, tmp_path/'wire.jsonl', sensor_payloads=payloads,
        canonical_sensor_dir=explicit)
    try:
        assert endpoint._canonical_sensor_dir == (root if expected else None)
        assert not root.exists()  # Transport setup precedes the first capture.
        storage = endpoint.metadata()['sensor_storage']
        assert storage['canonical_sensor_dir'] == (str(root) if expected else None)
        if payloads:
            assert storage['payload_source'] == 'typed_dds_messages'
            assert storage['policy'] == ('same_host_verified_hardlink_v1' if expected
                                         else 'receiver_materialized_v1')
        else:
            assert storage['policy'] == 'rpc_references_v1'
            assert storage['payload_source'] == 'rpc_envelope'
    finally:
        endpoint.close()


@pytest.mark.parametrize('invalid', ['relative/stream', True])
def test_wire_rejects_unbounded_canonical_path_before_ros_setup(tmp_path, invalid):
    with pytest.raises(ValueError, match='absolute episode path'):
        LocalEndpoint('host', 'storage-test', 8, 4096, time.monotonic()+5,
            tmp_path/'wire.jsonl', sensor_payloads=True, canonical_sensor_dir=invalid)
    assert not (tmp_path / 'wire.jsonl').exists()


@pytest.mark.parametrize('case', ['enabled', 'empty_environment', 'foreign_environment',
    'payloads_disabled', 'implicit_state_root', 'custom_state_root'])
def test_proxy_binds_host_and_bridge_to_the_same_declared_episode(
        tmp_path, monkeypatch, case):
    captured = {}
    def popen(command, **kwargs):
        captured['environment'] = kwargs['env']
        return SimpleNamespace(pid=99999999, stdin=BytesIO(), stdout=BytesIO(),
            poll=lambda: 0)
    class Wire:
        def __init__(self, **kwargs): captured['wire'] = kwargs
        def set_peer_alive(self, callback): pass
        def close(self, **kwargs): pass
        def stats(self):
            return dict(cleanup_complete=True, executor_thread_stopped=True,
                cleanup_thread_stopped=True)
    monkeypatch.delenv('ACTIVEBENCH_ROS_CANONICAL_SENSOR_DIR', raising=False)
    if case == 'empty_environment':
        monkeypatch.setenv('ACTIVEBENCH_ROS_CANONICAL_SENSOR_DIR', '')
    elif case == 'foreign_environment':
        monkeypatch.setenv('ACTIVEBENCH_ROS_CANONICAL_SENSOR_DIR', '/old/episode/stream')
    monkeypatch.setattr(realtime_rpc.subprocess, 'Popen', popen)
    monkeypatch.setattr(ros_wire, 'RosWireEndpoint', Wire)
    monkeypatch.setattr(realtime_rpc.RealtimeProcessProxy, '_write_loop', lambda self: None)
    monkeypatch.setattr(realtime_rpc.RealtimeProcessProxy, '_read_loop', lambda self: None)
    monkeypatch.setattr(realtime_rpc.RealtimeProcessProxy, '_owned_processes', lambda self: [])
    episode = tmp_path / 'episode'
    state_root = (None if case == 'implicit_state_root'
        else episode / ('custom-state' if case == 'custom_state_root' else 'method'))
    proxy = realtime_rpc.RealtimeProcessProxy('random', {}, '/python',
        output_dir=episode/'runtime_worker', state_root=state_root,
        transport='ros2_v1', ros_python='/ros-python',
        ros_sensor_payloads=case != 'payloads_disabled')
    try:
        enabled = case in ('enabled', 'foreign_environment')
        expected = episode / 'stream' if enabled else False
        assert captured['wire']['canonical_sensor_dir'] == expected
        assert captured['environment']['ACTIVEBENCH_ROS_CANONICAL_SENSOR_DIR'] == (
            str(expected) if enabled else '')
        assert not (episode / 'stream').exists()
    finally:
        proxy.close()
