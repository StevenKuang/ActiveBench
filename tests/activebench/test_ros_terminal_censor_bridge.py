"""Actual DDS terminal censorship must leave an isolated CPU method closable."""
import json
import os
import subprocess
import sys
import threading
import time
import uuid

import numpy as np
import pytest


def test_two_expired_dds_batches_leave_real_method_cancel_and_close_reachable(tmp_path, monkeypatch):
    monkeypatch.setenv('ROS_LOG_DIR', str(tmp_path/'ros-log'))
    pytest.importorskip('rclpy')
    from PIL import Image
    from activebench.ros_bridge import relay
    from activebench.ros_wire import RosWireEndpoint

    episode = 'terminal-censor-' + uuid.uuid4().hex
    setup = time.monotonic() + 10.
    peers, creation_errors = {}, []
    def create(role):
        try:
            peers[role] = RosWireEndpoint(role, episode, 16, 65536, setup,
                tmp_path/(role+'.jsonl'), sensor_payloads=True, reuse_sensor_payloads=True)
        except BaseException as exc:
            creation_errors.append(exc)
    creators = [threading.Thread(target=create, args=(role,)) for role in ('host', 'worker')]
    for thread in creators:
        thread.start()
    for thread in creators:
        thread.join(timeout=11.)
    assert not any(thread.is_alive() for thread in creators) and creation_errors == []
    host, worker = peers['host'], peers['worker']
    process = None
    bridge = None
    results, errors = [], []
    try:
        # The public transport setup has completed; leave metadata admitted in
        # its real bounded DDS receive queue before starting the relay consumer.
        host.mark_setup_complete()
        worker.mark_setup_complete()
        until = time.monotonic()+3.
        while host._sensor_codec.publishers['rgb'].get_subscription_count() < 1:
            assert time.monotonic() < until
            time.sleep(.01)
        epoch = time.monotonic()
        deadline = epoch + 1.5
        def send(payload):
            host.send((json.dumps(dict(protocol='activebench_realtime_rpc_v1',
                episode_id=episode, **payload))+'\n').encode())
        paths = []
        for sequence in range(2):
            path = tmp_path/f'rgb-{sequence}.png'
            Image.fromarray(np.full((3, 4, 3), sequence, dtype=np.uint8)).save(path)
            paths.append(path)
        observation = lambda seq: dict(time=.01, rgb_path=str(paths[seq]),
            depth_path=None, pose=None, intrinsics=None, imu_samples=[], stream_frames=[])
        request = dict(request_id='cached-act', anchor_id='original-anchor',
            submitted_monotonic_s=epoch, deadline_monotonic_s=deadline,
            motion_generation=0, reference_time_s=.01, state_ref=None)
        seed_result, seed_errors = [], []
        def seed_receive():
            try:
                seed_result.append(worker.receive())
            except BaseException as exc:
                seed_errors.append(exc)
        seed_thread = threading.Thread(target=seed_receive)
        seed_thread.start()
        send(dict(op='act', request=request, observation=observation(0)))
        seed_thread.join(timeout=2.)
        assert not seed_thread.is_alive() and seed_errors == [] and len(seed_result) == 1
        assert worker._sensor_codec.stats()['receiver_materialized_catalog_entries'] == 1
        # Both later batches reuse the genuinely materialized RGB descriptor;
        # metadata ACKs complete before the original acquisition cutoff.
        send(dict(op='act', request=request, observation=observation(0)))
        send(dict(op='sensor_cache', sensor_sequence=1, measurement_time_s=.01,
            availability_monotonic_s=epoch+.02, enqueued_monotonic_s=epoch+.03,
            context=dict(epoch_monotonic_s=epoch, deadline_monotonic_s=deadline,
                         input_contract={}), observation=observation(0)))
        assert time.monotonic() < deadline
        assert worker.stats()['queued_messages'] == 2
        while time.monotonic() < deadline:
            time.sleep(min(.01, deadline-time.monotonic()))
        # A real separate CPU interpreter rejects any leaked/partial sensor
        # request. It acknowledges exactly the two original cleanup controls.
        code = '''import json,sys
print(json.dumps({'type':'ready','info':{}}),flush=True)
seen=[]
for line in sys.stdin:
 p=json.loads(line); seen.append(p['op'])
 assert p['op'] in ('cancel','close'), p
 if p['op']=='close':
  assert seen==['cancel','close'],seen
  print(json.dumps({'type':'closed','seen':seen}),flush=True)
  break
else: raise AssertionError('close missing')
'''
        process = subprocess.Popen([sys.executable, '-B', '-c', code],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1'), bufsize=0)
        def run_bridge():
            try:
                results.append(relay(worker, process, max_bytes=65536,
                    setup_deadline=setup, parent_alive=lambda: True))
            except BaseException as exc:
                errors.append(exc)
        bridge = threading.Thread(target=run_bridge, name='test-terminal-relay')
        bridge.start()
        assert json.loads(host.receive())['type'] == 'ready'
        cleanup = time.monotonic()+3.
        send(dict(op='cancel', cleanup_deadline_monotonic_s=cleanup))
        send(dict(op='close', cleanup_deadline_monotonic_s=cleanup))
        closed = json.loads(host.receive())
        assert closed == {'type':'closed', 'seen':['cancel','close']}
        bridge.join(timeout=4.)
        assert not bridge.is_alive() and errors == []
        assert process.wait(timeout=1.) == 0, process.stderr.read().decode()
        stats = results[0]
        assert stats['receiver_stopped'] and stats['method_returncode'] == 0
        assert stats['to_method_frames'] == 2 and stats['sensor_cache_packets'] == 0
        assert worker.stats()['sensor_batches_censored_receive'] == 2
        assert host.stats()['sensor_batches_censored_send'] == 0
        assert host._sensor_acquisition_deadline == worker._sensor_acquisition_deadline == deadline
        assert worker._sensor_codec.stats()['receiver_materialized_catalog_entries'] == 1
        assert worker.stats()['cleanup_complete'] and worker.stats()['executor_thread_stopped']
    finally:
        host.close(deadline_monotonic_s=time.monotonic()+2.)
        worker.close(deadline_monotonic_s=time.monotonic()+2.)
        if process is not None and process.poll() is None:
            process.kill()
            process.communicate(timeout=2.)
        if bridge is not None:
            bridge.join(timeout=2.)
        assert not any(t.name == 'activebench-bridge-input' and t.is_alive()
                       for t in threading.enumerate())
