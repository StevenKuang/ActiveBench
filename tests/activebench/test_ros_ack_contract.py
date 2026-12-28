"""Admission ACK recovery keeps exact identity, one commit and the original clock."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from types import SimpleNamespace
import time
import uuid
import pytest
from activebench import ros_wire as wire


class LocalEndpoint(wire.RosWireEndpoint):
    def _create_ros(self):
        self._String = SimpleNamespace
    def _discover(self):
        pass


def local_pair(tmp_path):
    ends=[LocalEndpoint(role,'cpu-ack-test',8,4096,time.monotonic()+5,tmp_path/(role+'.jsonl'))
          for role in ('host','worker')]
    host,worker=ends
    host._data_pub=SimpleNamespace(publish=worker._on_data)
    worker._data_pub=SimpleNamespace(publish=host._on_data)
    host._ack_pub=SimpleNamespace(publish=worker._on_ack)
    worker._ack_pub=SimpleNamespace(publish=host._on_ack)
    for endpoint in ends:endpoint.mark_setup_complete()
    return ends


def test_first_ack_loss_recovers_one_commit_without_sensor_reflush(tmp_path,monkeypatch):
    monkeypatch.setattr(wire,'ACK_TIMEOUT_S',.12)
    monkeypatch.setattr(wire,'ACK_RETRY_INTERVAL_S',.02,raising=False)
    host,worker=local_pair(tmp_path)
    acknowledgments=[]
    def ack(message):
        acknowledgments.append(message.data)
        if len(acknowledgments)>1:host._on_ack(message)
    worker._ack_pub=SimpleNamespace(publish=ack)
    try:
        host.send(b'{"op":"act","request":{"anchor_id":"fixed","created":123}}')
        assert worker.stats()['received']==1 and worker.stats()['queued_messages']==1
        assert host.stats()['acknowledged']==1 and len(acknowledgments)==2
        assert acknowledgments[0]==acknowledgments[1]
        records=[json.loads(line) for line in (tmp_path/'host.jsonl').read_text().splitlines()]
        attempts=[record for record in records if record['event'] in ('send','send_retry')]
        assert len(attempts)==2
        assert len({(record['sequence'],record['sha256'],record['input_bytes']) for record in attempts})==1
        assert attempts[1]['deadline_monotonic_s']==host._pending_deadline
        assert worker.receive()==b'{"op":"act","request":{"anchor_id":"fixed","created":123}}'
    finally:
        host.close();worker.close()


def test_replayed_payload_is_not_readmitted_even_after_consumer_drains_queue(tmp_path):
    host,worker=local_pair(tmp_path)
    data=b'{"op":"once"}'
    message=SimpleNamespace(data=wire.encode_frame(data,host.episode_id,'host',1,host.max_bytes))
    # Collect ACKs without a pending sender; exercise only receiver admission.
    acks=[];worker._ack_pub=SimpleNamespace(publish=lambda message:acks.append(message.data))
    try:
        worker._on_data(message)
        assert worker.receive()==data
        worker._on_data(message)
        assert worker.stats()['received']==1 and worker.stats()['queued_messages']==0
        assert worker.stats()['duplicate_data_frames']==1 and acks[0]==acks[1]
        assert worker.stats()['error'] is None
    finally:host.close();worker.close()


def test_conflicting_duplicate_identity_fails_closed(tmp_path):
    host,worker=local_pair(tmp_path)
    worker._ack_pub=SimpleNamespace(publish=lambda message:None)
    try:
        worker._on_data(SimpleNamespace(data=wire.encode_frame(b'original',host.episode_id,'host',1,4096)))
        worker._on_data(SimpleNamespace(data=wire.encode_frame(b'conflict',host.episode_id,'host',1,4096)))
        assert worker.stats()['received']==1
        assert 'conflicts' in worker.stats()['error']
    finally:host.close();worker.close()


def test_late_previous_ack_cannot_complete_next_inflight_frame(tmp_path):
    host,worker=local_pair(tmp_path)
    acks=[]
    def collect(message):
        acks.append(message)
        if len(acks)==1:host._on_ack(message)
    worker._ack_pub=SimpleNamespace(publish=collect)
    try:
        host.send(b'first')
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(host.send,b'second')
            end=time.monotonic()+1
            while len(acks)<2 and time.monotonic()<end:time.sleep(.001)
            host._on_ack(acks[0])
            assert host._pending['sequence']==2 and not future.done()
            host._on_ack(acks[1])
            future.result(timeout=1)
        assert host.stats()['acknowledged']==2 and worker.stats()['received']==2
    finally:host.close();worker.close()


def test_all_ack_loss_stops_at_original_deadline_and_never_advances_sequence(tmp_path,monkeypatch):
    monkeypatch.setattr(wire,'ACK_TIMEOUT_S',.1)
    monkeypatch.setattr(wire,'ACK_RETRY_INTERVAL_S',.015)
    host,worker=local_pair(tmp_path)
    worker._ack_pub=SimpleNamespace(publish=lambda message:None)
    try:
        started=time.monotonic()
        with pytest.raises(wire.RosWireTimeout,match='original deadline'):
            host.send(b'{"op":"act","anchor":"original"}')
        elapsed=time.monotonic()-started
        assert .09<=elapsed<.3
        assert host.stats()['tx_sequence']==0 and worker.stats()['received']==1
        assert host.stats()['metadata_retransmissions']>0
    finally:host.close();worker.close()


def test_sensor_codec_encode_and_flush_run_once_after_metadata_retry(tmp_path,monkeypatch):
    monkeypatch.setattr(wire,'ACK_TIMEOUT_S',.2)
    monkeypatch.setattr(wire,'ACK_RETRY_INTERVAL_S',.02)
    host,worker=local_pair(tmp_path)
    calls=[]
    host._sensor_deadline=lambda data:123.
    host._sensor_codec=SimpleNamespace(encode=lambda data:calls.append('encode') or data,
        batch_has_sensors=False,flush_outgoing=lambda **kwargs:calls.append(('flush',kwargs)),
        close=lambda:None,stats=lambda:{})
    acks=[]
    def publish(message):
        acks.append(message)
        if len(acks)>1:host._on_ack(message)
    worker._ack_pub=SimpleNamespace(publish=publish)
    try:
        host.send(b'{"op":"act","anchor":"unchanged"}')
        assert calls==['encode',('flush',{'deadline_monotonic_s':123.})]
        assert worker.stats()['received']==1
    finally:host.close();worker.close()


def test_real_ros_drop_first_ack_recovers_without_duplicate_delivery(tmp_path):
    pytest.importorskip('rclpy')
    episode='ack-fault-'+uuid.uuid4().hex
    ends=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        deadline=time.monotonic()+5
        futures=[pool.submit(wire.RosWireEndpoint,role,episode,8,4096,deadline,
                             tmp_path/(role+'.jsonl'),sensor_payloads=False) for role in ('host','worker')]
        try:
            ends=[future.result(timeout=6) for future in futures]
            host,worker=ends
            for endpoint in ends:endpoint.mark_setup_complete()
            original=worker._ack_pub
            attempts=[]
            def fault_publish(message):
                attempts.append(message.data)
                if len(attempts)>1:original.publish(message)
            worker._ack_pub=SimpleNamespace(publish=fault_publish)
            host.send(b'{"op":"act","anchor":"fixed","created":123}')
            assert worker.receive()==b'{"op":"act","anchor":"fixed","created":123}'
            assert host.stats()['acknowledged']==1 and worker.stats()['received']==1
            assert host.stats()['metadata_retransmissions']==1
            assert worker.stats()['duplicate_data_frames']==1
            assert attempts[0]==attempts[1]
        finally:
            for endpoint in ends:endpoint.close(deadline_monotonic_s=time.monotonic()+1)


def test_ack_arriving_after_original_deadline_cannot_complete_send(tmp_path,monkeypatch):
    monkeypatch.setattr(wire,'ACK_TIMEOUT_S',.02)
    host,worker=local_pair(tmp_path)
    def late(message):
        time.sleep(.03)
        host._on_ack(message)
    worker._ack_pub=SimpleNamespace(publish=late)
    try:
        with pytest.raises(wire.RosWireTimeout,match='after original deadline'):
            host.send(b'late-ack')
        assert host.stats()['acknowledged']==0 and host.stats()['tx_sequence']==0
    finally:host.close();worker.close()


def test_isolated_ros_process_first_ack_loss_preserves_single_operation(tmp_path):
    pytest.importorskip('rclpy')
    import os
    import subprocess
    import sys
    from pathlib import Path
    episode='ack-process-'+uuid.uuid4().hex
    program='''
import json,sys,time
from pathlib import Path
from types import SimpleNamespace
from activebench.ros_wire import RosWireEndpoint
endpoint=RosWireEndpoint('worker',sys.argv[1],8,4096,time.monotonic()+6,Path(sys.argv[2])/'peer.jsonl',sensor_payloads=False)
endpoint.mark_setup_complete()
original=endpoint._ack_pub
acks=[]
def publish(message):
    acks.append(message.data)
    if len(acks)>1:original.publish(message)
endpoint._ack_pub=SimpleNamespace(publish=publish)
try:
    assert endpoint.receive()==b'{"op":"once","anchor":"original"}'
    assert endpoint.receive()==b'finish'
    endpoint.send(json.dumps({'received':endpoint.stats()['received'],'duplicates':endpoint.stats()['duplicate_data_frames']}).encode())
    sys.stdin.readline()
finally:
    endpoint.close(deadline_monotonic_s=time.monotonic()+1)
'''
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
    env['PYTHONPATH']=str(Path(__file__).resolve().parents[2]/'src')+os.pathsep+env.get('PYTHONPATH','')
    peer=subprocess.Popen([sys.executable,'-B','-c',program,episode,str(tmp_path)],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env)
    host=None
    try:
        host=wire.RosWireEndpoint('host',episode,8,4096,time.monotonic()+6,tmp_path/'host.jsonl',sensor_payloads=False)
        host.mark_setup_complete()
        host.send(b'{"op":"once","anchor":"original"}')
        host.send(b'finish')
        result=json.loads(host.receive())
        assert result=={'received':2,'duplicates':1}
        assert host.stats()['metadata_retransmissions']==1
        output,error=peer.communicate(input='close\n',timeout=3)
        assert peer.returncode==0,error
    finally:
        if host is not None:host.close(deadline_monotonic_s=time.monotonic()+1)
        if peer.poll() is None:
            peer.kill();peer.communicate(timeout=2)
