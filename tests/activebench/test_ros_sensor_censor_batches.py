"""Bounded terminal batch censorship: exact identity, atomic failure, no credit."""
import copy
import hashlib
import json
import threading
import time
from types import SimpleNamespace

import pytest

from activebench.ros_sensors import MARKER, POLICY, RosSensorCodec, SensorPayloadError, SensorPayloadDeadline


def descriptor(number=1):
    return {MARKER: POLICY, 'id': 'abs_'+f'{number:032x}', 'kind': 'rgb',
            'size': 3, 'sha256': hashlib.sha256(b'rgb').hexdigest(),
            'schema': {'measurement_time_s': .1}}


def batch(*items, serial=0):
    return json.dumps({'serial': serial, 'assets': list(items)}, separators=(',', ':')).encode()


@pytest.fixture
def codec():
    # Constructor-free transport state; actual DDS+relay lifecycle is tested in
    # test_ros_terminal_censor_bridge.py. No filesystem or native method needed.
    c = object.__new__(RosSensorCodec)
    c.max_bytes, c.max_messages = 65536, 16
    c.condition = threading.Condition()
    c.error, c.closed = None, False
    c._incoming_censor_batches = {}
    c._incoming_censor_bytes = c._peak_incoming_censor_batches = c._peak_incoming_censor_bytes = 0
    c.discarded_assets, c.pending, c._pending_arrival, c.materialized = {}, {}, {}, {}
    c.pending_bytes = 0
    c.counts = dict(censored_incoming_batches=0, discarded_pending_assets=0, discarded_late_assets=0,
                    late_consumption_acks=0)
    c.expired_ack_ids, c.outgoing = set(), []
    c.awaiting_ack, c.acknowledged = None, False
    c.ack_publisher = SimpleNamespace(publish=lambda _: pytest.fail('censored asset must not be ACKed'))
    return c


def snapshot(c):
    return copy.deepcopy((c._incoming_censor_batches, c._incoming_censor_bytes,
        c.discarded_assets, c.pending, c.pending_bytes, c._pending_arrival, c.counts))


def test_distinct_union_old_key_idempotence_and_close(codec):
    a, b = batch(descriptor()), batch(descriptor(2))
    codec.censor_incoming(a);codec.censor_incoming(b)
    state = snapshot(codec)
    codec.censor_incoming(a)
    assert snapshot(codec) == state
    assert len(codec.discarded_assets) == 2
    assert codec._incoming_censor_bytes == len(a)+len(b)
    assert codec._peak_incoming_censor_batches == 2
    assert codec._peak_incoming_censor_bytes == len(a)+len(b)
    codec.close()
    assert not codec.discarded_assets and not codec._incoming_censor_batches
    assert codec._incoming_censor_bytes == 0
    assert codec._peak_incoming_censor_batches == 2


@pytest.mark.parametrize('bound', ['jobs', 'bytes'])
def test_existing_aggregate_bounds_and_idempotence_at_capacity(codec, bound):
    a, b = batch(descriptor()), batch(descriptor(2))
    if bound == 'jobs': codec.max_messages = 1
    else: codec.max_bytes = len(a)+len(b)-1
    codec.censor_incoming(a);state=snapshot(codec)
    with pytest.raises(SensorPayloadError, match='aggregate bound'):
        codec.censor_incoming(b)
    assert snapshot(codec)==state
    codec.censor_incoming(a)
    assert snapshot(codec)==state


@pytest.mark.parametrize('field,value', [('kind','depth'),('size',4),('sha256','a'*64),
    ('schema',{'measurement_time_s':.2})])
def test_cross_batch_binding_conflict_is_atomic(codec,field,value):
    d=descriptor();codec.censor_incoming(batch(d));state=snapshot(codec)
    changed=copy.deepcopy(d);changed[field]=value
    with pytest.raises(SensorPayloadError,match='conflicting'):
        codec.censor_incoming(batch(descriptor(2),changed,serial=1))
    assert snapshot(codec)==state


@pytest.mark.parametrize('change', [lambda d:d.update(extra=True),lambda d:d.pop('schema'),
    lambda d:d.update(id='abs_'+'z'*32),lambda d:d.update(kind='other'),lambda d:d.update(size=True),
    lambda d:d.update(size=0),lambda d:d.update(sha256='x'*64),lambda d:d.update(schema=[]),
    lambda d:d.update(schema={'measurement_time_s':float('nan')}),
    lambda d:d.update(schema={'measurement_time_s':True}),
    lambda d:d.update(schema={'measurement_time_s':.1,'unexpected':1}),
    lambda d:d.update(**{MARKER:'other'})])
def test_invalid_descriptor_cannot_be_hidden_by_deadline(codec,change):
    d=descriptor();change(d);state=snapshot(codec)
    with pytest.raises(SensorPayloadError,match='invalid censored'):
        codec.censor_incoming(batch(d))
    assert snapshot(codec)==state


def test_all_pending_payloads_validated_before_any_mutation(codec):
    a,b=descriptor(),descriptor(2)
    codec.pending={a['id']:('rgb',None,3,a['sha256']),b['id']:('rgb',None,3,'b'*64)}
    codec.pending_bytes=6;codec._pending_arrival={a['id']:1,b['id']:2}
    state=snapshot(codec)
    with pytest.raises(SensorPayloadError,match='pending sensor payload integrity'):
        codec.censor_incoming(batch(a,b))
    assert snapshot(codec)==state
    codec.pending[b['id']]=('rgb',None,3,b['sha256'])
    codec.censor_incoming(batch(a,b))
    assert not codec.pending and codec.pending_bytes==0 and not codec._pending_arrival
    assert codec.counts['discarded_pending_assets']==2


def test_in_batch_conflict_and_materialized_conflict_atomic(codec):
    d=descriptor();other=copy.deepcopy(d);other['schema']['measurement_time_s']=.2
    with pytest.raises(SensorPayloadError,match='conflicting'):
        codec.censor_incoming(batch(d,other))
    codec.materialized[d['id']]=(other,None,None,None);state=snapshot(codec)
    with pytest.raises(SensorPayloadError,match='materialized'):
        codec.censor_incoming(batch(d))
    assert snapshot(codec)==state


def test_exact_late_payload_discard_no_ack_and_corruption_fatal(codec,monkeypatch):
    import activebench.ros_sensors as module
    a,b=descriptor(),descriptor(2);codec.censor_incoming(batch(a));codec.censor_incoming(batch(b))
    monkeypatch.setattr(module,'_payload',lambda kind,message:message.payload)
    codec._receive('rgb',SimpleNamespace(header=SimpleNamespace(frame_id=a['id']),payload=b'rgb'))
    codec._receive('rgb',SimpleNamespace(header=SimpleNamespace(frame_id=b['id']),payload=b'rgb'))
    assert codec.counts['discarded_late_assets']==2 and not codec.pending and codec.error is None
    codec._receive('rgb',SimpleNamespace(header=SimpleNamespace(frame_id=a['id']),payload=b'bad'))
    with pytest.raises(SensorPayloadError,match='late censored sensor payload integrity'):
        codec._check()


def test_unknown_ack_remains_fatal_and_no_deadline_extension(codec):
    codec.censor_incoming(batch(descriptor()))
    with pytest.raises(SensorPayloadDeadline):
        codec._take(descriptor(2),'rgb',time.monotonic()-1)
    codec._acknowledge(SimpleNamespace(data='unknown'))
    with pytest.raises(SensorPayloadError,match='unexpected or duplicate'):
        codec._check()
