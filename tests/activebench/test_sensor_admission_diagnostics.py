"""Exact-attempt telemetry must never change consumed-state admission semantics."""
import copy
from types import SimpleNamespace

import pytest

from activebench import realtime_rpc as rpc
from activebench.realtime_protocol import SensorPacket
from activebench.realtime_runner import RealtimeEpisodeRunner
from test_streaming_backpressure import proxy, packet, publication, acknowledge


def state(value):
    return copy.deepcopy((value._last_sensor,value._last_consumed,value._sensor_credit_bytes,
        value._sensor_credits,value._packets,value._imu_rows,list(value._outgoing),value._out_count,value._out_bytes))


@pytest.mark.parametrize('window_blocked,bytes_blocked,mailbox_blocked',[
    (False,False,True),(False,True,False),(False,True,True),
    (True,False,False),(True,False,True),(True,True,False),(True,True,True)])
def test_each_precheck_predicate_and_combination_is_captured_under_condition(monkeypatch,window_blocked,bytes_blocked,mailbox_blocked):
    value=proxy();value.enable_sensor_admission_diagnostics(True)
    window,budget=rpc._sensor_admission_limits(value._max_count,value._max_bytes)
    if window_blocked:value._last_sensor=window-1
    if bytes_blocked:value._sensor_credit_bytes=budget
    if mailbox_blocked:value._out_count=value._max_count
    before=state(value);owned=[]
    def now():owned.append(value._condition._is_owned());return 123.25
    monkeypatch.setattr(rpc.time,'monotonic',now)
    assert value.try_publish_sensor(packet(80)) is False
    snapshot=value.sensor_admission_diagnostics()
    assert owned==[True] and snapshot['attempt_monotonic_s']==123.25
    assert snapshot['phase']=='before_packet_copy' and snapshot['sequence']==80
    assert (snapshot['consumption_window_blocked'],snapshot['sensor_byte_budget_blocked'],snapshot['outbound_mailbox_blocked'])==(window_blocked,bytes_blocked,mailbox_blocked)
    assert snapshot['projected_sensor_bytes_blocked'] is None and snapshot['outbound_bytes_blocked'] is None
    assert before==state(value)


def sizes():
    value=proxy();wire=packet();frame=value._frame('sensor',packet=wire)
    size=len(rpc._encoded(frame));pair=size+len(rpc._encoded(rpc._sensor_ack_frame(value.episode_id,wire)))
    return size,pair


@pytest.mark.parametrize('kind',['sensor_bytes','outbound_bytes','both'])
@pytest.mark.parametrize('excess',[0,1])
def test_encoded_byte_predicates_exact_equality_and_one_byte_over(monkeypatch,kind,excess):
    monkeypatch.setattr(rpc.time,'monotonic',lambda:120.)
    value=proxy();value.enable_sensor_admission_diagnostics(True);size,pair=sizes()
    _,budget=rpc._sensor_admission_limits(value._max_count,value._max_bytes)
    if kind in ('sensor_bytes','both'):value._sensor_credit_bytes=budget-pair+excess
    if kind in ('outbound_bytes','both'):value._out_bytes=value._max_bytes-size+excess
    before=state(value);admitted=value.try_publish_sensor(packet())
    assert admitted is (excess==0)
    snapshot=value.sensor_admission_diagnostics()
    if not excess:assert snapshot is None
    else:
        assert state(value)==before and snapshot['phase']=='encoded_packet'
        assert snapshot['packet_frame_bytes']==size and snapshot['packet_and_ack_bytes']==pair
        assert snapshot['sensor_byte_budget_blocked']==(kind in ('sensor_bytes','both'))
        assert snapshot['outbound_bytes_blocked']==(kind in ('outbound_bytes','both'))
        assert snapshot['outbound_count_blocked'] is False


def test_outbound_count_limit_minus_one_admits_and_limit_defers(monkeypatch):
    monkeypatch.setattr(rpc.time,'monotonic',lambda:120.)
    value=proxy();value.enable_sensor_admission_diagnostics(True);value._out_count=value._max_count-1
    assert value.try_publish_sensor(packet()) is True
    before=state(value);assert value.try_publish_sensor(packet(1)) is False
    assert value.sensor_admission_diagnostics()['outbound_count_blocked'] is True and state(value)==before


def test_default_off_has_no_extra_clock_or_diagnostic_state(monkeypatch):
    value=proxy();value._last_sensor=79;before=state(value)
    def forbidden():raise AssertionError('disabled telemetry read diagnostic clock')
    monkeypatch.setattr(rpc.time,'monotonic',forbidden)
    assert value.try_publish_sensor(None) is False
    assert value.sensor_admission_diagnostics() is None
    value.enable_sensor_admission_diagnostics(False)
    assert not any(name.startswith('_sensor_admission_') for name in value.__dict__)
    assert state(value)==before


def test_captured_attempt_not_later_resampling_and_public_copy_is_isolated(monkeypatch):
    monkeypatch.setattr(rpc.time,'monotonic',lambda:120.)
    value=proxy();value.enable_sensor_admission_diagnostics(True);value._last_sensor=79
    assert not value.try_publish_sensor(packet(80));saved=value.sensor_admission_diagnostics()
    value._last_consumed=79;value._out_count=9
    snapshot=value.sensor_admission_diagnostics();assert snapshot==saved
    snapshot['consumption_window_used']=0
    assert value.sensor_admission_diagnostics()['consumption_window_used']==80
    value.enable_sensor_admission_diagnostics(False);assert value.sensor_admission_diagnostics() is None


def test_ack_never_returns_state_credit_with_telemetry_enabled(monkeypatch):
    monkeypatch.setattr(rpc.time,'monotonic',lambda:120.)
    value=proxy();value.enable_sensor_admission_diagnostics(True)
    for n in range(80):assert value.try_publish_sensor(packet(n));acknowledge(value,n)
    before=state(value);assert not value.try_publish_sensor(packet(80))
    assert value.sensor_admission_diagnostics()['consumption_window_used']==80 and state(value)==before
    value._validate_stream_event(publication(value,0))
    assert value.try_publish_sensor(packet(80)) and value.sensor_admission_diagnostics() is None


@pytest.mark.parametrize('limit',[0,200000])
def test_runner_opt_in_uses_existing_storage_option_only(limit):
    runner=object.__new__(RealtimeEpisodeRunner);runner.config=SimpleNamespace(storage_writer_timing_max_events=limit);runner._now=lambda:1.
    runner._prepare_collision=lambda:(_ for _ in ()).throw(RuntimeError('preflight fixture stop'))
    calls=[];transport=SimpleNamespace(enable_sensor_admission_diagnostics=lambda flag:calls.append(flag))
    with pytest.raises(RuntimeError,match='fixture stop'):runner.run(transport)
    assert calls==([True] if limit else [])


def test_runner_attaches_first_exact_snapshot_once_and_preserves_fifo(monkeypatch):
    monkeypatch.setattr(rpc.time,'monotonic',lambda:120.)
    transport=proxy();transport.enable_sensor_admission_diagnostics(True);transport._last_sensor=79
    original=transport.try_publish_sensor
    def attempt(wire):
        value=original(wire)
        # A state/read thread may change live counters before runner emits.
        transport._last_consumed=79
        return value
    transport.try_publish_sensor=attempt
    runner=object.__new__(RealtimeEpisodeRunner);runner.transport=transport
    runner.config=SimpleNamespace(storage_writer_timing_max_events=200000);runner._now=lambda:120.;runner.deadline=200.
    events=[];runner._emit=lambda kind,**fields:events.append((kind,fields))
    raw=packet(80);record={'packet':SensorPacket.from_dict({k:v for k,v in raw.items() if k not in ('packet_id','observation')})}
    runner._provision_wire=lambda record:raw['observation']
    assert runner._publish_sensor(record) is False
    assert events[0][0]=='sensor_transport_deferred'
    assert events[0][1]['admission_attempt']['consumption_window_used']==80
    transport._last_sensor=79;transport._last_consumed=-1
    assert runner._publish_sensor(record) is False
    assert len(events)==1 and record['_stream_wire']['packet_id']=='fixture:sensor:80'


def test_enable_requires_real_boolean():
    with pytest.raises(ValueError,match='boolean'):proxy().enable_sensor_admission_diagnostics(1)


@pytest.mark.parametrize('invalid',[
    {'schema':'wrong'}, {'sequence':79}, {'packet_id':'fixture:sensor:79'},
    {'schema':None}, {'sequence':None}, {'packet_id':None},
])
def test_runner_rejects_mismatched_attempt_telemetry(invalid):
    captured=dict(schema='activebench_sensor_admission_attempt_v1',sequence=80,packet_id='fixture:sensor:80')
    captured.update(invalid)
    runner=object.__new__(RealtimeEpisodeRunner)
    runner.transport=SimpleNamespace(episode_id='fixture',try_publish_sensor=lambda wire:False,
        sensor_admission_diagnostics=lambda:captured)
    runner.config=SimpleNamespace(storage_writer_timing_max_events=200000)
    runner._now=lambda:120.;runner.deadline=200.
    events=[];runner._emit=lambda kind,**fields:events.append((kind,fields))
    raw=packet(80)
    record={'packet':SensorPacket.from_dict({k:v for k,v in raw.items() if k not in ('packet_id','observation')})}
    runner._provision_wire=lambda record:raw['observation']
    with pytest.raises(RuntimeError,match='telemetry-invalid'):
        runner._publish_sensor(record)
    assert events==[] and record['_stream_wire']['packet_id']=='fixture:sensor:80'
    assert not record.get('_stream_deferred')
