"""Configured cleanup bounds do not alter acquisition or restart on close."""
import threading
from types import SimpleNamespace

import pytest

from activebench import realtime_rpc as rpc


def proxy(monkeypatch, grace=30.):
    value=rpc.RealtimeProcessProxy.__new__(rpc.RealtimeProcessProxy)
    value._condition=threading.Condition();value._cancelled=value._stopping=False
    value._streaming_cleanup_grace_s=grace;value._streaming_cleanup_control_cached=None
    value._legacy_drain_timeout_s=0.;value._capabilities={'execution':'streaming'}
    value._frame=lambda op,**kw:dict(op=op,**kw)
    value.frames=[];value._enqueue=lambda frame,**kw:value.frames.append(frame)
    return value


def test_first_cancel_configured_long_grace_and_close_reuses_absolute_bounds(monkeypatch):
    clock=[100.];monkeypatch.setattr(rpc.time,'monotonic',lambda:clock[0])
    value=proxy(monkeypatch);value.cancel('budget')
    frame=value.frames[0]
    assert frame['cleanup_deadline_monotonic_s']==130.
    assert frame['method_cleanup_deadline_monotonic_s']==128.
    clock[0]=107.;value.cancel('again')
    assert len(value.frames)==1
    assert value._streaming_cleanup_control(30.)=={k:frame[k]for k in
        ('cleanup_deadline_monotonic_s','method_cleanup_deadline_monotonic_s')}
    shorter=value._streaming_cleanup_control(3.)
    assert shorter['cleanup_deadline_monotonic_s']==110.
    assert shorter['method_cleanup_deadline_monotonic_s']==pytest.approx(109.4)
    clock[0]=111.
    assert value._streaming_cleanup_control(30.)==shorter


def test_default_four_second_fallback_has_bounded_transport_reserve(monkeypatch):
    monkeypatch.setattr(rpc.time,'monotonic',lambda:100.)
    value=proxy(monkeypatch);del value._streaming_cleanup_grace_s
    assert value._streaming_cleanup_control()==dict(cleanup_deadline_monotonic_s=104.,
        method_cleanup_deadline_monotonic_s=103.2)


def worker(monkeypatch,tmp_path):
    monkeypatch.setenv('ACTIVEBENCH_RUNTIME_MAX_PENDING_MESSAGES','16')
    monkeypatch.setenv('ACTIVEBENCH_RUNTIME_STATE_ROOT',str(tmp_path))
    calls=[]
    agent=SimpleNamespace(cancel_streaming=lambda reason,**kw:calls.append(('cancel',kw['deadline_monotonic_s'])),
        close_streaming=lambda **kw:(calls.append(('close',kw['deadline_monotonic_s']))or
            dict(perception_stopped=True,method_threads_stopped=True)))
    value=rpc._StreamingWorker(agent,None,{},dict(options={}),None,None,'fixture',65536)
    value.planner=SimpleNamespace(join=lambda timeout:calls.append(('join',timeout)),is_alive=lambda:False)
    value.planner_cleanup_completed=True
    return value,calls


def test_worker_accepts_long_inner_bound_and_records_outer(monkeypatch,tmp_path):
    monkeypatch.setattr(rpc.time,'monotonic',lambda:100.)
    value,calls=worker(monkeypatch,tmp_path)
    receipt=value._shutdown(dict(reason='budget',cleanup_deadline_monotonic_s=130.,method_cleanup_deadline_monotonic_s=128.))
    assert calls==[('cancel',128.),('close',128.),('join',28.)]
    assert receipt['clean'] and receipt['cleanup_deadline_monotonic_s']==128.
    assert receipt['cleanup_transport_deadline_monotonic_s']==130.
    assert receipt['cleanup_transport_reserve_s']==2.
    assert receipt['acquisition_credit_added'] is False


@pytest.mark.parametrize('payload',[
    dict(cleanup_deadline_monotonic_s=float('inf')),
    dict(cleanup_deadline_monotonic_s=130.,method_cleanup_deadline_monotonic_s=float('nan')),
    dict(cleanup_deadline_monotonic_s=130.,method_cleanup_deadline_monotonic_s=131.),
    dict(cleanup_deadline_monotonic_s=True),
])
def test_worker_invalid_bounds_fail_before_method_callbacks(monkeypatch,tmp_path,payload):
    monkeypatch.setattr(rpc.time,'monotonic',lambda:100.)
    value,calls=worker(monkeypatch,tmp_path)
    with pytest.raises(ValueError):value._shutdown(payload)
    assert calls==[]


def test_expired_deadline_is_not_renewed(monkeypatch,tmp_path):
    monkeypatch.setattr(rpc.time,'monotonic',lambda:140.)
    value,calls=worker(monkeypatch,tmp_path)
    receipt=value._shutdown(dict(cleanup_deadline_monotonic_s=130.,method_cleanup_deadline_monotonic_s=128.))
    assert not receipt['clean'] and receipt['cleanup_deadline_monotonic_s']==128.
    assert ('join',0.)in calls


@pytest.mark.parametrize('transport',['pipe','ros2_v1'])
def test_real_cpu_close_over_four_seconds_keeps_acquisition_clock(tmp_path,monkeypatch,transport):
    if transport=='ros2_v1':pytest.importorskip('rclpy')
    import json
    import sys
    import time
    from test_realtime_deadline_cancellation import FACTORY
    from platform_fixture import specification, Sim
    from activebench.realtime_runner import run_realtime_episode
    monkeypatch.setenv('ROS_LOG_DIR',str(tmp_path/'ros-log'))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    factory=tmp_path/'slow_close.py'
    factory.write_text(FACTORY.replace("self.record('close', **kwargs)",
        "self.record('close', **kwargs)\n        __import__('time').sleep(4.2)"))
    log=tmp_path/'agent.jsonl'
    value=rpc.RealtimeProcessProxy(str(factory)+':build',dict(log=str(log)),sys.executable,
        output_dir=tmp_path/'worker',state_root=tmp_path/'method',transport=transport,
        ros_python=sys.executable if transport=='ros2_v1'else None,
        ros_sensor_payloads=transport=='ros2_v1',setup_timeout_s=10.,streaming_cleanup_grace_s=8.)
    spec=specification(scheduling='overlap',rgb_hz=2.,decision_hz=2.,setup_timeout_s=10.,cleanup_grace_s=8.)
    spec.reconstruction_interval=.5;spec.max_sim_time=.3;spec.max_captures=100
    try:result=run_realtime_episode(spec,value,tmp_path/'episode',Sim())
    finally:cleanup=value.close(grace_s=8.)
    assert result['failure']is None
    manifest=json.loads((tmp_path/'episode/manifest.json').read_text())
    assert manifest['clock']['final_sim_time']==.3
    assert .3<=manifest['clock']['actual_acquisition_wall_s']<1.
    shutdown=cleanup['worker_cleanup']
    assert shutdown['clean'] and shutdown['cleanup_completed_monotonic_s']-shutdown['cleanup_began_monotonic_s']>=4.2
    assert shutdown['cleanup_completed_monotonic_s']<shutdown['cleanup_deadline_monotonic_s']
    assert shutdown['acquisition_credit_added']is False
    assert cleanup['returncode']==0 and cleanup['reaped'] and cleanup['threads_stopped']
    assert cleanup['remaining_owned_pids']==cleanup['signalled']==[]
    records=[json.loads(l)for l in log.read_text().splitlines()]
    assert not any(r['kind']=='eos'for r in records)
    cancel=next(r for r in records if r['kind']=='cancel')
    close=next(r for r in records if r['kind']=='close')
    assert cancel['deadline_monotonic_s']==close['deadline_monotonic_s']==shutdown['cleanup_deadline_monotonic_s']
