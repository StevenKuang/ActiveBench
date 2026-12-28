"""Owner-loop stall receipts (realtime_runner) and the campaign launch gate's machine-idle check
(realtime_campaign): 2026-11-04, after the mp3d D0 campaign cells of the blocking baselines lost 1256-2051
sensor ticks to 2-16 s owner-loop stalls that did not reproduce on an idle machine."""
import json
from types import SimpleNamespace

import pytest

from activebench import realtime_campaign as rc
from activebench import realtime_runner as rr


def test_owner_loop_stall_receipt_carries_stage_breakdown_and_load():
    runner = object.__new__(rr.RealtimeEpisodeRunner)
    runner.epoch = 100.
    runner.missed_ticks = 7
    emitted = []
    runner._emit = lambda kind, **fields: emitted.append((kind, fields))
    runner._owner_loop_stall(101., 102.3, dict(events=.2, capture=.9), .05)
    kind, fields = emitted[0]
    assert kind == 'owner_loop_stall'
    assert fields['started_s'] == pytest.approx(1.) and fields['duration_s'] == pytest.approx(1.3)
    assert fields['stages'] == dict(events=.2, capture=.9) and fields['requested_sleep_s'] == .05
    assert fields['unexplained_s'] == pytest.approx(.15) and fields['missed_ticks_so_far'] == 7
    assert fields['stall_count'] == 1 and (fields['load_average_1min'] is None or fields['load_average_1min'] >= 0.)
    assert rr.OWNER_LOOP_STALL_S == .5


def test_machine_idle_check_reports_measurements_and_thresholds(monkeypatch):
    monkeypatch.delenv(rc.LANE_ENVIRONMENT, raising=False)
    monkeypatch.setattr(rc.os, 'cpu_count', lambda: 8)
    monkeypatch.setattr(rc.os, 'getloadavg', lambda: (6., 0., 0.))
    monkeypatch.setattr(rc.subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout='3\n'))
    monkeypatch.setattr(rc.time, 'sleep', lambda s: None)
    check = rc.machine_idle_check()
    assert check['busy_reason'] == 'machine_busy_load' and check['load_limit'] == 4. and check['gpu_utilization_pct'] == 3.
    assert check['cpu_scope'] == rc.HOST_CPU_SCOPE and 'lane' not in check
    monkeypatch.setattr(rc.os, 'getloadavg', lambda: (1., 0., 0.))
    monkeypatch.setattr(rc.subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout='45\n'))
    assert rc.machine_idle_check()['busy_reason'] == 'machine_busy_gpu'
    monkeypatch.setattr(rc.subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout='2\n'))
    assert rc.machine_idle_check()['busy_reason'] is None


def test_cpu_times_sums_only_the_named_cpus(tmp_path):
    stat = tmp_path / 'stat'
    stat.write_text('cpu  900 0 100 9000 0 0 0 0 0 0\n'
                    'cpu0 10 2 8 70 10 0 0 0 0 0\n'       # busy 20 of 100 (idle 70, iowait 10)
                    'cpu1 50 0 30 15 0 3 2 0 0 0\n'       # busy 85 of 100
                    'cpu10 99 0 0 1 0 0 0 0 0 0\n'        # not cpu1: a prefix match would count it
                    'intr 1 2 3\n')
    assert rc.cpu_times([0], stat) == (20, 100)
    assert rc.cpu_times([0, 1], stat) == (105, 200)
    assert rc.cpu_times([7], stat) == (0, 0)


def lane_gate(monkeypatch, readings, load=30.):
    """A declared lane on CPUs {4, 5} of an 8-CPU host whose load average alone would block a launch."""
    monkeypatch.setenv(rc.LANE_ENVIRONMENT, 'machine-a/0')
    monkeypatch.setattr(rc.os, 'cpu_count', lambda: 8)
    monkeypatch.setattr(rc.os, 'getloadavg', lambda: (load, 0., 0.))
    monkeypatch.setattr(rc.os, 'sched_getaffinity', lambda pid: {5, 4})
    monkeypatch.setattr(rc.subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout='3\n'))
    monkeypatch.setattr(rc.time, 'sleep', lambda s: None)
    values = iter(readings)
    seen = []

    def times(cpus, path='/proc/stat'):
        seen.append(list(cpus))
        value = next(values)
        if isinstance(value, Exception):
            raise value
        return value
    monkeypatch.setattr(rc, 'cpu_times', times)
    return seen


def test_declared_lane_is_gated_on_its_own_cpus_not_on_the_host_load(monkeypatch):
    seen = lane_gate(monkeypatch, [(1000, 5000), (1020, 5200)])          # 10 % busy on the lane's CPUs
    check = rc.machine_idle_check()
    assert check['busy_reason'] is None and check['cpu_scope'] == rc.LANE_CPU_SCOPE
    assert check['lane'] == 'machine-a/0' and check['lane_cpus'] == [4, 5] and seen == [[4, 5], [4, 5]]
    assert check['lane_cpu_busy_fraction'] == pytest.approx(.1) and check['lane_cpu_busy_limit'] == .5
    assert check['load_average_1min'] == 30. and check['load_limit'] == 4.     # the host figures stay recorded

    lane_gate(monkeypatch, [(1000, 5000), (1160, 5200)], load=0.)       # 80 % busy: another process on this lane
    check = rc.machine_idle_check()
    assert check['busy_reason'] == 'machine_busy_load' and check['lane_cpu_busy_fraction'] == pytest.approx(.8)


def test_declared_lane_still_applies_the_gpu_criterion(monkeypatch):
    lane_gate(monkeypatch, [(0, 1000), (10, 1200)])
    monkeypatch.setattr(rc.subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout='45\n'))
    assert rc.machine_idle_check()['busy_reason'] == 'machine_busy_gpu'


def test_declared_lane_that_cannot_be_observed_does_not_pass_as_idle(monkeypatch):
    lane_gate(monkeypatch, [OSError('no /proc/stat')])
    check = rc.machine_idle_check()
    assert check['busy_reason'] == 'machine_busy_load_unobserved' and check['lane_cpu_busy_fraction'] is None
    lane_gate(monkeypatch, [(100, 1000), (100, 1000)])                   # no jiffies elapsed: no fraction
    assert rc.machine_idle_check()['busy_reason'] == 'machine_busy_load_unobserved'


def test_execute_campaign_signature_accepts_the_machine_check():
    import inspect
    params = inspect.signature(rc.execute_campaign).parameters
    assert 'machine_check' in params and params['machine_check'].default is None
    assert rc.LAUNCH_MACHINE_CHECK is rc.machine_idle_check
