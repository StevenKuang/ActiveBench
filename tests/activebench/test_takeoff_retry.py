"""The declared, counted takeoff retry allowance (`takeoff_retry_v1`) of the actual-wall runner.

One started takeoff per episode, unless a streaming method with continuous takeoff control declares
`takeoff_retry_v1: N`: then up to N further starts are admitted, each only after the previous takeoff
is terminal (completed, expired, stopped or cancelled) and no command is active. Every takeoff receipt
carries `takeoff_starts` (starts before this request) and `takeoff_retry_allowance`.
"""
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from activebench.collision import FREE, FrozenVoxelCollider
from activebench.realtime_takeoff import TakeoffControlReply
from platform_fixture import Transport
from test_collision_runtime import manual_runner

PROFILE = 'takeoff_020m_4s_v1'  # 21 s


def takeoff_runner(tmp_path, **capabilities):
    runner, clock, sim = manual_runner(tmp_path, wall=False)
    runner.collider = FrozenVoxelCollider(np.full((80, 80, 80), FREE, np.uint8), [-1., -1., -1.], .05)
    runner.spec.max_sim_time = 200.
    runner.deadline = runner.epoch + 200.
    runner.spec.motion.yaw_rate = math.pi / 3
    runner.config = replace(runner.config, scheduling='overlap')
    runner.streaming = True
    runner.capabilities = dict({'continuous_takeoff_control_v1': True}, **capabilities)
    runner.feedback = []
    runner._feedback = lambda event, request, **extra: runner.feedback.append(
        dict(extra, event=event, request_id=request['request_id']))
    return runner, clock


def start(runner, clock, request_id, trajectory_id):
    """A fresh state-free control request at the current clock and motion generation."""
    now, generation = clock() - runner.epoch, runner.motion_generation
    runner.delivered_anchors['anchor'] = dict(anchor=SimpleNamespace(measurement_time_s=now, motion_generation=generation), sequence=0)
    request = dict(request_id=request_id, anchor_id='anchor', reference_time_s=now, state_ref=None,
                   submitted_monotonic_s=clock(), deadline_monotonic_s=runner.deadline, motion_generation=generation)
    runner.pending = dict(request=request)
    runner._takeoff_event(dict(request_id=request_id, request=request, created_monotonic_s=clock(),
                               takeoff_control=TakeoffControlReply.start(trajectory_id, PROFILE).to_dict()))
    return [e for e in runner.events if e['type'] in ('takeoff_started', 'takeoff_control_rejected')][-1]


def expire(runner, clock):
    """The takeoff lease is at most 2 s and this bare fixture sends no renewals: the takeoff
    reaches its terminal state (`expired`, no active command) at the lease end."""
    clock.sleep(2.5)
    runner._advance(clock())
    assert runner.takeoff.status == 'expired' and runner.active is None


def test_without_the_capability_a_second_start_is_rejected_as_before(tmp_path):
    runner, clock = takeoff_runner(tmp_path)
    first = start(runner, clock, 'r1', 't1')
    assert first['type'] == 'takeoff_started' and (first['takeoff_starts'], first['takeoff_retry_allowance']) == (0, 0)
    assert runner.takeoff_starts == 1 and runner.takeoff_attempted
    expire(runner, clock)
    second = start(runner, clock, 'r2', 't2')
    assert second['type'] == 'takeoff_control_rejected' and second['reason'] == 'takeoff_start_already_attempted'
    assert (second['takeoff_starts'], second['takeoff_retry_allowance']) == (1, 0)
    assert runner.takeoff_starts == 1 and runner.takeoff.trajectory_id == 't1'
    assert runner.feedback[-1] == dict(event='command_rejected', request_id='r2', reason='takeoff_start_already_attempted')


def test_declared_allowance_admits_starts_only_after_terminal_takeoffs_and_counts_them(tmp_path):
    runner, clock = takeoff_runner(tmp_path, takeoff_retry_v1=2)
    first = start(runner, clock, 'r1', 't1')
    assert first['type'] == 'takeoff_started' and (first['takeoff_starts'], first['takeoff_retry_allowance']) == (0, 2)
    # While the first takeoff is active no further start is admitted, whatever the allowance.
    clock.sleep(1.)
    runner._advance(clock())
    early = start(runner, clock, 'r2', 't2')
    assert early['type'] == 'takeoff_control_rejected' and early['reason'] == 'takeoff_start_already_attempted'
    assert (early['takeoff_starts'], early['takeoff_retry_allowance']) == (1, 2)
    assert runner.takeoff.trajectory_id == 't1' and runner.takeoff.status == 'active' and runner.takeoff_starts == 1
    expire(runner, clock)
    second = start(runner, clock, 'r3', 't3')
    assert second['type'] == 'takeoff_started' and second['trajectory_id'] == 't3'
    assert (second['takeoff_starts'], second['takeoff_retry_allowance']) == (1, 2) and runner.takeoff_starts == 2
    # A cancelled (stopped) takeoff is terminal too: the third start follows it.
    clock.sleep(1.)
    runner._stop_takeoff('takeoff_cancel', clock())
    assert runner.takeoff.status == 'cancelled' and runner.active is None
    third = start(runner, clock, 'r4', 't4')
    assert third['type'] == 'takeoff_started' and (third['takeoff_starts'], third['takeoff_retry_allowance']) == (2, 2)
    assert runner.takeoff_starts == 3
    expire(runner, clock)
    fourth = start(runner, clock, 'r5', 't5')
    assert fourth['type'] == 'takeoff_control_rejected' and fourth['reason'] == 'takeoff_retry_allowance_exhausted'
    assert (fourth['takeoff_starts'], fourth['takeoff_retry_allowance']) == (3, 2) and runner.takeoff_starts == 3
    assert runner.takeoff.trajectory_id == 't4' and runner.takeoff.status == 'expired'
    assert runner.feedback[-1] == dict(event='command_rejected', request_id='r5', reason='takeoff_retry_allowance_exhausted')
    started = [e for e in runner.events if e['type'] == 'takeoff_started']
    assert [e['trajectory_id'] for e in started] == ['t1', 't3', 't4']
    assert all('takeoff_starts' in e and 'takeoff_retry_allowance' in e for e in runner.events
               if e['type'] in ('takeoff_started', 'takeoff_control_rejected'))


class Declaring(Transport):
    def __init__(self, clock, capabilities):
        super().__init__(clock, [], [])
        self.declared = capabilities

    def initialize(self, **kwargs):
        result = super().initialize(**kwargs)
        result['capabilities'] = dict(self.declared)
        return result


STREAMING = dict(execution='streaming', bundled_diagnostics=True, continuous_takeoff_control_v1=True)


@pytest.mark.parametrize('capabilities', [
    dict(STREAMING, takeoff_retry_v1='2'),                                   # not an integer
    dict(STREAMING, takeoff_retry_v1=True),                                  # a boolean is not a count
    dict(STREAMING, takeoff_retry_v1=11),                                    # above the bound
    dict(STREAMING, takeoff_retry_v1=-1),
    dict(execution='streaming', bundled_diagnostics=True, takeoff_retry_v1=2),  # no continuous takeoff control
    dict(execution='legacy_blocking', bundled_diagnostics=True, takeoff_retry_v1=1),  # legacy method
])
def test_invalid_declarations_are_rejected_at_setup(tmp_path, capabilities):
    runner, clock, sim = manual_runner(tmp_path, wall=False)
    with pytest.raises(ValueError, match='takeoff_retry_v1'):
        runner.run(Declaring(clock, capabilities))


def test_valid_declaration_passes_the_setup_check(tmp_path):
    runner, clock, sim = manual_runner(tmp_path, wall=False)
    # The declaration itself is accepted; setup then stops at the next (unrelated) streaming
    # lifecycle requirement this bare fixture does not provide.
    with pytest.raises(ValueError, match='streaming lifecycle'):
        runner.run(Declaring(clock, dict(STREAMING, takeoff_retry_v1=2)))
    assert runner.capabilities['takeoff_retry_v1'] == 2 and runner._takeoff_retry_allowance() == 2
    runner.capabilities = dict(STREAMING)
    assert runner._takeoff_retry_allowance() == 0


@pytest.mark.parametrize('retries', [0, 2, 10])
def test_negotiation_relays_the_declared_allowance(retries):
    # 2026-11-04 flight initrobust-apartment_1-d0-300-01: the negotiation allowlist dropped the key and the
    # retry stroke was refused takeoff_start_already_attempted although the method declared two strokes.
    from activebench import realtime_rpc as rpc
    declaration = dict(execution='streaming', streaming_api='activebench_streaming_v1', action_feedback=True,
                       compute_control=True, plan_without_state=True, continuous_takeoff_control_v1=True)
    assert rpc._streaming_capabilities(dict(declaration, takeoff_retry_v1=retries))['takeoff_retry_v1'] == retries
    assert 'takeoff_retry_v1' not in rpc._streaming_capabilities(declaration)


@pytest.mark.parametrize('declaration', [
    dict(takeoff_retry_v1=2),                                        # no continuous takeoff control
    dict(continuous_takeoff_control_v1=True, takeoff_retry_v1='2'),
    dict(continuous_takeoff_control_v1=True, takeoff_retry_v1=True),
    dict(continuous_takeoff_control_v1=True, takeoff_retry_v1=11),
    dict(continuous_takeoff_control_v1=True, takeoff_retry_v1=-1),
])
def test_negotiation_rejects_invalid_allowances(declaration):
    from activebench import realtime_rpc as rpc
    base = dict(execution='streaming', streaming_api='activebench_streaming_v1', action_feedback=True,
                compute_control=True, plan_without_state=True)
    with pytest.raises(rpc.UnsupportedCapability, match='takeoff retry'):
        rpc._streaming_capabilities(dict(base, **declaration))
