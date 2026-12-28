"""A time-independent block found by a preflight that outlasted its window is a collision refusal."""
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from activebench.api import AgentAction
from activebench.collision import FREE, OCCUPIED, FrozenVoxelCollider
from activebench.collision_motion import proposal_statistics
from activebench.common.camera import CameraPose
from test_collision_runtime import manual_runner


def _slow_first_forecast(sim, clock):
    """Charge the preflight 0.5 s of CPU at its first dynamic query (window 0.25 s), no actors."""
    calls = []

    def occupancy(left, right):
        calls.append((left, right))
        if len(calls) == 1:
            clock.sleep(.5)
        return []
    sim.obstacles = occupancy


@pytest.mark.parametrize('target,expected', [([1.5, 0., 0.], 'collision_proposal_refused'),  # through the x=1 wall
                                              ([.3, 0., 0.], 'preflight_schedule_expired')])  # clear
def test_static_block_outranks_an_expired_action_schedule(tmp_path, target, expected):
    runner, clock, sim = manual_runner(tmp_path)
    runner.spec.collision_response = 'reject_whole_action_v1'
    _slow_first_forecast(sim, clock)
    request = dict(request_id='timed', anchor_id='anchor', reference_time_s=0., state_ref=None,
                   submitted_monotonic_s=clock(), deadline_monotonic_s=runner.deadline, motion_generation=0)
    envelope = SimpleNamespace(command_id='timed', created_monotonic_s=clock(),
        valid_until_monotonic_s=min(clock()+runner.config.action_ttl_s, runner.deadline))
    reason, _ = runner._commit(AgentAction.move_to(CameraPose.from_xyz_yaw_pitch(target)), envelope, request, clock())
    assert reason == expected
    assert runner.active is None and not runner.segments
    row = runner._collision_proposals['timed']
    assert clock() - runner.epoch > row['admission_start_max_s']  # the schedule did expire in both cases
    assert row['static_collision'] == (expected == 'collision_proposal_refused')
    assert row.get('operational_refusal') == (None if row['static_collision'] else 'preflight_schedule_expired')
    assert proposal_statistics(runner)['rejected_actions'] == 1


@pytest.mark.parametrize('ceiling,expected', [(True, 'collision_proposal_refused'), (False, 'preflight_schedule_expired')])
def test_takeoff_refused_or_expired_before_start_is_not_an_attempt(tmp_path, ceiling, expected):
    from activebench.realtime_takeoff import TakeoffControlReply
    runner, clock, sim = manual_runner(tmp_path, wall=False)
    if ceiling:  # y in [.3, .4]: the 0.2 m lift of the default profile reaches it, the start does not
        states = np.full(runner.collider.states.shape, FREE, np.uint8)
        states[:, 13, :] = OCCUPIED
        runner.collider = FrozenVoxelCollider(states, runner.collider.origin, runner.collider.voxel_size)
    runner.spec.collision_response = 'reject_whole_action_v1'
    runner.config = replace(runner.config, scheduling='overlap')
    runner.spec.motion.yaw_rate = math.pi/3
    runner.streaming = True
    runner.capabilities = {'continuous_takeoff_control_v1': True}
    request = dict(request_id='startup', anchor_id='anchor', reference_time_s=0., state_ref=None,
        submitted_monotonic_s=clock(), deadline_monotonic_s=runner.deadline, motion_generation=0)
    runner.pending = dict(request=request)
    runner.delivered_anchors['anchor'] = dict(anchor=SimpleNamespace(measurement_time_s=0., motion_generation=0), sequence=0)
    runner._feedback = lambda *a, **kw: None
    _slow_first_forecast(sim, clock)
    runner._takeoff_event(dict(request_id='startup', request=request, created_monotonic_s=clock(),
                               takeoff_control=TakeoffControlReply.start('startup').to_dict()))
    assert runner.takeoff is None and not runner.segments
    assert runner.events[-1]['type'] == 'takeoff_control_rejected'
    assert runner.events[-1]['reason'] == expected
    assert runner.takeoff_attempted is False  # nothing started: the method may request a takeoff again
