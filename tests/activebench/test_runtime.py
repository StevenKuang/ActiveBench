"""Actual-wall owner behavior with a deterministic CPU simulator."""
import pytest
from activebench.api import AgentAction
from platform_fixture import run

def test_sensors_continue_while_blocking_act_and_setup_is_outside_budget(tmp_path):
    manifest, worker, sim, clock = run(tmp_path, actions=[AgentAction.done()], latencies=[.65])
    assert manifest["runtime"]["setup_wall_s"] == pytest.approx(3.)
    assert manifest["clock"]["final_sim_time"] == pytest.approx(.65)
    assert manifest["clock"]["actual_acquisition_wall_s"] == pytest.approx(.65)
    assert len(sim.observed) >= 7 and len(worker.requests) == 1
    assert manifest["num_captures"] == 1
    assert len({owner for _, _, owner in sim.observed}) == 1
    assert worker.observations[0].pose is None and worker.observations[0].depth is None
    assert manifest["clock"]["schema_version"] == "activebench_runtime_v2"
    assert worker.closed

def test_motion_during_overlap_invalidates_reference_without_gt_rebasing(tmp_path):
    manifest, worker, sim, _ = run(tmp_path,
        actions=[AgentAction.move_rel([1, 0, 0]), AgentAction.move_rel([1, 0, 0]), AgentAction.done()],
        latencies=[.1, .2, .2], runtime=dict(scheduling="overlap"), max_captures=3)
    first, second, third = manifest["actions"]
    assert not first["discarded"]
    assert second["discard_reason"] == "anchor_motion_invalidated"
    assert third["discard_reason"] == "anchor_motion_invalidated"
    assert manifest["clock"]["path_length_m"] == pytest.approx(1.)
    assert any(0 < pose[0] < 1 for _, pose, _ in sim.observed)
    assert all(obs.pose is None for obs in worker.observations)

def test_render_cost_consumes_actual_wall_and_records_missed_ticks_without_catchup(tmp_path):
    manifest, _, sim, _ = run(tmp_path, actions=[AgentAction.done()], latencies=[10.], render_cost=.35, max_sim_time=1.)
    assert manifest["runtime"]["sensor_missed_ticks"] >= 4
    sources = [stamp for stamp, _, _ in sim.observed]
    assert sources == pytest.approx([0., .35, .7])
    assert manifest["clock"]["actual_acquisition_wall_s"] == pytest.approx(1.05)
    assert manifest["clock"]["final_sim_time"] == 1.
    assert manifest["sensor_publications"][-1]["eligible_online"] is False
    assert all(frame["eligible_online"] for frame in manifest["reconstruction"]["frames"])


def test_hover_advances_time_without_terminal_done(tmp_path):
    manifest, worker, sim, clock = run(tmp_path,
        actions=[AgentAction.hover(.3), AgentAction.done()], latencies=[.1, .1], max_captures=2)
    assert manifest['clock']['actual_acquisition_wall_s'] >= .4
    assert manifest['actions'][0]['raw_action']['kind'] == 'hover'
    assert manifest['clock']['termination_reason'] == 'agent_done'
    assert worker.closed
