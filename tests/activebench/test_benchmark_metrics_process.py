"""Actual pipe worker and actual-clock CPU simulator through terminal reporting."""
import csv
import json
import os
import sys
import time

import numpy as np

from activebench.campaign_summary import write_results
from activebench.configuration import write_json
from activebench.eval.benchmark_metrics import metric_policy
from activebench.eval.surface_samples import SurfaceSamples
from activebench.realtime_rpc import RealtimeProcessProxy
from activebench.realtime_runner import run_realtime_episode
from test_collision_runtime import CollisionSim, proxy_spec


FACTORY = '''
import json
import os
from pathlib import Path
from activebench.api import AgentAction, MethodInfo
from activebench.common.camera import CameraPose
class Agent:
    def __init__(self, options): self.log = Path(options['log']); self.calls = 0
    def info(self): return MethodInfo('cpu-process-metrics', pose_access='none', needs_depth=False)
    def reset(self, **kwargs): pass
    def realtime_capabilities(self):
        return dict(execution='legacy_blocking', legacy_observation_contract='completed_action_endpoint_v1')
    def act(self, observation):
        with self.log.open('a') as stream:
            stream.write(json.dumps(dict(pid=os.getpid(), pose_withheld=observation.pose is None,
                depth_withheld=observation.depth is None, feedback=observation.action_feedback))+'\\n')
        self.calls += 1
        return (AgentAction.move_to(CameraPose.from_xyz_yaw_pitch([1.5,0,0]))
                if self.calls == 1 else AgentAction.hover(.08))
def build(options): return Agent(options)
'''


class ExposureSim(CollisionSim):
    def observe(self, pose, stamp, include_mask=False):
        result = super().observe(pose, stamp, include_mask=include_mask)
        result['distractor_mask'][:, :1] = True
        return result


def test_actual_pipe_worker_reports_operational_metrics_and_missing_geometry(tmp_path, monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    spec = proxy_spec(tmp_path)
    spec.collision_response = 'reject_whole_action_v1'
    spec.max_sim_time = 1.1
    spec.max_captures = 100
    root = tmp_path/'campaign'
    key = 'room__dyn__s0__process'
    episode = root/'cells'/key/'episode'
    factory = tmp_path/'cpu_agent.py'
    factory.write_text(FACTORY)
    log = tmp_path/'agent.jsonl'
    proxy = RealtimeProcessProxy(str(factory)+':build', dict(log=str(log)), sys.executable,
        output_dir=episode/'worker', state_root=episode/'method', transport='pipe', setup_timeout_s=10.)
    sim = ExposureSim()
    started = time.monotonic()
    manifest = run_realtime_episode(spec, proxy, episode, sim)
    assert time.monotonic()-started >= spec.max_sim_time
    assert manifest['failure'] is None
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(calls) >= 2 and all(call['pid'] != os.getpid() for call in calls)
    assert all(call['pose_withheld'] and call['depth_withheld'] for call in calls)
    assert calls[1]['feedback']['status'] == 'rejected'
    assert manifest['collision_proposals']['static_collision_actions'] == 1
    assert sim.scene_updates[-1] >= spec.max_sim_time
    status = dict(acquisition='completed', qualification='qualified', comparable=True,
                  offline_reconstruction='failed', offline_failure='no_optimizer_in_CPU_fixture')
    write_json(root/'cells'/key/'status.json', status)
    surface = tmp_path/'assets/surface/room.npz'
    surface.parent.mkdir(parents=True)
    SurfaceSamples(np.array([[0.,0,1.]], dtype=np.float32),
                   np.array([[0.,0,-1.]], dtype=np.float32), {'voxel_size': .04}).save(surface)
    missing = 'room__dyn__s0__missing'
    recipe = dict(identity='cpu-process-fixture', denominator=2, offline_backend='gsplat',
        benchmark_metrics=metric_policy(), assets_dir=str(surface.parent.parent),
        scene_configs=dict(room=dict(habitat=dict(scene_path=spec.scene.habitat.scene_path))),
        roster=[dict(key=key), dict(key=missing, unsupported_reason='fixture_missing_provider')])
    summary = write_results(root, recipe, campaign_root=root, output_dir=root/'report')
    rows = json.loads((root/'report/results.json').read_text())['rows']
    assert rows[0]['collision_proposals_status'] == rows[0]['coverage_status'] == rows[0]['dynamic_view_status'] == 'completed'
    assert rows[0]['dynamic_primary_fraction'] == 1.
    assert rows[0]['trajectory_status'] == rows[0]['geometry_depth_status'] == 'unavailable'
    assert rows[0]['trajectory_ate_rmse_m'] is rows[0]['native_depth_mae_fixed'] is None
    assert len(rows) == 2 and rows[1]['trajectory_ate_rmse_m'] is None
    assert summary['benchmark_metrics_group_counts']['trajectory']['denominator'] == 2
    assert 'Pose ATE' in (root/'report/results.md').read_text()
    with (root/'report/results.csv').open() as stream:
        assert len(list(csv.DictReader(stream))) == 2
