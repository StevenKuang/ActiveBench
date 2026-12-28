"""Actual isolated CPU worker: opt-in deadline/close, legacy behavior preserved."""
import json
import sys

import pytest

from activebench.realtime_rpc import RealtimeProcessProxy
from activebench.realtime_runner import run_realtime_episode
from platform_fixture import Sim, specification


SOURCE = '''
import json
from pathlib import Path
from activebench.api import MethodInfo, AgentAction
class Agent:
    def __init__(self, options):
        self.path=Path(options['log']); self.enabled=options['enabled']; self.deadline=None
    def record(self, **row):
        with self.path.open('a') as f: f.write(json.dumps(row)+'\\n')
    def info(self): return MethodInfo('hook-fixture', needs_rgb=False, needs_intrinsics=False, pose_access='none')
    def reset(self, **kwargs): pass
    def realtime_capabilities(self):
        return dict(execution='legacy_blocking', **({'legacy_runtime_hooks':'deadline_close_v1'} if self.enabled else {}))
    def set_acquisition_deadline(self, deadline):
        assert self.deadline is None or self.deadline==deadline
        self.deadline=deadline; self.record(event='deadline',value=deadline)
    def act(self, observation):
        assert not self.enabled or self.deadline is not None
        self.record(event='act'); return AgentAction.hover(.1)
    def close(self, timeout_s):
        self.record(event='close', timeout_s=timeout_s); return {'clean':True}
def build(options): return Agent(options)
build.activebench_factory_inputs={'schema':'activebench_factory_inputs_v1','requires':[]}
'''


@pytest.mark.parametrize('enabled', [True, False])
def test_actual_worker_deadline_close_only_for_explicit_public_hooks(tmp_path, enabled):
    source = tmp_path / 'agent.py'; source.write_text(SOURCE)
    log = tmp_path / 'calls.jsonl'
    spec = specification(rgb_hz=10., decision_hz=5., setup_timeout_s=5.)
    spec.max_sim_time = .8
    proxy = RealtimeProcessProxy(str(source) + ':build', {'log': str(log), 'enabled': enabled}, sys.executable,
        output_dir=tmp_path / 'worker', state_root=tmp_path / 'method')
    try:
        result = run_realtime_episode(spec, proxy, tmp_path / 'episode', Sim())
    finally:
        cleanup = proxy.close()
    assert result['failure'] is None
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert any(row['event'] == 'act' for row in rows)
    deadlines = [row['value'] for row in rows if row['event'] == 'deadline']
    closes = [row for row in rows if row['event'] == 'close']
    if enabled:
        assert deadlines and len(set(deadlines)) == 1
        assert len(closes) == 1 and rows[-1]['event'] == 'close'
        assert result['runtime']['capabilities']['legacy_runtime_hooks'] == 'deadline_close_v1'
    else:
        assert not deadlines and not closes
    assert cleanup['reaped'] and cleanup['threads_stopped'] and not cleanup['remaining_owned_pids']
