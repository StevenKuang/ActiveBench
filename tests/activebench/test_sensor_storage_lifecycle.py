"""Terminal compaction must never race an episode or change its result."""
import copy
import json
from pathlib import Path
import sys

import pytest

from activebench.realtime_campaign import (
    _deduplicate_terminal_sensor_storage, execute_campaign, plan_campaign,
)


def stopped_status():
    return dict(acquisition_process=dict(returncode=0, pgid=123,
        remaining_owned_pids=[]), cleanup=dict(reaped=True, threads_stopped=True,
        remaining_owned_pids=[], pgid=456))


@pytest.mark.parametrize('case', [
    'missing_process', 'unfinished_process', 'live_descendant', 'invalid_group',
    'unreaped_method', 'live_thread', 'method_descendant', 'bad_process_receipt',
])
def test_compaction_requires_both_source_and_method_stopped(tmp_path, monkeypatch, case):
    (tmp_path / 'episode').mkdir()
    status = stopped_status()
    if case == 'missing_process': status.pop('acquisition_process')
    elif case == 'unfinished_process': status['acquisition_process']['returncode'] = None
    elif case == 'live_descendant': status['acquisition_process']['remaining_owned_pids'] = [42]
    elif case == 'invalid_group': status['acquisition_process']['pgid'] = True
    elif case == 'unreaped_method': status['cleanup']['reaped'] = False
    elif case == 'live_thread': status['cleanup']['threads_stopped'] = False
    elif case == 'method_descendant': status['cleanup']['remaining_owned_pids'] = [42]
    elif case == 'bad_process_receipt': status['process_receipt_error'] = 'unfinished receipt'
    monkeypatch.setattr('activebench.processes.group_members',
        lambda group: pytest.fail('unsafe lifecycle must be rejected before process scan'))
    assert _deduplicate_terminal_sensor_storage(tmp_path, status)['attempted'] is False


def test_terminal_checkpoint_must_finish_before_compaction(tmp_path, monkeypatch):
    (tmp_path / 'episode').mkdir()
    monkeypatch.setattr('activebench.processes.group_members',
        lambda group: pytest.fail('checkpoint failure must preserve all sensor files'))
    result = _deduplicate_terminal_sensor_storage(tmp_path, stopped_status(), persistence_valid=False)
    assert result['attempted'] is False


@pytest.mark.parametrize('live_group', [123, 456])
def test_rechecks_both_episode_and_method_process_groups(tmp_path, monkeypatch, live_group):
    (tmp_path / 'episode').mkdir()
    monkeypatch.setattr('activebench.processes.group_members',
        lambda group: [42] if group == live_group else [])
    result = _deduplicate_terminal_sensor_storage(tmp_path, stopped_status())
    assert result == dict(attempted=False, reason='episode_process_group_still_alive')


@pytest.mark.parametrize('failed,storage_error', [(False, False), (True, False), (False, True)])
def test_campaign_compacts_after_real_process_exit_without_relabeling_result(
        tmp_path, monkeypatch, failed, storage_error):
    import activebench.common.sensor_storage as storage
    import activebench.processes as processes
    monkeypatch.setattr(processes, 'gpu_usage', lambda: {'cpu_fixture': 0})
    config = dict(episode=dict(clock_mode='realtime_wall_v1', max_sim_time=1))
    roster = plan_campaign([('room__d0__s0', Path('/frozen.yaml'), config)],
        {'random': dict(agent='random', options={})}, tmp_path,
        habitat_python=sys.executable, ros_python=sys.executable, sources={})
    episode = tmp_path / 'cells' / roster['cells'][0]['key'] / 'episode'
    manifest = dict(failure='method failed' if failed else None,
        clock=dict(mode='realtime_wall_v1'), runtime=dict(cleanup=dict(
            reaped=True, threads_stopped=True, remaining_owned_pids=[])))
    code = ('import json,sys; from pathlib import Path; '
        'root=Path(sys.argv[1]); root.mkdir(); '
        '(root/"manifest.json").write_text(sys.argv[2]); '
        'raise SystemExit(int(sys.argv[3]))')
    roster['cells'][0]['command'] = [sys.executable, '-c', code,
        str(episode), json.dumps(manifest), '1' if failed else '0']
    calls = []
    def compact(root, *, consumers_stopped, normalize_png=False):
        process = json.loads((root / 'acquisition-process.json').read_text())
        assert consumers_stopped is True and normalize_png is False
        assert process['remaining_owned_pids'] == []
        assert processes.group_members(process['pgid']) == []
        assert json.loads((root / 'manifest.json').read_text()) == manifest
        calls.append(root)
        if storage_error:
            raise OSError('fixture compaction error')
        return dict(schema='activebench_sensor_storage_dedup_v1', files_linked=2,
            estimated_reclaimed_bytes=4096, changes=[], errors=[])
    monkeypatch.setattr(storage, 'deduplicate_sensor_cache', compact)
    # The child is a CPU fixture. Host GPU utilisation is unrelated to storage ownership.
    checks = dict(source_check=lambda: {}, gpu_check=lambda: [], machine_check=lambda: {'busy_reason': None})
    statuses = execute_campaign(roster, tmp_path, **checks)
    assert calls == [episode]
    status = statuses[0]
    assert status['acquisition'] == ('failed' if failed else 'completed')
    assert status['comparable'] is (not failed)
    assert status['sensor_storage']['attempted'] is True
    assert status['sensor_storage']['acquisition_budget_excluded'] is True
    if storage_error:
        assert 'fixture compaction error' in status['sensor_storage']['error']
        assert not (episode / 'sensor-storage.json').exists()
    else:
        receipt = json.loads((episode / 'sensor-storage.json').read_text())
        assert receipt['files_linked'] == 2
        assert status['sensor_storage']['estimated_reclaimed_bytes'] == 4096
    original = copy.deepcopy(status)
    assert execute_campaign(roster, tmp_path, **checks) == [original]
    assert calls == [episode]
