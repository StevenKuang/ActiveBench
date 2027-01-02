"""CPU-only roster, provenance and fresh-output ownership contracts."""
import copy
import json
import sys
import subprocess
from pathlib import Path
from types import SimpleNamespace
import pytest
from activebench.realtime_campaign import plan_campaign, prepare_campaign, execute_campaign as execute_impl, source_identity


@pytest.fixture(autouse=True)
def cpu_process_baseline(monkeypatch):
    # Process ownership is real; GPU telemetry is an explicitly synthetic CPU fixture.
    import activebench.processes
    monkeypatch.setattr(activebench.processes, 'gpu_usage', lambda: {'CPU_TEST_GPU': 0})


def execute_campaign(*args, **kwargs):
    # These process fixtures exercise receipt and timeout handling on any host.
    # test_owner_loop_stall_and_machine_gate.py covers actual launch eligibility.
    kwargs.setdefault('machine_check', lambda: {'busy_reason': None})
    return execute_impl(*args, source_check=lambda: {'source': 'hash'}, gpu_check=lambda: [], **kwargs)


def plan(tmp_path, **kwargs):
    config = {'episode': {'clock_mode': 'realtime_wall_v1', 'max_sim_time': 300},
              'distractors': [{'speed': 2}], 'sensors': {'rgb_hz': 10}}
    methods = {'random': {'agent': 'random', 'environment': None, 'options': {}},
               'activegs': {'agent': 'activegs', 'environment': 'activegs', 'options': {}}}
    return plan_campaign([('room__dynamic__s0', Path('/frozen/config.yaml'), config)], methods,
                         tmp_path, habitat_python='/venv/habitat/bin/python',
                         ros_python='/venv/ros/bin/python', sources={'source': 'hash'}, **kwargs)


def test_roster_precedes_launch_and_runtime_output_stays_fresh(tmp_path):
    roster = plan(tmp_path, budget_seconds=12)
    prepare_campaign(roster, tmp_path)
    assert json.loads((tmp_path/'campaign.json').read_text())['denominator'] == 2
    for cell in roster['cells']:
        root = tmp_path/'cells'/cell['key']
        assert (root/'benchmark-run.json').is_file() and (root/'episode.yaml').is_file()
        assert not (root/'episode').exists()
        assert cell['config']['episode']['max_sim_time'] == 12
        assert cell['config']['distractors'] == [{'speed': 2}]
        assert cell['command'][cell['command'].index('--out')+1] == str(root/'episode')
        assert '--ros-python' in cell['command'] and '--native-deadline-policy' in cell['command']
    assert roster['cells'][1]['command'][-2:] == ['--agent-env', 'activegs']


def test_baselines_and_raum_use_the_episode_deadline(tmp_path):
    config = {'episode': {'clock_mode': 'realtime_wall_v1', 'max_sim_time': 300,
        'realtime': {'max_source_age_s': 2., 'action_ttl_s': 2., 'rgb_hz': 10, 'decision_hz': 2}}}
    names = ('random', 'raum')
    methods = {name: {'agent': name, 'options': {}} for name in names}
    roster = plan_campaign([('room__dyn__s0', Path('x.yaml'), config)], methods, tmp_path,
        habitat_python='/habitat/python', ros_python='/ros/python', sources={})
    baseline, own = roster['cells']
    for cell in (baseline, own):
        runtime = cell['config']['episode']['realtime']
        assert runtime['max_source_age_s'] == runtime['action_ttl_s'] == 300.
        assert runtime['max_rgb_queue'] == 3602  # 300 s x (10 Hz RGB + 2 Hz decisions) + 2
    assert 'pose_source_age_policy' not in baseline['config']['episode']['realtime']
    assert baseline['identity_data']['action_freshness_policy'] == 'episode_deadline_only_v1'
    # RAUM: the launcher's 300 s campaign contract; anchors stay stationary.
    assert own['config']['episode']['realtime']['pose_source_age_policy'] == 'no_upper_bound_v1'
    assert own['config']['episode']['realtime'].get('anchor_motion_policy', 'stationary') == 'stationary'
    assert own['identity_data']['action_freshness_policy'] == 'episode_deadline_no_upper_bound_v1'
    assert config['episode']['realtime'] == {'max_source_age_s': 2., 'action_ttl_s': 2., 'rgb_hz': 10, 'decision_hz': 2}


def test_campaign_raum_cell_satisfies_the_launcher_source_age_contract(tmp_path):
    launch = pytest.importorskip('raum.launch')
    config = {'episode': {'clock_mode': 'realtime_wall_v1', 'max_sim_time': 300,
        'realtime': {'max_source_age_s': 2., 'action_ttl_s': 2.}}}
    roster = plan_campaign([('room__d0__s0', Path('x.yaml'), config)], {'raum': {'agent': 'raum', 'options': {}}},
        tmp_path, habitat_python='/habitat/python', ros_python='/ros/python', sources={})
    cell = roster['cells'][0]
    contract = launch.validate_source_age_contract(cell['config'], {'pose_source_age_policy': 'no_upper_bound_v1'})
    # The runtime side satisfies the launcher contract; the cell label claims only the runtime side.
    assert contract == 'campaign_budget_source_age_v1'
    assert cell['identity_data']['action_freshness_policy'] == 'episode_deadline_no_upper_bound_v1'
    from activebench.realtime_protocol import RealtimeConfig
    runtime = RealtimeConfig.from_dict(cell['config']['episode']['realtime'])
    assert (runtime.max_source_age_s, runtime.action_ttl_s, runtime.pose_source_age_policy, runtime.max_rgb_queue) == (
        300., 300., 'no_upper_bound_v1', 3602)


def test_baseline_can_compute_past_two_seconds_without_fifo_ending_the_budget(tmp_path):
    from itertools import repeat
    from platform_fixture import Clock, Sim, Transport
    from activebench.api import AgentAction
    from activebench.episode import EpisodeSpec
    from activebench.realtime_runner import run_realtime_episode
    config = {'habitat': {'scene_path': '/tmp/fake.glb'},
        'episode': {'clock_mode': 'realtime_wall_v1', 'max_sim_time': 3., 'max_captures': 10, 'capture_cost': 0.,
            'realtime': {'scheduling': 'overlap', 'rgb_hz': 10., 'max_rgb_queue': 2,
                         'capture_persistence_policy': 'inline_v1'}}}  # fake clock: inline writer
    methods = {'random': {'agent': 'random', 'options': {}}}
    roster = plan_campaign([('room__dyn__s0', Path('x.yaml'), config)], methods, tmp_path,
        habitat_python='/habitat/python', ros_python='/ros/python', sources={})
    clock = Clock()
    transport = Transport(clock, repeat(AgentAction.hover(.1)), repeat(2.5))
    result = run_realtime_episode(EpisodeSpec.from_dict(roster['cells'][0]['config']),
        transport, tmp_path/'long-compute-fixture', Sim(clock), clock=clock, sleep=clock.sleep)
    assert result['failure'] is None
    assert result['clock']['final_sim_time'] == 3.
    assert len(result['sensor_publications']) >= 30
    assert any(not action['discarded'] and action['action_age_at_submission_s'] > 2.
               for action in result['actions'])


def test_source_guard_keeps_framework_strict_and_records_independent_context(tmp_path):
    from activebench.realtime_campaign import guarded_source
    original = {'src/activebench/realtime_runner.py': 'original',
        'src/raum/planning/room_map.py': 'old',
        'src/activebench/visualization/node.py': 'old'}
    display_change = dict(original, **{'src/activebench/visualization/node.py': 'new'})
    assert guarded_source(original, 'independent_baselines_v1') == guarded_source(display_change, 'independent_baselines_v1')
    framework_change = dict(display_change, **{'src/activebench/realtime_runner.py': 'changed'})
    assert guarded_source(original, 'independent_baselines_v1') != guarded_source(framework_change, 'independent_baselines_v1')
    assert guarded_source(original, 'full_checkout_v1') != guarded_source(display_change, 'full_checkout_v1')


def test_failures_remain_in_denominator_resume_never_reruns(tmp_path):
    roster = plan(tmp_path)
    calls = []
    def launch(command, check):
        assert len(json.loads((tmp_path/'campaign.json').read_text())['cells']) == 2
        calls.append(command)
        out = Path(command[command.index('--out')+1]); out.mkdir()
        (out/'manifest.json').write_text(json.dumps({'failure': 'method failure' if len(calls) == 1 else None,
            'clock': {'mode': 'realtime_wall_v1', 'actual_acquisition_wall_s': 300},
            'runtime': {'cleanup': {'reaped': True, 'threads_stopped': True, 'remaining_owned_pids': []}},
            'native_reconstruction': {'status': 'unavailable'}}))
        return SimpleNamespace(returncode=1 if len(calls) == 1 else 0)
    statuses = execute_campaign(roster, tmp_path, run=launch)
    assert [row['acquisition'] for row in statuses] == ['failed', 'completed']
    assert statuses[1]['native_deadline_map']['status'] == 'unavailable'
    assert statuses[1]['offline_reconstruction'] == 'not_requested'
    assert statuses[0]['qualification'] == 'failed' and statuses[0]['comparable'] is False
    assert statuses[0]['qualification_failure'] == 'acquisition_failed'
    assert execute_campaign(roster, tmp_path, run=launch) == statuses and len(calls) == 2


def test_acquisition_limit_preserves_plan_and_resumes_without_duplicate_launch(tmp_path):
    roster = plan(tmp_path)
    calls = []
    def launch(command, check):
        calls.append(command)
        return completed_acquisition(command, check)
    rows = execute_campaign(roster, tmp_path, run=launch, max_new_acquisitions=1)
    assert [r['acquisition'] for r in rows] == ['completed', 'planned']
    frozen = (tmp_path/'campaign.json').read_bytes()
    first = tmp_path/'cells'/roster['cells'][0]['key']
    claim = (first/'launch-claim.json').read_bytes()
    rows = execute_campaign(roster, tmp_path, run=launch)
    assert [r['acquisition'] for r in rows] == ['completed', 'completed']
    assert len(calls) == 2
    assert (first/'launch-claim.json').read_bytes() == claim
    assert (tmp_path/'campaign.json').read_bytes() == frozen
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match='positive integer'):
            execute_campaign(roster, tmp_path, max_new_acquisitions=invalid)


@pytest.mark.parametrize('failed', [False, True])
def test_resume_acquisition_gate_skips_evaluation_and_reports_failure(tmp_path, monkeypatch, failed):
    import activebench.realtime_campaign as module
    import activebench.campaign_output as output
    roster = plan(tmp_path)
    prepare_campaign(roster, tmp_path)
    monkeypatch.setattr(output, 'load_resume', lambda path: roster)
    monkeypatch.setattr(module, 'source_identity', lambda: {'source': 'hash'})
    seen = []
    def acquire(plan, root, **kwargs):
        seen.append(kwargs)
        return [dict(acquisition='failed' if failed else 'completed'), dict(acquisition='planned')]
    monkeypatch.setattr(module, 'execute_campaign', acquire)
    for name in ('execute_offline', 'execute_native_evaluations', 'write_campaign_report'):
        monkeypatch.setattr(module, name, lambda *a, **k: pytest.fail('gate must skip evaluation/report'))
    assert module.main(['--resume', '--out-dir', str(tmp_path), '--execute', '--acquisition-limit', '1']) == int(failed)
    assert seen == [dict(max_new_acquisitions=1)]


def worker_cleanup_receipt():
    return dict(reaped=True, threads_stopped=True, remaining_owned_pids=[], returncode=0,
        signalled=[], worker_cleanup=None, worker_closed_receipt={'type': 'closed', 'request_id': None},
        transport='ros2_v1', ros_wire=dict(cleanup_complete=True, executor_thread_stopped=True,
            cleanup_thread_stopped=True, error=None, cleanup_error=None))


@pytest.mark.parametrize('failure', ['bridge_exit', 'missing_closed', 'omitted_worker_fields', 'malformed_closed',
    'forced_worker', 'bad_returncode', 'stream_unclean', 'stream_mismatch', 'stream_malformed',
    'wire_error', 'wire_cleanup_error', 'wire_live', 'missing_wire', 'malformed_wire'])
def test_present_worker_and_ros_failures_never_qualify(failure):
    from activebench.realtime_campaign import qualified_cleanup
    cleanup = worker_cleanup_receipt()
    if failure == 'bridge_exit': cleanup['returncode'] = 1
    elif failure == 'missing_closed': cleanup['worker_closed_receipt'] = None
    elif failure == 'omitted_worker_fields':
        del cleanup['worker_closed_receipt'], cleanup['worker_cleanup']
    elif failure == 'malformed_closed': cleanup['worker_closed_receipt'] = []
    elif failure == 'forced_worker': cleanup['signalled'] = [{'pid': 42, 'signal': 15}]
    elif failure == 'bad_returncode': cleanup['returncode'] = False
    elif failure.startswith('stream_'):
        cleanup['worker_closed_receipt']['cleanup'] = {'clean': failure != 'stream_unclean'}
        cleanup['worker_cleanup'] = copy.deepcopy(cleanup['worker_closed_receipt']['cleanup'])
        if failure == 'stream_mismatch': cleanup['worker_cleanup']['clean'] = False
        if failure == 'stream_malformed': cleanup['worker_cleanup'] = []
    elif failure == 'wire_error': cleanup['ros_wire']['error'] = 'bridge transport failed'
    elif failure == 'wire_cleanup_error': cleanup['ros_wire']['cleanup_error'] = 'executor failed'
    elif failure == 'wire_live': cleanup['ros_wire']['executor_thread_stopped'] = False
    elif failure == 'missing_wire': cleanup['ros_wire'] = None
    elif failure == 'malformed_wire': cleanup['ros_wire'] = []
    assert not qualified_cleanup({'cleanup': cleanup})


def test_historical_blocking_and_streaming_clean_receipts():
    from activebench.realtime_campaign import qualified_cleanup
    cleanup = worker_cleanup_receipt()
    assert qualified_cleanup({'cleanup': cleanup})
    cleanup['worker_cleanup'] = {'clean': True, 'errors': []}
    cleanup['worker_closed_receipt']['cleanup'] = copy.deepcopy(cleanup['worker_cleanup'])
    assert qualified_cleanup({'cleanup': cleanup})
    assert qualified_cleanup({'cleanup': dict(reaped=True, threads_stopped=True, remaining_owned_pids=[])})


def test_outer_exit_zero_cannot_hide_inner_bridge_failure(tmp_path):
    roster = plan(tmp_path)
    def launch(command, check):
        out = Path(command[command.index('--out')+1]); out.mkdir()
        cleanup = worker_cleanup_receipt()
        cleanup.update(returncode=1, worker_closed_receipt=None,
                       signalled=[{'pid': 42, 'signal': 15}])
        (out/'manifest.json').write_text(json.dumps(dict(failure=None,
            clock={'mode': 'realtime_wall_v1'}, runtime={'cleanup': cleanup})))
        return SimpleNamespace(returncode=0)
    rows = execute_campaign(roster, tmp_path, run=launch)
    assert rows[0]['returncode'] == 0 and rows[0]['acquisition'] == 'completed'
    assert rows[0]['qualification'] == 'failed' and rows[0]['comparable'] is False
    assert rows[1]['block_reason'] == 'previous_cleanup_unknown_or_incomplete'


def test_resume_identity_and_started_output_are_rejected(tmp_path):
    roster = plan(tmp_path)
    prepare_campaign(roster, tmp_path)
    changed = copy.deepcopy(roster); changed['cells'][0]['identity'] = 'changed'
    with pytest.raises(ValueError, match='identity changed'):
        prepare_campaign(changed, tmp_path)
    folder = tmp_path/'cells'/roster['cells'][0]['key']
    (folder/'episode').mkdir()
    with pytest.raises(ValueError, match='already started'):
        execute_campaign(roster, tmp_path, run=lambda *a, **k: pytest.fail('must not launch'))


def test_source_identity_includes_untracked_source_but_does_not_follow_assets(tmp_path):
    local = tmp_path/'native'; local.mkdir(parents=True)
    source = local/'untracked.cpp'; source.write_text('int value = 1;')
    external = tmp_path/'external'; external.mkdir(); (external/'weights.bin').write_bytes(b'blob')
    (local/'assets').symlink_to(external, target_is_directory=True)
    original = source_identity(tmp_path)
    assert original['native/assets'] == {'symlink': str(external)}
    assert not any('weights.bin' in name for name in original)
    source.write_text('int value = 2;')
    assert source_identity(tmp_path) != original


def test_historical_clock_is_rejected_and_failed_manifest_cannot_pass(tmp_path):
    with pytest.raises(ValueError, match='explicit realtime_wall_v1'):
        plan_campaign([('x', Path('x.yaml'), {'episode': {'clock_mode': 'sync_wall'}})],
                      {'random': {'agent': 'random'}}, tmp_path,
                      habitat_python='python', ros_python='python', sources={})
    roster = plan(tmp_path)
    def launch(command, check):
        out = Path(command[command.index('--out')+1]); out.mkdir()
        (out/'manifest.json').write_text(json.dumps({'failure': 'unsupported capability',
                                                 'clock': {'mode': 'realtime_wall_v1'},
                                                 'runtime': {'cleanup': {'reaped': True, 'threads_stopped': True, 'remaining_owned_pids': []}}}))
        return SimpleNamespace(returncode=0)
    assert all(row['acquisition'] == 'failed' for row in execute_campaign(roster, tmp_path, run=launch))


def test_existing_launch_claim_prevents_duplicate_launch(tmp_path):
    roster = plan(tmp_path)
    prepare_campaign(roster, tmp_path)
    folder = tmp_path/'cells'/roster['cells'][0]['key']
    (folder/'launch-claim.json').write_text('{"owner_pid": 123}')
    with pytest.raises(FileExistsError):
        execute_campaign(roster, tmp_path, run=lambda *a, **k: pytest.fail('duplicate launch'))


def test_source_drift_before_launch_keeps_roster_and_refuses_execution(tmp_path):
    roster = plan(tmp_path)
    statuses = execute_impl(roster, tmp_path, source_check=lambda: {'source': 'new'},
                            run=lambda *a, **k: pytest.fail('must not launch changed source'))
    assert len(statuses) == 2
    assert all(row['failure'] == 'source_changed' and row['launch_state'] == 'not_started'
               for row in statuses)
    assert json.loads((tmp_path/'campaign.json').read_text())['denominator'] == 2


def write_recorded_episode(root, *, stage_receipt=True):
    root.mkdir(parents=True, exist_ok=True)
    frames = []
    for i, stamp in enumerate([.013, .101, 1.009, 1.021, 2.029]):
        (root/f'{i}.png').write_bytes(bytes([i]))
        frames.append({'time': stamp, 'file_path': f'{i}.png',
                       'transform_matrix': [[i, stamp]], 'depth_path': f'{i}.png'})
    (root/'transforms_stream.json').write_text(json.dumps({'w': 4, 'h': 3, 'frames': frames}))
    (root/'manifest.json').write_text(json.dumps({'failure': None, 'native_reconstruction': {'status': 'available'}}))
    if stage_receipt:
        from activebench.processes import run_stage
        run_stage([sys.executable, '-c', 'pass'], stdout=subprocess.DEVNULL, timeout=2,
                  receipt=root/'acquisition-process.json')
    return frames


def test_recorded_offline_selection_has_no_interpolation_or_new_exposures(tmp_path):
    from activebench.realtime_campaign import recorded_offline_mirror
    source, destination = tmp_path/'recorded', tmp_path/'offline'
    frames = write_recorded_episode(source)
    recipe = {'backend': 'gsplat', 'resolution': None,
              'input_selection': 'recorded_greedy_minimum_gap_1s_v1'}
    receipt = recorded_offline_mirror(source, destination, recipe)
    output = json.loads((destination/'transforms_stream.json').read_text())['frames']
    assert receipt['source_frame_indices'] == [0, 3, 4]
    assert [row['time'] for row in output] == [frames[i]['time'] for i in [0, 3, 4]]
    assert [row['transform_matrix'] for row in output] == [frames[i]['transform_matrix'] for i in [0, 3, 4]]
    assert receipt['pose_interpolation'] is False and receipt['new_exposures'] is False
    assert (destination/output[0]['file_path']).stat().st_ino == (source/'0.png').stat().st_ino
    assert receipt['files'][output[0]['file_path']]['sha256']
    with pytest.raises(ValueError, match='rerender qualification'):
        recorded_offline_mirror(source, tmp_path/'wrong-size', dict(recipe, resolution=[1600, 1200]))


def test_offline_waits_for_all_acquisitions_and_uses_one_common_backend(tmp_path, monkeypatch):
    from activebench.realtime_campaign import execute_offline
    import activebench.campaign
    import activebench.configuration
    monkeypatch.setattr(activebench.campaign, 'validate_assets', lambda *args: {'frozen': True})
    monkeypatch.setattr(activebench.configuration, 'cell_identity', lambda config: ('room', 'dynamic', 0))
    roster = plan(tmp_path, offline_backend='gsplat', assets_dir=tmp_path/'assets',
                  asset_record={'frozen': True}, offline_iterations=2)
    prepare_campaign(roster, tmp_path)
    events = []
    def retrain(mirror, *args, **kw):
        events.append(('offline', kw['backend'], kw['iterations']))
        offline_stage_receipt(mirror, kw['backend'])
    stages = SimpleNamespace(run_coverage=lambda *a: events.append('coverage'), run_retrain=retrain)
    with pytest.raises(ValueError, match='all acquisition cells'):
        execute_offline(roster, tmp_path, stages=stages, source_check=lambda: {'source': 'hash'}, gpu_check=lambda: [])
    def launch(command, check):
        events.append('acquisition')
        out = Path(command[command.index('--out')+1])
        write_recorded_episode(out)
        manifest = json.loads((out/'manifest.json').read_text())
        manifest['clock'] = {'mode': 'realtime_wall_v1'}
        manifest['runtime'] = {'cleanup': {'reaped': True, 'threads_stopped': True, 'remaining_owned_pids': []}}
        (out/'manifest.json').write_text(json.dumps(manifest))
        return SimpleNamespace(returncode=0)
    execute_campaign(roster, tmp_path, run=launch)
    rows = execute_offline(roster, tmp_path, stages=stages, source_check=lambda: {'source': 'hash'}, gpu_check=lambda: [])
    assert events == ['acquisition', 'acquisition', 'coverage', ('offline', 'gsplat', 2),
                      'coverage', ('offline', 'gsplat', 2)]
    assert all(row['offline_reconstruction'] == 'completed' for row in rows)
    assert all(cell['identity_data']['offline_recipe'] == roster['offline_recipe'] for cell in roster['cells'])
    assert roster['offline_recipe']['native_fallback'] is False
    assert all('--ros-sensor-payloads' in cell['command'] for cell in roster['cells'])
    assert all(cell['command'][cell['command'].index('--native-deadline-policy')+1] == 'none' for cell in roster['cells'])


def test_new_comparison_rejects_all_gt_and_non_ros_transport(tmp_path):
    with pytest.raises(ValueError, match='unsupported transport'):
        plan(tmp_path, transport='pipe')
    with pytest.raises(ValueError, match='minimal inputs'):
        plan_campaign([('x', Path('x.yaml'), {'episode': {'clock_mode': 'realtime_wall_v1', 'input_mode': 'all_gt'}})],
                      {'random': {'agent': 'random'}}, tmp_path, habitat_python='python', ros_python='python', sources={})


def test_inline_method_config_uses_isolated_qualified_interpreter(tmp_path):
    roster = plan_campaign([('room__dynamic__s0', Path('/config.yaml'),
                             {'episode': {'clock_mode': 'realtime_wall_v1'}})],
                           {'random': {'agent': 'random', 'environment': 'inline', 'options': {}}},
                           tmp_path, habitat_python='/habitat/bin/python',
                           ros_python='/qualified/ros/bin/python', sources={})
    command = roster['cells'][0]['command']
    assert command[command.index('--agent-python')+1] == '/qualified/ros/bin/python'
    assert '--agent-env' not in command
    assert '--ros-sensor-payloads' in command


@pytest.mark.parametrize('cleanup', [None, {'reaped': False, 'threads_stopped': True, 'remaining_owned_pids': [44]},
                                     {'reaped': True, 'threads_stopped': False, 'remaining_owned_pids': []}])
def test_incomplete_cleanup_blocks_next_acquisition(tmp_path, cleanup):
    roster = plan(tmp_path)
    calls = []
    def launch(command, check):
        calls.append(command)
        out = Path(command[command.index('--out')+1]); out.mkdir()
        (out/'manifest.json').write_text(json.dumps({'failure': None,
            'clock': {'mode': 'realtime_wall_v1'}, 'runtime': {'cleanup': cleanup}}))
        return SimpleNamespace(returncode=0)
    rows = execute_campaign(roster, tmp_path, run=launch)
    assert len(calls) == 1
    assert rows[0]['acquisition'] == 'completed'  # Preserve the observed result.
    assert rows[0]['qualification'] == 'failed' and rows[0]['comparable'] is False
    assert rows[1]['acquisition'] == 'blocked_not_started'
    assert rows[1]['block_reason'] == 'previous_cleanup_unknown_or_incomplete'
    assert 'failure' not in rows[1]


def test_missing_manifest_has_unknown_cleanup_and_stops_roster(tmp_path):
    calls = []
    def launch(command, check):
        calls.append(command)
        return SimpleNamespace(returncode=1)
    rows = execute_campaign(plan(tmp_path), tmp_path, run=launch)
    assert len(calls) == 1 and rows[0]['manifest_present'] is False
    assert rows[1]['acquisition'] == 'blocked_not_started'


def test_source_change_during_acquisition_preserves_outcome_but_excludes_comparison(tmp_path):
    roster = plan(tmp_path)
    source = {'source': 'hash'}
    calls = []
    def launch(command, check):
        calls.append(command)
        out = Path(command[command.index('--out')+1]); out.mkdir()
        (out/'manifest.json').write_text(json.dumps({'failure': None,
            'clock': {'mode': 'realtime_wall_v1'},
            'runtime': {'cleanup': {'reaped': True, 'threads_stopped': True, 'remaining_owned_pids': []}}}))
        source['source'] = 'changed'
        return SimpleNamespace(returncode=0)
    rows = execute_impl(roster, tmp_path, run=launch, source_check=lambda: dict(source), gpu_check=lambda: [])
    assert len(calls) == 1 and rows[0]['acquisition'] == 'completed'
    assert rows[0]['qualification_failure'] == 'source_changed_during_run'
    assert rows[0]['postcell_source_identity'] == {'source': 'changed'}
    assert rows[0]['comparable'] is False and rows[1]['launch_state'] == 'not_started'


def test_shared_gpu_busy_blocks_without_launching_or_killing(tmp_path):
    rows = execute_impl(plan(tmp_path), tmp_path, source_check=lambda: {'source': 'hash'},
                        gpu_check=lambda: ['1234, other-research-job'],
                        run=lambda *a, **kw: pytest.fail('must not launch'))
    assert all(row['acquisition'] == 'blocked_not_started' for row in rows)
    assert rows[0]['gpu_compute_apps'] == ['1234, other-research-job']


@pytest.mark.parametrize('drain', [0., 120.])
def test_outer_acquisition_timeout_includes_opt_in_legacy_drain(tmp_path, monkeypatch, drain):
    import activebench.processes
    roster = plan(tmp_path)
    roster['cells'] = roster['cells'][:1]
    roster['cells'][0]['config']['episode']['realtime'] = dict(
        setup_timeout_s=11., cleanup_grace_s=7., legacy_drain_timeout_s=drain)
    roster['denominator'] = len(roster['cells'])
    observed = []
    def stage(command, **kwargs):
        observed.append(kwargs['timeout'])
        out = Path(command[command.index('--out')+1]); out.mkdir()
        (out/'manifest.json').write_text(json.dumps(dict(failure=None,
            clock={'mode': 'realtime_wall_v1'}, runtime={'cleanup': dict(
                reaped=True, threads_stopped=True, remaining_owned_pids=[])})))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(activebench.processes, 'run_stage', stage)
    rows = execute_campaign(roster, tmp_path)
    assert observed == [300.+11.+7.+120.+drain]
    assert rows[0]['qualification'] == 'qualified'


def test_default_acquisition_stage_measures_before_launch_and_mirrors_real_receipt(tmp_path):
    from activebench.realtime_campaign import recorded_offline_mirror
    from activebench.processes import group_members
    roster = plan(tmp_path)
    roster['cells'] = roster['cells'][:1]
    roster['denominator'] = 1
    cell = roster['cells'][0]
    episode = tmp_path/'cells'/cell['key']/'episode'
    metadata_receipt = episode.parent/'acquisition-process.json'
    code = """
import json,sys,time
from pathlib import Path
out,receipt=map(Path,sys.argv[1:])
assert not out.exists(), 'episode must stay fresh until child launch'
end=time.monotonic()+2
while not receipt.exists() and time.monotonic()<end: time.sleep(.001)
measured=json.loads(receipt.read_text())
assert measured['pid'] > 0 and 'gpu_used_mib_before' in measured
out.mkdir()
(out/'manifest.json').write_text(json.dumps({'failure':None,'clock':{'mode':'realtime_wall_v1'},
 'runtime':{'cleanup':{'reaped':True,'threads_stopped':True,'remaining_owned_pids':[]}}}))
"""
    cell['command'] = [sys.executable, '-c', code, str(episode), str(metadata_receipt)]
    rows = execute_campaign(roster, tmp_path)
    assert rows[0]['acquisition'] == 'completed' and rows[0]['comparable'] is True
    original = metadata_receipt.read_bytes()
    record = json.loads(original)
    assert record['command'] == cell['command'] and record['pid'] == record['pgid']
    assert record['returncode'] == 0 and record['remaining_owned_pids'] == []
    assert not group_members(record['pgid'])
    assert (episode/'acquisition-process.json').read_bytes() == original
    write_recorded_episode(episode, stage_receipt=False)
    mirror = tmp_path/'mirror'
    frozen = recorded_offline_mirror(episode, mirror,
        {'backend':'gsplat','resolution':None,'input_selection':'recorded_greedy_minimum_gap_1s_v1'})
    assert (mirror/'acquisition-process.json').read_bytes() == original
    from activebench.configuration import file_digest
    assert frozen['acquisition_process_sha256'] == file_digest(metadata_receipt)


def test_offline_missing_historical_receipt_is_not_synthesized(tmp_path):
    from activebench.realtime_campaign import recorded_offline_mirror
    source, mirror = tmp_path/'source', tmp_path/'mirror'
    write_recorded_episode(source, stage_receipt=False)
    with pytest.raises(FileNotFoundError):
        recorded_offline_mirror(source, mirror,
            {'backend':'gsplat','resolution':None,'input_selection':'recorded_greedy_minimum_gap_1s_v1'})
    assert not mirror.exists() and not (source/'acquisition-process.json').exists()


def test_default_stage_timeout_reaps_group_and_preserves_measured_receipt(tmp_path, monkeypatch):
    import activebench.processes as processes
    original_stage = processes.run_stage
    def short_stage(command, **kwargs):
        kwargs['timeout'] = .05
        return original_stage(command, **kwargs)
    monkeypatch.setattr(processes, 'run_stage', short_stage)
    roster = plan(tmp_path)
    roster['cells'][0]['command'] = [sys.executable, '-c', 'import time; time.sleep(30)']
    rows = execute_campaign(roster, tmp_path)
    folder = tmp_path/'cells'/roster['cells'][0]['key']
    receipt = json.loads((folder/'acquisition-process.json').read_text())
    assert rows[0]['acquisition'] == 'failed' and 'TimeoutExpired' in rows[0]['failure']
    assert receipt['returncode'] != 0 and receipt['remaining_owned_pids'] == []
    assert not processes.group_members(receipt['pgid'])
    assert not (folder/'episode').exists()
    assert rows[1]['acquisition'] == 'blocked_not_started'



def offline_stage_receipt(mirror, backend, code='pass'):
    from activebench.processes import run_stage
    receipt = mirror/'reconstructions'/('common-' + backend)/'evaluation-process.json'
    receipt.parent.mkdir(parents=True, exist_ok=True)
    return run_stage([sys.executable, '-c', code], stdout=subprocess.DEVNULL,
                     timeout=2, receipt=receipt)


def completed_acquisition(command, check):
    out = Path(command[command.index('--out')+1])
    write_recorded_episode(out)
    manifest = json.loads((out/'manifest.json').read_text())
    manifest.update(clock={'mode': 'realtime_wall_v1'}, runtime={'cleanup': {
        'reaped': True, 'threads_stopped': True, 'remaining_owned_pids': []}})
    (out/'manifest.json').write_text(json.dumps(manifest))
    return SimpleNamespace(returncode=0)


def offline_roster(tmp_path, monkeypatch, **kwargs):
    import activebench.campaign
    import activebench.configuration
    monkeypatch.setattr(activebench.campaign, 'validate_assets', lambda *args: {'frozen': True})
    monkeypatch.setattr(activebench.configuration, 'cell_identity', lambda config: ('room', 'dynamic', 0))
    roster = plan(tmp_path, offline_backend='raum-native', assets_dir=tmp_path/'assets',
                  asset_record={'frozen': True}, **kwargs)
    execute_campaign(roster, tmp_path, run=completed_acquisition)
    return roster


def test_offline_rechecks_inner_worker_even_if_old_status_claims_comparable(tmp_path, monkeypatch):
    from activebench.realtime_campaign import execute_offline
    roster = offline_roster(tmp_path, monkeypatch)
    for cell in roster['cells']:
        path = tmp_path/'cells'/cell['key']/'status.json'
        status = json.loads(path.read_text())
        status['cleanup'] = worker_cleanup_receipt()
        status['cleanup']['returncode'] = 1
        path.write_text(json.dumps(status))
    def forbidden(*args, **kwargs):
        pytest.fail('failed inner worker must never start offline stages')
    rows = execute_offline(roster, tmp_path,
        stages=SimpleNamespace(run_coverage=forbidden, run_retrain=forbidden),
        source_check=lambda: {'source': 'hash'}, gpu_check=lambda: [])
    assert all(row['offline_failure'] == 'acquisition_cleanup_not_qualified' for row in rows)


def test_per_scene_interpreter_frozen_and_fallback_preserved(tmp_path):
    config = {'episode': {'clock_mode': 'realtime_wall_v1'}, 'campaign': {'scene': 'gsroom'}}
    config2 = dict(config, campaign={'scene': 'meshroom'})
    selected = [('gsroom__d0__s0', Path('/gs.yaml'), config),
                ('meshroom__d0__s0', Path('/mesh.yaml'), config2)]
    options = dict(habitat_python='/fallback/bin/python', ros_python='/ros/bin/python', sources={})
    mappings = {'gsroom': '/qualified/gs/bin/python'}
    roster = plan_campaign(selected, {'random': {'agent': 'random'}}, tmp_path,
                           habitat_python_by_scene=mappings, **options)
    assert [cell['command'][0] for cell in roster['cells']] == [
        '/qualified/gs/bin/python', '/fallback/bin/python']
    assert roster['cells'][0]['identity_data']['habitat_python'] == '/qualified/gs/bin/python'
    changed = plan_campaign(selected, {'random': {'agent': 'random'}}, tmp_path,
                           habitat_python_by_scene={'gsroom': '/other/bin/python'}, **options)
    assert changed['identity'] != roster['identity']
    prepare_campaign(roster, tmp_path)
    with pytest.raises(ValueError, match='identity changed'):
        prepare_campaign(changed, tmp_path)
    mappings['gsroom'] = '/mutated'
    assert roster['cells'][0]['habitat_python'] == '/qualified/gs/bin/python'
    with pytest.raises(ValueError, match='absolute entry paths'):
        plan_campaign(selected, {'random': {'agent': 'random'}}, tmp_path,
                      habitat_python_by_scene={'gsroom': 'relative/python'}, **options)


def test_unsupported_predeclared_preserves_denominator_and_continues(tmp_path, monkeypatch):
    from activebench.realtime_campaign import execute_offline
    reason = 'Original method requires a triangle collision mesh; GS scene has none.'
    key = 'room__dynamic__s0__random'
    roster = plan(tmp_path, unsupported_cells={key: reason}, offline_backend='raum-native',
                  assets_dir=tmp_path/'assets', asset_record={'frozen': True})
    assert roster['denominator'] == 2
    assert roster['cells'][0]['identity_data']['declared_unsupported_reason'] == reason
    calls = []
    def launch(command, check):
        calls.append(command)
        return completed_acquisition(command, check)
    rows = execute_campaign(roster, tmp_path, run=launch)
    assert len(calls) == 1
    assert rows[0]['acquisition'] == 'unsupported_not_started'
    assert rows[0]['launch_state'] == 'not_started' and rows[0]['unsupported_reason'] == reason
    assert rows[1]['acquisition'] == 'completed'
    assert not (tmp_path/'cells'/key/'launch-claim.json').exists()
    assert not (tmp_path/'cells'/key/'episode').exists()
    assert len(execute_campaign(roster, tmp_path, run=launch)) == 2 and len(calls) == 1
    import activebench.campaign
    import activebench.configuration
    monkeypatch.setattr(activebench.campaign, 'validate_assets', lambda *args: {'frozen': True})
    monkeypatch.setattr(activebench.configuration, 'cell_identity', lambda config: ('room', 'dynamic', 0))
    stages = SimpleNamespace(run_coverage=lambda *args: None,
        run_retrain=lambda mirror, *args, **kw: offline_stage_receipt(mirror, kw['backend']))
    rows = execute_offline(roster, tmp_path, stages=stages,
                           source_check=lambda: {'source': 'hash'}, gpu_check=lambda: [])
    assert rows[0]['offline_reconstruction'] == 'blocked_acquisition'
    assert rows[1]['offline_reconstruction'] == 'completed'
    changed = plan(tmp_path, unsupported_cells={key: 'different reason'}, offline_backend='raum-native',
                   assets_dir=tmp_path/'assets', asset_record={'frozen': True})
    with pytest.raises(ValueError, match='identity changed'):
        prepare_campaign(changed, tmp_path)
    with pytest.raises(ValueError, match='unknown campaign cells'):
        plan(tmp_path/'other', unsupported_cells={'unknown': reason})


def test_managed_pause_finishes_one_flight_then_resumes(tmp_path, monkeypatch):
    from activebench import realtime_campaign as campaign
    roster = plan(tmp_path)
    calls = []
    request = tmp_path / '.pause'
    monkeypatch.setenv('ACTIVEBENCH_BENCH_PAUSE', str(request))

    def launch(command, check):
        calls.append(command)
        if len(calls) == 1:
            request.touch()
        return completed_acquisition(command, check)

    with pytest.raises(campaign._PauseRequested):
        execute_campaign(roster, tmp_path, run=launch)
    paths = [tmp_path/'cells'/cell['key'] for cell in roster['cells']]
    assert [json.loads((p/'status.json').read_text())['acquisition'] for p in paths] == ['completed', 'planned']
    first = (paths[0]/'launch-claim.json').read_bytes()
    assert not (paths[1]/'launch-claim.json').exists()
    request.unlink()
    rows = execute_campaign(roster, tmp_path, run=launch)
    assert len(calls) == 2 and all(r['acquisition'] == 'completed' for r in rows)
    assert first == (paths[0]/'launch-claim.json').read_bytes()


def test_managed_pause_waits_for_current_scorer(tmp_path, monkeypatch):
    from activebench import realtime_campaign as campaign
    roster = offline_roster(tmp_path, monkeypatch)
    calls = []
    request = tmp_path / '.pause'
    monkeypatch.setenv('ACTIVEBENCH_BENCH_PAUSE', str(request))

    def retrain(mirror, *args, **kwargs):
        calls.append(mirror)
        if len(calls) == 1:
            request.touch()
        offline_stage_receipt(mirror, kwargs['backend'])

    def score():
        return campaign.execute_offline(roster, tmp_path, stages=SimpleNamespace(
            run_coverage=lambda *a: None, run_retrain=retrain),
            source_check=lambda: {'source': 'hash'}, gpu_check=lambda: [])

    with pytest.raises(campaign._PauseRequested):
        score()
    paths = [tmp_path/'cells'/cell['key']/'status.json' for cell in roster['cells']]
    assert [json.loads(path.read_text())['offline_reconstruction'] for path in paths] == ['completed', 'not_requested']
    request.unlink()
    assert all(r['offline_reconstruction'] == 'completed' for r in score())
    assert len(calls) == len(set(calls)) == 2


def test_managed_pause_has_no_premature_report(tmp_path, monkeypatch):
    from activebench import realtime_campaign as campaign
    roster = plan(tmp_path)
    prepare_campaign(roster, tmp_path)
    request = tmp_path / '.pause'
    monkeypatch.setenv('ACTIVEBENCH_BENCH_PAUSE', str(request))
    monkeypatch.setattr(campaign, 'source_identity', lambda: {'source': 'hash'})
    monkeypatch.setattr(campaign, 'write_campaign_report', lambda *a, **k: pytest.fail('Not a final group'))
    request.touch()
    assert campaign.main(['--resume', '--out-dir', str(tmp_path), '--execute']) == 130
    assert not (tmp_path/'report/results.json').exists()
    assert not list(tmp_path.glob('cells/*/launch-claim.json'))


def test_unsupported_never_checks_gpu_or_launches(tmp_path):
    roster = plan(tmp_path, unsupported_cells={
        'room__dynamic__s0__random': 'missing input', 'room__dynamic__s0__activegs': 'missing input'})
    rows = execute_impl(roster, tmp_path, run=lambda *a, **k: pytest.fail('must not launch'),
        gpu_check=lambda: pytest.fail('must not inspect GPU'),
        source_check=lambda: pytest.fail('no source claim for unsupported input'))
    assert len(rows) == 2 and all(row['acquisition'] == 'unsupported_not_started' for row in rows)


def test_offline_failed_process_reaped_source_checked_and_next_cell_continues(tmp_path, monkeypatch):
    from activebench.realtime_campaign import execute_offline
    from activebench.processes import group_members
    roster = offline_roster(tmp_path, monkeypatch)
    calls = []
    def retrain(mirror, *args, **kwargs):
        calls.append(mirror)
        result = offline_stage_receipt(mirror, kwargs['backend'],
                                       code='raise SystemExit(1)' if len(calls) == 1 else 'pass')
        if result.returncode:
            raise RuntimeError('actual offline process failed')
    rows = execute_offline(roster, tmp_path, stages=SimpleNamespace(
        run_coverage=lambda *a: None, run_retrain=retrain),
        source_check=lambda: {'source': 'hash'}, gpu_check=lambda: [])
    assert [row['offline_reconstruction'] for row in rows] == ['failed', 'completed']
    assert rows[0]['offline_cleanup_qualified'] is True
    assert rows[0]['postoffline_source_identity'] == {'source': 'hash'}
    assert not group_members(rows[0]['offline_process']['pgid'])


def test_offline_missing_receipt_blocks_later_cells(tmp_path, monkeypatch):
    from activebench.realtime_campaign import execute_offline
    roster = offline_roster(tmp_path, monkeypatch)
    calls = []
    def retrain(*args, **kwargs):
        calls.append(args)
        raise RuntimeError('failure with unknown process cleanup')
    rows = execute_offline(roster, tmp_path, stages=SimpleNamespace(
        run_coverage=lambda *a: None, run_retrain=retrain),
        source_check=lambda: {'source': 'hash'}, gpu_check=lambda: [])
    assert len(calls) == 1
    assert rows[0]['offline_cleanup_qualified'] is False
    assert rows[0]['offline_process_receipt_error']
    assert rows[1]['offline_failure'] == 'previous_offline_cleanup_unknown_or_incomplete'


def test_offline_source_change_on_failure_blocks_later_cells(tmp_path, monkeypatch):
    from activebench.realtime_campaign import execute_offline
    roster = offline_roster(tmp_path, monkeypatch)
    source = {'source': 'hash'}
    calls = []
    def retrain(mirror, *args, **kwargs):
        calls.append(mirror)
        offline_stage_receipt(mirror, kwargs['backend'], code='raise SystemExit(1)')
        source['source'] = 'changed'
        raise RuntimeError('retained failed stage')
    rows = execute_offline(roster, tmp_path, stages=SimpleNamespace(
        run_coverage=lambda *a: None, run_retrain=retrain),
        source_check=lambda: dict(source), gpu_check=lambda: [])
    assert len(calls) == 1
    assert rows[0]['offline_qualification_failure'] == 'source_changed_during_offline'
    assert rows[0]['postoffline_source_identity'] == source
    assert rows[1]['offline_failure'] == 'source_changed'


def regional_roster(tmp_path, monkeypatch):
    """Synthetic manifests isolate runner ownership; evaluation physics is separate."""
    from activebench.configuration import digest
    import activebench.campaign
    import activebench.configuration
    config = {'episode': {'clock_mode': 'realtime_wall_v1', 'max_sim_time': 300},
              'distractors': [{'speed': 2}], 'sensors': {'rgb_hz': 10}}
    record = {'room__s0': dict(configs={'dynamic': config}, config_digests={'dynamic': digest(config)})}
    monkeypatch.setattr(activebench.campaign, 'validate_assets', lambda *args: {'frozen': True})
    monkeypatch.setattr(activebench.campaign, 'validate_regional_assets', lambda *args: record)
    monkeypatch.setattr(activebench.configuration, 'cell_identity', lambda config: ('room', 'dynamic', 0))
    roster = plan(tmp_path, offline_backend='raum-native', assets_dir=tmp_path/'assets',
                  asset_record={'frozen': True}, regional_dir=tmp_path/'regional')
    execute_campaign(roster, tmp_path, run=completed_acquisition)
    return roster, record


def test_regional_assets_frozen_and_same_common_map_scored_without_retraining(tmp_path, monkeypatch):
    from activebench.realtime_campaign import execute_offline
    roster, record = regional_roster(tmp_path, monkeypatch)
    assert roster['offline_recipe']['regional_assets'] == record
    assert all(cell['identity_data']['offline_recipe']['regional_assets'] == record for cell in roster['cells'])
    events = []
    def train(mirror, *args, **kwargs):
        events.append(('train', mirror))
        offline_stage_receipt(mirror, kwargs['backend'])
    def score(mirror, *args, **kwargs):
        events.append(('regional', mirror))
        assert kwargs['run_name'] == 'common-raum-native'
        assert kwargs['suffix'] == '-regional' and kwargs['strict'] is True
        assert kwargs['eval_set'] == tmp_path/'regional'/'room__s0'
        offline_stage_receipt(mirror, kwargs['backend'] + '-regional')
    rows = execute_offline(roster, tmp_path, stages=SimpleNamespace(
        run_coverage=lambda *args: None, run_retrain=train, run_extra_eval=score),
        source_check=lambda: {'source': 'hash'}, gpu_check=lambda: [])
    assert [event[0] for event in events] == ['train','regional','train','regional']
    assert events[0][1] == events[1][1] and events[2][1] == events[3][1]
    assert all(row['offline_reconstruction'] == row['offline_regional_reconstruction'] == 'completed' for row in rows)
    assert all(row['offline_regional_cleanup_qualified'] and row['offline_cleanup_qualified'] for row in rows)
    assert all(row['offline_regional_process']['returncode'] == 0 for row in rows)


def test_regional_changed_targets_refuse_before_any_training(tmp_path, monkeypatch):
    from activebench.realtime_campaign import execute_offline
    import activebench.campaign
    roster, record = regional_roster(tmp_path, monkeypatch)
    changed = copy.deepcopy(record)
    changed['room__s0']['target_sha256'] = 'changed'
    monkeypatch.setattr(activebench.campaign, 'validate_regional_assets', lambda *args: changed)
    with pytest.raises(ValueError, match='regional evaluation assets changed'):
        execute_offline(roster, tmp_path, stages=SimpleNamespace(),
            source_check=lambda: {'source': 'hash'}, gpu_check=lambda: [])


def test_regional_missing_owner_receipt_blocks_later_training(tmp_path, monkeypatch):
    from activebench.realtime_campaign import execute_offline
    roster, _ = regional_roster(tmp_path, monkeypatch)
    calls = []
    def train(mirror, *args, **kwargs):
        calls.append(mirror)
        offline_stage_receipt(mirror, kwargs['backend'])
    rows = execute_offline(roster, tmp_path, stages=SimpleNamespace(
        run_coverage=lambda *args: None, run_retrain=train, run_extra_eval=lambda *args, **kwargs: None),
        source_check=lambda: {'source': 'hash'}, gpu_check=lambda: [])
    assert len(calls) == 1
    assert rows[0]['offline_regional_cleanup_qualified'] is False
    assert rows[0]['offline_reconstruction'] == 'failed'
    assert rows[1]['offline_failure'] == 'previous_offline_cleanup_unknown_or_incomplete'


def test_regional_failed_owned_process_remains_failure_and_clean_next_cell_runs(tmp_path, monkeypatch):
    from activebench.realtime_campaign import execute_offline
    roster, _ = regional_roster(tmp_path, monkeypatch)
    calls = []
    def score(mirror, *args, **kwargs):
        calls.append(mirror)
        result = offline_stage_receipt(mirror, kwargs['backend'] + '-regional',
            code='raise SystemExit(1)' if len(calls) == 1 else 'pass')
        if result.returncode:
            raise RuntimeError('synthetic failed exposure score')
    rows = execute_offline(roster, tmp_path, stages=SimpleNamespace(
        run_coverage=lambda *args: None,
        run_retrain=lambda mirror, *args, **kwargs: offline_stage_receipt(mirror, kwargs['backend']),
        run_extra_eval=score), source_check=lambda: {'source': 'hash'}, gpu_check=lambda: [])
    assert [row['offline_reconstruction'] for row in rows] == ['failed','completed']
    assert rows[0]['offline_regional_reconstruction'] == 'failed'
    assert rows[0]['offline_regional_process']['returncode'] == 1
    assert rows[0]['offline_cleanup_qualified'] is True


def test_regional_budget_override_cannot_reuse_old_labels(tmp_path, monkeypatch):
    import activebench.campaign
    import activebench.configuration
    from activebench.configuration import digest
    config = {'episode': {'clock_mode': 'realtime_wall_v1', 'max_sim_time': 300},
              'distractors': [{'speed': 2}], 'sensors': {'rgb_hz': 10}}
    record = {'room__s0': dict(configs={'dynamic': config}, config_digests={'dynamic': digest(config)})}
    monkeypatch.setattr(activebench.campaign, 'validate_regional_assets', lambda *args: record)
    monkeypatch.setattr(activebench.configuration, 'cell_identity', lambda config: ('room','dynamic',0))
    with pytest.raises(ValueError, match='effective campaign duration'):
        plan(tmp_path, offline_backend='gsplat', assets_dir=tmp_path/'assets',
             regional_dir=tmp_path/'regional', budget_seconds=200)
    with pytest.raises(ValueError, match='common offline backend'):
        plan(tmp_path, regional_dir=tmp_path/'regional')


def native_evaluation_roster(tmp_path, monkeypatch):
    import activebench.campaign
    import activebench.configuration
    from activebench.realtime_campaign import execute_offline
    monkeypatch.setattr(activebench.campaign,'validate_assets',lambda *args: {'frozen':True})
    monkeypatch.setattr(activebench.configuration,'cell_identity',lambda config: ('room','dynamic',0))
    config = {'episode':{'clock_mode':'realtime_wall_v1','max_sim_time':300}}
    methods = {name:dict(agent=name,options={},native_reconstruction=kind)
        for name,kind in [('activegs','gaussians'),('gavis','gaussians'),('magician','points')]}
    roster = plan_campaign([('room__dynamic__s0',Path('/frozen.yaml'),config)],methods,tmp_path,
        habitat_python='/habitat/python',ros_python='/ros/python',sources={'source':'hash'},
        offline_backend='raum-native',assets_dir=tmp_path/'assets',asset_record={'frozen':True},
        native_deadline_policy='final_gaussian_v1',evaluate_native_final=True)
    execute_campaign(roster,tmp_path,run=completed_acquisition)
    execute_offline(roster,tmp_path,stages=SimpleNamespace(run_coverage=lambda *a:None,
        run_retrain=lambda mirror,*a,**kw:offline_stage_receipt(mirror,kw['backend'])),
        source_check=lambda:{'source':'hash'},gpu_check=lambda:[])
    return roster


def native_score_receipt(folder, code='pass'):
    from activebench.processes import run_stage
    directory=folder/'native-evaluation'
    directory.mkdir()
    return run_stage([sys.executable,'-c',code],stdout=subprocess.DEVNULL,
                     timeout=2,receipt=directory/'process.json')


def test_native_evaluation_separate_phase_skips_voxels_and_keeps_common_scores(tmp_path,monkeypatch):
    from activebench.realtime_campaign import execute_native_evaluations
    roster=native_evaluation_roster(tmp_path,monkeypatch)
    calls=[]
    def score(folder,samples,**kw):
        calls.append(folder)
        assert kw['cube_set']==tmp_path/'assets'/'eval'/'room__s0'
        assert kw['regional_set'] is None
        native_score_receipt(folder)
        return dict(complete=True,additional_training=False)
    rows=execute_native_evaluations(roster,tmp_path,stages=SimpleNamespace(run_native_final_evaluation=score),
        source_check=lambda:{'source':'hash'},gpu_check=lambda:[])
    assert len(calls)==2
    assert [row['native_final_evaluation'] for row in rows]==['completed','completed','not_applicable']
    assert all(row['offline_reconstruction']=='completed' for row in rows)
    assert all(row.get('native_evaluation_cleanup_qualified') for row in rows[:2])


def test_native_failure_does_not_change_any_completed_common_score(tmp_path,monkeypatch):
    from activebench.realtime_campaign import execute_native_evaluations
    roster=native_evaluation_roster(tmp_path,monkeypatch)
    calls=[]
    def score(folder,samples,**kw):
        calls.append(folder)
        process=native_score_receipt(folder,'raise SystemExit(1)' if len(calls)==1 else 'pass')
        if process.returncode:
            raise RuntimeError('synthetic native scorer failed')
        return dict(complete=True)
    rows=execute_native_evaluations(roster,tmp_path,stages=SimpleNamespace(run_native_final_evaluation=score),
        source_check=lambda:{'source':'hash'},gpu_check=lambda:[])
    assert [row['native_final_evaluation'] for row in rows]==['failed','completed','not_applicable']
    assert all(row['offline_reconstruction']=='completed' for row in rows)
    assert rows[0]['native_evaluation_cleanup_qualified'] is True


def test_native_unknown_cleanup_blocks_later_native_cells(tmp_path,monkeypatch):
    from activebench.realtime_campaign import execute_native_evaluations
    roster=native_evaluation_roster(tmp_path,monkeypatch)
    calls=[]
    def score(folder,samples,**kw):
        calls.append(folder)
        (folder/'native-evaluation').mkdir()
        return dict(complete=True)
    rows=execute_native_evaluations(roster,tmp_path,stages=SimpleNamespace(run_native_final_evaluation=score),
        source_check=lambda:{'source':'hash'},gpu_check=lambda:[])
    assert len(calls)==1
    assert rows[0]['native_evaluation_cleanup_qualified'] is False
    assert rows[1]['native_evaluation_failure']=='previous_native_evaluation_cleanup_unknown'
    assert all(row['offline_reconstruction']=='completed' for row in rows)


def failed_application_with_reaped_resources():
    writer = dict(process_integrity_pass=True, returncode=0, remaining_owned_pids=[],
                  forced_signals=[], error=None, pending_jobs=0, accepted_jobs=3, completed_jobs=3,
                  failed_jobs=0, remaining_buffer_paths=[])
    cleanup = worker_cleanup_receipt()
    cleanup.update(returncode=1, pgid=42002, episode_id='failed-application-fixture', worker_closed_receipt=None,
                   required_sensor_writer=copy.deepcopy(writer), evaluator_writer=copy.deepcopy(writer))
    cleanup['ros_wire'].update(closed=True, executor_stopped=True)
    return dict(acquisition='failed', failure={'type': 'IndexError'}, cleanup=cleanup,
                acquisition_process=dict(returncode=1, pgid=42001,
                                         remaining_owned_pids=[], terminated_owned_pids=[]))


def test_reaped_application_error_allows_next_cell_but_not_success_qualification(monkeypatch):
    from activebench.realtime_campaign import clean_failed_acquisition_resources, qualified_cleanup
    monkeypatch.setattr('activebench.processes.group_members', lambda pgid: [])
    status = failed_application_with_reaped_resources()
    assert clean_failed_acquisition_resources(status)
    assert not qualified_cleanup(status)
    assert status['acquisition'] == 'failed' and status['failure']['type'] == 'IndexError'


@pytest.mark.parametrize('failure', [
    'active_group', 'unknown_group', 'forced', 'orphan', 'threads', 'wire',
    'missing_writer', 'pending_writer', 'failed_writer', 'incomplete_writer',
    'bad_exit_type', 'closed_unclean', 'not_failed', 'receipt_error',
    'writer_failed_jobs', 'negative_accepted', 'buffers_remain', 'wire_open',
    'wire_executor_live', 'missing_owner_identity'])
def test_failed_application_continuation_still_rejects_unsafe_cleanup(monkeypatch, failure):
    from activebench.realtime_campaign import clean_failed_acquisition_resources
    status = failed_application_with_reaped_resources()
    monkeypatch.setattr('activebench.processes.group_members', lambda pgid: [])
    if failure == 'active_group':
        monkeypatch.setattr('activebench.processes.group_members', lambda pgid: [pgid])
    elif failure == 'unknown_group':
        del status['acquisition_process']['pgid']
    elif failure == 'forced': status['cleanup']['signalled'] = [15]
    elif failure == 'orphan': status['acquisition_process']['remaining_owned_pids'] = [42]
    elif failure == 'threads': status['cleanup']['threads_stopped'] = False
    elif failure == 'wire': status['cleanup']['ros_wire']['cleanup_error'] = 'failed'
    elif failure == 'missing_writer': del status['cleanup']['required_sensor_writer']
    elif failure == 'pending_writer': status['cleanup']['evaluator_writer']['pending_jobs'] = 1
    elif failure == 'failed_writer': status['cleanup']['required_sensor_writer']['process_integrity_pass'] = False
    elif failure == 'incomplete_writer': status['cleanup']['required_sensor_writer']['completed_jobs'] = 2
    elif failure == 'bad_exit_type': status['cleanup']['returncode'] = True
    elif failure == 'closed_unclean': status['cleanup']['worker_cleanup'] = {'clean': False}
    elif failure == 'not_failed': status['acquisition'] = 'completed'
    elif failure == 'receipt_error': status['process_receipt_error'] = 'missing receipt'
    elif failure == 'writer_failed_jobs': status['cleanup']['required_sensor_writer']['failed_jobs'] = 1
    elif failure == 'negative_accepted':
        status['cleanup']['required_sensor_writer'].update(accepted_jobs=-1, completed_jobs=-1)
    elif failure == 'buffers_remain': status['cleanup']['evaluator_writer']['remaining_buffer_paths'] = ['left.buf']
    elif failure == 'wire_open': status['cleanup']['ros_wire']['closed'] = False
    elif failure == 'wire_executor_live': status['cleanup']['ros_wire']['executor_stopped'] = False
    elif failure == 'missing_owner_identity': del status['cleanup']['episode_id']
    assert not clean_failed_acquisition_resources(status)


def test_offline_concurrent_cells_overlap_share_one_gpu_check_and_record_policy(tmp_path, monkeypatch):
    import threading
    from activebench.realtime_campaign import execute_offline
    roster = offline_roster(tmp_path, monkeypatch)
    barrier = threading.Barrier(2, timeout=10)
    seen, gpu_checks = [], []
    def retrain(mirror, *args, **kwargs):
        seen.append(kwargs.get('release_check'))
        barrier.wait()   # times out unless both cells train at the same time
        offline_stage_receipt(mirror, kwargs['backend'])
    rows = execute_offline(roster, tmp_path, stages=SimpleNamespace(
        run_coverage=lambda *a: None, run_retrain=retrain),
        source_check=lambda: {'source': 'hash'}, gpu_check=lambda: gpu_checks.append(1) or [], jobs=2)
    assert [row['offline_reconstruction'] for row in rows] == ['completed', 'completed']
    assert gpu_checks == [1]
    assert seen == ['acquisition_group_exited_v1'] * 2
    for row in rows:
        assert row['offline_concurrency'] == {'policy': 'concurrent_cells_v1', 'jobs': 2, 'min_free_gib': None}
        assert row['offline_started_at_unix'] <= row['offline_finished_at_unix']
        assert row['offline_cleanup_qualified'] is True and row['offline_comparable'] is True
    assert max(r['offline_started_at_unix'] for r in rows) < min(r['offline_finished_at_unix'] for r in rows)


def test_offline_concurrent_foreign_gpu_compute_launches_nothing(tmp_path, monkeypatch):
    from activebench.realtime_campaign import execute_offline
    roster = offline_roster(tmp_path, monkeypatch)
    def forbidden(*args, **kwargs):
        pytest.fail('no cell may start while foreign GPU compute is present')
    paths = [tmp_path/'cells'/cell['key']/'status.json' for cell in roster['cells']]
    before = [path.read_text() for path in paths]
    with pytest.raises(RuntimeError, match='active compute'):
        execute_offline(roster, tmp_path, stages=SimpleNamespace(run_coverage=forbidden, run_retrain=forbidden),
                        source_check=lambda: {'source': 'hash'}, gpu_check=lambda: ['4242, python'], jobs=2)
    # Untouched: a later run may still start these cells.
    assert [path.read_text() for path in paths] == before


def test_offline_concurrent_waits_for_free_memory_instead_of_failing(tmp_path, monkeypatch):
    import time as _time
    from activebench.realtime_campaign import execute_offline
    roster = offline_roster(tmp_path, monkeypatch)
    events = []
    def retrain(mirror, *args, **kwargs):
        events.append(('start', mirror.name))
        _time.sleep(.3)
        offline_stage_receipt(mirror, kwargs['backend'])
        events.append(('end', mirror.name))
    free = lambda: 64. if any(e[0] == 'end' for e in events) else 4.
    rows = execute_offline(roster, tmp_path, stages=SimpleNamespace(
        run_coverage=lambda *a: None, run_retrain=retrain),
        source_check=lambda: {'source': 'hash'}, gpu_check=lambda: [], jobs=2,
        min_free_gib=32, gpu_free_gib=free, poll_seconds=.05)
    assert [row['offline_reconstruction'] for row in rows] == ['completed', 'completed']
    assert [e[0] for e in events] == ['start', 'end', 'start', 'end']


def test_offline_concurrent_unqualified_cleanup_stops_new_launches(tmp_path, monkeypatch):
    import threading
    from activebench.realtime_campaign import execute_offline
    roster = offline_roster(tmp_path, monkeypatch)
    calls = []
    first_done = threading.Event()
    def retrain(*args, **kwargs):
        calls.append(args)
        first_done.set()
        raise RuntimeError('failure with unknown process cleanup')
    # One free slot at a time (memory gate) makes the second admission follow the first outcome.
    rows = execute_offline(roster, tmp_path, stages=SimpleNamespace(
        run_coverage=lambda *a: None, run_retrain=retrain),
        source_check=lambda: {'source': 'hash'}, gpu_check=lambda: [], jobs=2,
        min_free_gib=1, gpu_free_gib=lambda: 0., poll_seconds=.01)
    assert len(calls) == 1 and first_done.is_set()
    assert rows[0]['offline_cleanup_qualified'] is False
    assert rows[1]['offline_failure'] == 'previous_offline_cleanup_unknown_or_incomplete'


def test_offline_single_job_keeps_memory_baseline_handoff(tmp_path, monkeypatch):
    from activebench.realtime_campaign import execute_offline
    roster = offline_roster(tmp_path, monkeypatch)
    seen = []
    def retrain(mirror, *args, **kwargs):
        seen.append('release_check' in kwargs)
        offline_stage_receipt(mirror, kwargs['backend'])
    rows = execute_offline(roster, tmp_path, stages=SimpleNamespace(
        run_coverage=lambda *a: None, run_retrain=retrain),
        source_check=lambda: {'source': 'hash'}, gpu_check=lambda: [])
    assert seen == [False, False]
    assert all('offline_concurrency' not in row for row in rows)
    with pytest.raises(ValueError, match='positive integer'):
        execute_offline(roster, tmp_path, jobs=0)


def test_release_check_for_concurrent_offline_requires_only_exited_acquisition(tmp_path):
    from activebench.processes import wait_for_release
    episode = tmp_path/'episode'
    write_recorded_episode(episode)
    wait_for_release(episode, check='acquisition_group_exited_v1')
    record = json.loads((episode/'reconstruction-handoff.json').read_text())
    assert record['check'] == 'acquisition_group_exited_v1' and record['remaining_owned_pids'] == []
    with pytest.raises(ValueError, match='unknown release check'):
        wait_for_release(episode, check='none')


def test_resume_accepts_operational_offline_concurrency_options(tmp_path):
    from activebench.realtime_campaign import main
    roster = plan(tmp_path)
    prepare_campaign(roster, tmp_path)
    assert main(['--resume', '--out-dir', str(tmp_path), '--offline-jobs', '6', '--offline-min-free-gib', '20']) == 0
    with pytest.raises(SystemExit):
        main(['--resume', '--out-dir', str(tmp_path), '--offline-iterations', '10'])


# The reference method (`raum`) in a campaign cell: declared per-method environment and the continuous-motion anchor policy.
REPO = Path(__file__).resolve().parents[2]
CONTAINER_METHODS = REPO/'configs/container/methods.yaml'
RAUM_ENVIRONMENT = {'RAUM_NATIVE_CACHE_MODULE': '/opt/raum-native/cache/build/cache.so', 'OMP_NUM_THREADS': '1',
                       'RAUM_DEFER_SURFACE': '1', 'TORCH_HOME': '/data/methods/raum/torch',
                       'ACTIVEBENCH_GS_EXPORT_TIMING': '0'}


def raum_roster(tmp_path, *, continuous=True, environments='default', episode_realtime=None, **kwargs):
    config = {'episode': {'clock_mode': 'realtime_wall_v1', 'max_sim_time': 300,
                          'realtime': dict(episode_realtime or {})}}
    methods = {'random': {'agent': 'random', 'environment': 'inline', 'options': {}},
               'activegs': {'agent': 'activegs', 'environment': 'activegs', 'options': {}},
               'raum': {'agent': 'raum', 'python': '/opt/venvs/active-recon-ros312/bin/python',
                           'options': {'continuous_motion': True} if continuous else {}}}
    environments = {'raum': RAUM_ENVIRONMENT} if environments == 'default' else environments
    return plan_campaign([('room__d0__s0', Path('/frozen/room.yaml'), config)], methods, tmp_path,
                         habitat_python='/habitat/bin/python', ros_python='/ros/bin/python', sources={'source': 'hash'},
                         method_environments=environments, **kwargs)


def test_plan_freezes_environment_and_anchored_override_only_for_raum_cells(tmp_path):
    roster = raum_roster(tmp_path)
    random_cell, activegs_cell, own = roster['cells']
    data = own['identity_data']
    assert own['config']['episode']['realtime']['anchor_motion_policy'] == 'anchored'
    assert data['config'] == own['config']
    assert data['episode_override'] == {'policy': 'raum_continuous_motion_anchored_v1',
        'realtime': {'anchor_motion_policy': 'anchored'}, 'episode_declared': None}
    assert data['method_environment'] == {'policy': 'declared_acquisition_stage_v1',
        'variables': dict(sorted(RAUM_ENVIRONMENT.items())), 'removed_inherited_prefixes': ['RAUM_NATIVE_', 'RAUM_']}
    # The process environment never enters the method options or the command line.
    assert 'RAUM_NATIVE_CACHE_MODULE' not in json.dumps(own['command'])
    assert own['command'][own['command'].index('--agent-python')+1] == '/opt/venvs/active-recon-ros312/bin/python'
    for cell in (random_cell, activegs_cell):
        assert 'anchor_motion_policy' not in cell['config']['episode']['realtime']
        assert not {'episode_override', 'method_environment'} & set(cell['identity_data'])
    # Baselines unchanged: identical to the same roster planned without either mechanism.
    plain = raum_roster(tmp_path, continuous=False, environments=None)
    for index in (0, 1):
        assert roster['cells'][index] == plain['cells'][index]
    assert 'anchor_motion_policy' not in plain['cells'][2]['config']['episode']['realtime']
    assert not {'episode_override', 'method_environment'} & set(plain['cells'][2]['identity_data'])
    assert own['identity'] != plain['cells'][2]['identity'] and roster['identity'] != plain['identity']
    # An episode that already flies anchored is kept; an explicit stationary episode is refused, not overridden.
    kept = raum_roster(tmp_path, episode_realtime={'anchor_motion_policy': 'anchored'})['cells'][2]
    assert kept['identity_data']['episode_override']['episode_declared'] == 'anchored'
    with pytest.raises(ValueError, match='declares anchor_motion_policy'):
        raum_roster(tmp_path, episode_realtime={'anchor_motion_policy': 'stationary'})


@pytest.mark.parametrize('environments, message', [
    ({'unknown': {'OMP_NUM_THREADS': '1'}}, 'selected method aliases'),
    ({'raum': {}}, 'nonempty mapping'),
    ({'raum': {'OMP_NUM_THREADS': 1}}, 'must be strings'),
    ({'raum': {'ACTIVEBENCH_RUNTIME_OWNER': 'x'}}, 'method-owned selectors'),
    ({'raum': {'ACTIVEBENCH_OWNER_GC_POLICY': 'x'}}, 'method-owned selectors'),
    ({'raum': {'PYTHONPATH': '/elsewhere'}}, 'method-owned selectors'),
    ({'raum': {'CUDA_VISIBLE_DEVICES': '1'}}, 'method-owned selectors'),
    ({'raum': {'ROS_DOMAIN_ID': '7'}}, 'method-owned selectors'),
    ({'raum': {'raum_cache_module': 'x'}}, 'method-owned selectors')])
def test_method_environment_refuses_platform_owned_or_malformed_declarations(tmp_path, environments, message):
    with pytest.raises(ValueError, match=message):
        raum_roster(tmp_path, environments=environments)


def test_resume_keeps_frozen_environment_and_passes_it_only_to_raum_acquisition(tmp_path, monkeypatch):
    from activebench.campaign_output import load_resume
    roster = raum_roster(tmp_path)
    prepare_campaign(roster, tmp_path)
    resumed = load_resume(tmp_path)
    assert resumed == roster
    import os
    # The owner's shell may already export method-prefixed names (env.sh exports RAUM_ROOT);
    # only the two set below are expected in the removed list.
    for name in [name for name in os.environ if name.startswith(('RAUM_NATIVE_', 'RAUM_'))]:
        monkeypatch.delenv(name)
    monkeypatch.setenv('RAUM_NATIVE_STALE_SELECTOR', 'inherited')
    monkeypatch.setenv('RAUM_MAP_BUILD_DUTY', 'inherited')
    monkeypatch.setenv('TORCH_HOME', '/opt/torch-home')
    monkeypatch.setenv('ACTIVEBENCH_OWNER_GC_POLICY', 'campaign-wide')
    launched = []
    def launch(command, check, **kwargs):
        launched.append((command[command.index('--agent')+1], kwargs.get('env')))
        out = Path(command[command.index('--out')+1]); out.mkdir()
        (out/'manifest.json').write_text(json.dumps({'failure': None, 'clock': {'mode': 'realtime_wall_v1'},
            'runtime': {'cleanup': {'reaped': True, 'threads_stopped': True, 'remaining_owned_pids': []}}}))
        return SimpleNamespace(returncode=0)
    rows = execute_campaign(resumed, tmp_path, run=launch)
    assert [agent for agent, _ in launched] == ['random', 'activegs', 'raum']
    assert launched[0][1] is None and launched[1][1] is None  # baselines inherit the owner's environment
    stage = launched[2][1]
    assert {key: stage[key] for key in RAUM_ENVIRONMENT} == RAUM_ENVIRONMENT
    assert 'RAUM_NATIVE_STALE_SELECTOR' not in stage and 'RAUM_MAP_BUILD_DUTY' not in stage
    assert stage['ACTIVEBENCH_OWNER_GC_POLICY'] == 'campaign-wide' and stage['PATH'] == os.environ['PATH']
    assert rows[2]['method_environment']['removed_inherited'] == ['RAUM_MAP_BUILD_DUTY', 'RAUM_NATIVE_STALE_SELECTOR']
    assert 'method_environment' not in rows[0] and all(row['comparable'] for row in rows)
    frozen = json.loads((tmp_path/'cells'/roster['cells'][2]['key']/'benchmark-run.json').read_text())
    assert frozen == roster['cells'][2]


def test_real_acquisition_stage_receives_the_declared_environment(tmp_path, monkeypatch):
    roster = raum_roster(tmp_path)
    roster['cells'] = [roster['cells'][0], roster['cells'][2]]
    roster['denominator'] = 2
    code = """
import json,os,sys
from pathlib import Path
out=Path(sys.argv[1]);out.mkdir()
(out/'env.json').write_text(json.dumps(dict(os.environ)))
(out/'manifest.json').write_text(json.dumps({'failure':None,'clock':{'mode':'realtime_wall_v1'},
 'runtime':{'cleanup':{'reaped':True,'threads_stopped':True,'remaining_owned_pids':[]}}}))
"""
    episodes = [tmp_path/'cells'/cell['key']/'episode' for cell in roster['cells']]
    for cell, episode in zip(roster['cells'], episodes):
        cell['command'] = [sys.executable, '-c', code, str(episode)]
    monkeypatch.setenv('RAUM_NATIVE_STALE_SELECTOR', 'inherited')
    rows = execute_campaign(roster, tmp_path, machine_check=lambda: {'busy_reason': None})
    assert [row['acquisition'] for row in rows] == ['completed', 'completed']
    baseline, own = (json.loads((episode/'env.json').read_text()) for episode in episodes)
    assert baseline['RAUM_NATIVE_STALE_SELECTOR'] == 'inherited' and 'RAUM_DEFER_SURFACE' not in baseline
    assert {key: own[key] for key in RAUM_ENVIRONMENT} == RAUM_ENVIRONMENT and 'RAUM_NATIVE_STALE_SELECTOR' not in own


BOX_POLICY_ENV, BOX_SCENE_METHODS_ENV = 'ACTIVEBENCH_WORKSPACE_BOX_POLICY', 'ACTIVEBENCH_WORKSPACE_BOX_SCENE_METHODS'
START_BOX = 'start_box_40x40x10_v1'


def test_workspace_box_policy_enters_a_cell_identity_only_under_a_non_default_campaign_policy(tmp_path, monkeypatch):
    import activebench.workspace_box as workspace_box
    monkeypatch.delenv(BOX_POLICY_ENV, raising=False)
    monkeypatch.delenv(BOX_SCENE_METHODS_ENV, raising=False)
    default = plan(tmp_path)
    assert [cell['alias'] for cell in default['cells']] == ['random', 'activegs']
    assert all('workspace_box_policy' not in cell['identity_data'] for cell in default['cells'])
    # Default: the same roster as a plan without the setting, whatever the exception list or an explicit scene_v1 says.
    with monkeypatch.context() as patch:
        patch.setattr(workspace_box, 'identity_entry', lambda agent: {})
        assert plan(tmp_path) == default
    monkeypatch.setenv(BOX_SCENE_METHODS_ENV, 'activegs, random')
    assert plan(tmp_path) == default
    monkeypatch.setenv(BOX_POLICY_ENV, 'scene_v1')
    assert plan(tmp_path) == default
    monkeypatch.delenv(BOX_SCENE_METHODS_ENV)
    # Another campaign policy: every cell freezes the policy of its own method; nothing else changes.
    monkeypatch.setenv(BOX_POLICY_ENV, START_BOX)
    boxed = plan(tmp_path)
    for cell, before in zip(boxed['cells'], default['cells']):
        data = dict(cell['identity_data'])
        assert data.pop('workspace_box_policy') == START_BOX and data == before['identity_data']
        assert cell['identity'] != before['identity'] and cell['command'] == before['command']
        assert cell['config'] == before['config']
    assert boxed['identity'] != default['identity']
    # A method of the exception list freezes scene_v1, explicitly: neither the default's nor the box cell's identity.
    monkeypatch.setenv(BOX_SCENE_METHODS_ENV, ' activegs ,')
    mixed = plan(tmp_path)
    assert mixed['cells'][0] == boxed['cells'][0]
    assert mixed['cells'][1]['identity_data']['workspace_box_policy'] == 'scene_v1'
    assert len({roster['cells'][1]['identity'] for roster in (default, boxed, mixed)}) == 3
    monkeypatch.setenv(BOX_SCENE_METHODS_ENV, 'activegs-adapter-v2')      # exact names only
    assert plan(tmp_path) == boxed
    monkeypatch.setenv(BOX_POLICY_ENV, 'start_box')
    with pytest.raises(ValueError, match='scene_v1, start_box_40x40x10_v1'):
        plan(tmp_path)


def test_prepared_campaign_is_not_flown_under_another_workspace_box_policy(tmp_path, monkeypatch):
    from activebench.campaign_output import load_resume
    monkeypatch.delenv(BOX_POLICY_ENV, raising=False)
    monkeypatch.delenv(BOX_SCENE_METHODS_ENV, raising=False)
    launched = []
    def launch(command, check, **kwargs):
        launched.append(command[command.index('--agent')+1])
        out = Path(command[command.index('--out')+1]); out.mkdir()
        (out/'manifest.json').write_text(json.dumps({'failure': None, 'clock': {'mode': 'realtime_wall_v1'},
            'runtime': {'cleanup': {'reaped': True, 'threads_stopped': True, 'remaining_owned_pids': []}}}))
        return SimpleNamespace(returncode=0)
    def planned(root, roster):
        return [json.loads((root/'cells'/cell['key']/'status.json').read_text())['acquisition'] for cell in roster['cells']]
    # A root prepared before the setting (or with the default) ...
    old = tmp_path/'default'
    roster = plan(old)
    prepare_campaign(roster, old)
    monkeypatch.setenv(BOX_POLICY_ENV, START_BOX)
    # ... is refused when planned again under another policy (the frozen roster comparison) ...
    with pytest.raises(ValueError, match='campaign identity changed'):
        prepare_campaign(plan(old), old)
    # ... and when its frozen plan is resumed under it: nothing is launched and the cells stay planned.
    resumed = load_resume(old)
    assert resumed == roster
    with pytest.raises(ValueError, match='workspace box policy changed since freeze'):
        execute_campaign(resumed, old, run=launch)
    assert launched == [] and planned(old, roster) == ['planned', 'planned']
    assert not list(old.glob('cells/*/launch-claim.json'))
    monkeypatch.delenv(BOX_POLICY_ENV)
    assert [row['acquisition'] for row in execute_campaign(resumed, old, run=launch)] == ['completed', 'completed']
    assert launched == ['random', 'activegs']
    # A root prepared under the start box with activegs excepted: the frozen entries are part of each cell identity.
    monkeypatch.setenv(BOX_POLICY_ENV, START_BOX)
    monkeypatch.setenv(BOX_SCENE_METHODS_ENV, 'activegs')
    new = tmp_path/'boxed'
    roster = plan(new)
    prepare_campaign(roster, new)
    assert [cell['identity_data']['workspace_box_policy'] for cell in roster['cells']] == [START_BOX, 'scene_v1']
    frozen = json.loads((new/'campaign.json').read_text())
    del frozen['cells'][1]['identity_data']['workspace_box_policy']
    (new/'campaign.json').write_text(json.dumps(frozen))
    with pytest.raises(ValueError, match='frozen campaign identity is invalid'):   # the roster digest covers the entry
        load_resume(new)
    from activebench.configuration import digest
    for cell in roster['cells']:                                                   # and so does each cell digest
        assert digest(cell['identity_data']) == cell['identity']
    assert digest(frozen['cells'][1]['identity_data']) != roster['cells'][1]['identity']
    (new/'campaign.json').write_text(json.dumps(roster))
    resumed = load_resume(new)
    del launched[:]
    # Without the policy the first cell is refused; with the policy but another list the excepted cell is.
    monkeypatch.delenv(BOX_POLICY_ENV)
    with pytest.raises(ValueError, match='frozen with start_box_40x40x10_v1'):
        execute_campaign(resumed, new, run=launch)
    assert launched == [] and planned(new, roster) == ['planned', 'planned']
    monkeypatch.setenv(BOX_POLICY_ENV, START_BOX)
    monkeypatch.delenv(BOX_SCENE_METHODS_ENV)
    with pytest.raises(ValueError, match='cell of activegs is frozen with scene_v1'):
        execute_campaign(resumed, new, run=launch)
    assert launched == ['random'] and planned(new, roster) == ['completed', 'planned']
    monkeypatch.setenv(BOX_SCENE_METHODS_ENV, 'activegs')
    assert [row['acquisition'] for row in execute_campaign(resumed, new, run=launch)] == ['completed', 'completed']
    assert launched == ['random', 'activegs']
