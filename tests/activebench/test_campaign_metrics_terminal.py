"""Terminal-stage exceptions retain genuine collector/report evidence."""
from contextlib import nullcontext
import json
from pathlib import Path

import pytest

from activebench import campaign as preparation
from activebench import campaign_output, overnight_campaign, realtime_campaign
from activebench.configuration import write_json
from activebench.eval.benchmark_metrics import metric_policy
from test_benchmark_metrics import episode_fixture


def plan_for(key, surface, enabled=True):
    return dict(identity='cpu-terminal', denominator=1, output_layout=realtime_campaign.OUTPUT_LAYOUT,
        cells=[dict(key=key, scene_cell='room__dyn__s0', config=dict(habitat=dict(scene_path='room.gs.ply')),
                    identity_data=dict(source={}), command=['CPU-stage-boundary'])],
        offline_recipe=dict(backend='gsplat', assets_dir=str(surface.parent.parent),
                            benchmark_metrics=metric_policy() if enabled else None))


def assert_terminal_report(folder):
    rows = json.loads((folder/'results.json').read_text())['rows']
    assert len(rows) == 1
    row = rows[0]
    assert row['coverage_status'] == row['collision_proposals_status'] == row['dynamic_view_status'] == 'completed'
    assert row['trajectory_status'] == row['geometry_depth_status'] == 'completed'
    assert row['psnr'] is None  # The failed common offline stage stays failed.
    assert row['trajectory_ate_rmse_m'] == .3
    assert row['benchmark_metrics']['collisions']['both_collision_actions'] == 1
    assert all(word in (folder/'results.md').read_text() for word in ('Coverage', 'Static / dynamic', 'Pose ATE'))


@pytest.mark.parametrize('stage', ['offline', 'native'])
def test_public_finally_reports_after_stage_exception(tmp_path, monkeypatch, stage):
    root, episode, surface, _, status = episode_fixture(tmp_path)
    key = episode.parent.name
    plan = plan_for(key, surface)
    monkeypatch.setattr(campaign_output, 'load_resume', lambda path: plan)
    monkeypatch.setattr(campaign_output, 'campaign_lock', lambda path: nullcontext())
    monkeypatch.setattr(campaign_output, 'write_progress', lambda *args: None)
    monkeypatch.setattr(realtime_campaign, 'source_identity', lambda: {})
    monkeypatch.setattr(realtime_campaign, 'prepare_campaign', lambda *args: None)
    monkeypatch.setattr(realtime_campaign, 'execute_campaign', lambda *args: [status])
    def fail(*args): raise RuntimeError(stage+' worker failed')
    monkeypatch.setattr(realtime_campaign, 'execute_offline', fail if stage == 'offline' else lambda *args: [status])
    monkeypatch.setattr(realtime_campaign, 'execute_native_evaluations', fail if stage == 'native' else lambda *args: [status])
    with pytest.raises(RuntimeError, match=stage+' worker failed'):
        realtime_campaign.main(['--resume', '--out-dir', str(root), '--execute'])
    snapshot = next((root/'report').glob('interrupted-*'))
    assert_terminal_report(snapshot)
    before = (snapshot/'results.json').read_bytes()
    # A later resume can finalize changed stage outcomes while retaining the abort.
    write_json(episode.parent/'status.json', dict(status, offline_reconstruction='blocked_acquisition', offline_failure=None))
    realtime_campaign.write_campaign_report(plan, root)
    assert (root/'report/results.json').is_file()
    assert (snapshot/'results.json').read_bytes() == before


@pytest.mark.parametrize('enabled', [True, False])
def test_overnight_exception_reports_only_opted_in_frozen_recipe(tmp_path, monkeypatch, enabled):
    root, episode, surface, _, status = episode_fixture(tmp_path)
    key = episode.parent.name
    runs = root/'runs'
    (runs/'cells').mkdir(parents=True)
    episode.parent.rename(runs/'cells'/key)
    # Native descriptors retain their owned episode-relative location after fixture relocation.
    status_path = runs/'cells'/key/'status.json'
    status = json.loads(status_path.read_text())
    for value in [status['native_evaluation_result']['evaluations']['cube'], status['native_evaluation_result']['trajectory']]:
        value['path'] = str(runs/'cells'/key/'episode'/Path(value['path']).relative_to(episode))
    write_json(status_path, status)
    plan = plan_for(key, surface, enabled)
    recipe = dict(identity='cpu-terminal', denominator=1, offline_backend='gsplat', offline_iterations=1,
        native_deadline_policy='none', ros_python='unused', habitat_python_by_scene={},
        unsupported_cells={}, source={}, roster=[dict(key=key, unsupported_reason=None)],
        assets_dir=str(surface.parent.parent), scene_configs=dict(room=dict(habitat=dict(scene_path='room.gs.ply'))))
    if enabled: recipe['benchmark_metrics'] = metric_policy()
    (root/'assets').mkdir()
    write_json(root/'assets/assets.json', {})
    monkeypatch.setattr(overnight_campaign, 'validate_frozen', lambda *args: None)
    monkeypatch.setattr(realtime_campaign, 'gpu_compute_apps', lambda: [])
    monkeypatch.setattr(preparation, 'select_configs', lambda *args: [])
    monkeypatch.setattr(preparation, 'resolve_methods', lambda *args: [])
    monkeypatch.setattr(preparation, 'validate_assets', lambda *args: {})
    monkeypatch.setattr(realtime_campaign, 'plan_campaign', lambda *args, **kwargs: plan)
    monkeypatch.setattr(realtime_campaign, 'prepare_campaign', lambda *args: None)
    monkeypatch.setattr(realtime_campaign, 'execute_campaign', lambda *args: [status])
    def fail(*args): raise RuntimeError('offline worker failed')
    monkeypatch.setattr(realtime_campaign, 'execute_offline', fail)
    with pytest.raises(RuntimeError, match='offline worker failed'):
        overnight_campaign.execute(root, recipe)
    if enabled:
        assert_terminal_report(next(root.glob('interrupted-*')))
    else:
        assert not (root/'results.md').exists()
        assert not (root/'results.json').exists()


def test_public_exception_does_not_present_running_acquisition_as_terminal(tmp_path, monkeypatch):
    root, episode, surface, _, status = episode_fixture(tmp_path)
    key = episode.parent.name
    write_json(episode.parent/'status.json', dict(status, acquisition='running'))
    plan = plan_for(key, surface)
    monkeypatch.setattr(campaign_output, 'load_resume', lambda path: plan)
    monkeypatch.setattr(campaign_output, 'campaign_lock', lambda path: nullcontext())
    monkeypatch.setattr(campaign_output, 'write_progress', lambda *args: None)
    monkeypatch.setattr(realtime_campaign, 'source_identity', lambda: {})
    monkeypatch.setattr(realtime_campaign, 'prepare_campaign', lambda *args: None)
    def fail(*args): raise RuntimeError('acquisition owner unresolved')
    monkeypatch.setattr(realtime_campaign, 'execute_campaign', fail)
    with pytest.raises(RuntimeError, match='owner unresolved'):
        realtime_campaign.main(['--resume', '--out-dir', str(root), '--execute'])
    assert not (root/'report/results.json').exists()


@pytest.mark.parametrize('enabled', [True, False])
def test_public_prepare_freezes_default_metrics_and_explicit_legacy_optout(tmp_path, monkeypatch, enabled):
    scene = tmp_path/'room.glb'
    scene.write_bytes(b'CPU scene placeholder; no renderer launched')
    config = dict(habitat=dict(scene_path=str(scene)), seed=0,
        campaign=dict(scene='room', difficulty='d0'),
        episode=dict(clock_mode='realtime_wall_v1', max_sim_time=300,
                     collision='swept3d_v1', collision_config={}))
    monkeypatch.setattr(preparation, 'select_configs', lambda *args: [('room__d0__s0', tmp_path/'room.yaml', config)])
    monkeypatch.setattr(preparation, 'resolve_methods', lambda *args: dict(random=dict(agent='random', options={})))
    monkeypatch.setattr(realtime_campaign, 'source_identity', lambda: {})
    root = tmp_path/'prepared'
    args = ['--configs-dir', str(tmp_path), '--out-dir', str(root)]
    if not enabled:
        args += ['--benchmark-metrics', 'none']
    assert realtime_campaign.main(args) == 0
    frozen = json.loads((root/'campaign.json').read_text())
    if enabled:
        assert frozen['offline_recipe']['benchmark_metrics'] == metric_policy()
        # the campaign default since 2026-11-10 (activebench.episode.CAMPAIGN_COLLISION_RESPONSE)
        assert frozen['cells'][0]['config']['episode']['collision_response'] == 'reject_whole_action_v1'
        assert not {'collision_lookahead_s', 'collision_reaction_s', 'collision_brake_decel_m_s2'} & set(
            frozen['cells'][0]['config']['episode'])
        assert 'collision_protocol' not in frozen   # declared for lookahead_stop_v1 plans only
    else:
        assert 'benchmark_metrics' not in frozen['offline_recipe']
        assert 'collision_response' not in frozen['cells'][0]['config']['episode']
        assert 'collision_protocol' not in frozen
    assert 'collision_response' not in config['episode']
    assert not (root/'cells'/frozen['cells'][0]['key']/'episode').exists()


def test_new_editor_export_declares_refusal_without_rewriting_source_config(tmp_path):
    from campaign_editor.backends.activebench.document import new_project, compile_scene
    from test_collision_runtime import proxy_spec
    spec = proxy_spec(tmp_path, wall=False)
    config = dict(habitat=dict(scene_path=spec.scene.habitat.scene_path), start_pose=[0, 1, 0, 0, 0], seed=0,
        distractors=[], humans=[], campaign=dict(scene='room', difficulty='d0'),
        episode=dict(clock_mode='realtime_wall_v1', max_sim_time=300,
                     collision='swept3d_v1', collision_config=spec.collision_config,
                     collision_response='prefix_cutoff_v1'))
    project = new_project([config], name='metric-export')
    compiled = compile_scene(project, 'room', 'd0', tmp_path/'compile')
    # new imports declare the motion dynamics defaults since 2026-11-09, so this export keeps the look-ahead stop
    # (brake at their A); a document without dynamics exports whole-action rejection (2026-11-10)
    assert compiled['episode']['collision_response'] == 'lookahead_stop_v1'
    assert compiled['episode']['collision_lookahead_s'] == 1.
    assert compiled['episode']['collision_reaction_s'] == .3
    assert compiled['motion']['dynamics']['max_acceleration_m_s2'] == 5.
    assert compiled['episode']['collision_brake_decel_m_s2'] == 5.
    constant = new_project([config], name='metric-export-constant')
    from campaign_editor.backends.activebench.document import DYNAMICS_CONSTRAINTS
    for key in DYNAMICS_CONSTRAINTS:
        constant['scenes'][0]['constraints'].pop(key)
    rejected = compile_scene(constant, 'room', 'd0', tmp_path/'compile-constant')
    assert rejected['episode']['collision_response'] == 'reject_whole_action_v1' and 'dynamics' not in rejected['motion']
    assert not {'collision_lookahead_s', 'collision_reaction_s', 'collision_brake_decel_m_s2'} & set(rejected['episode'])
    assert project['scenes'][0]['config']['episode']['collision_response'] == 'prefix_cutoff_v1'
    assert config['episode']['collision_response'] == 'prefix_cutoff_v1'
