"""Real public preparation and metric reports use one complete result root."""
import json
from pathlib import Path
import shutil

import pytest

from activebench import realtime_campaign as campaign
from activebench.campaign_output import load_resume, validate_manifest
from activebench.configuration import write_json
from activebench.eval.benchmark_metrics import metric_policy
from test_benchmark_metrics import episode_fixture


def prepared_result(tmp_path):
    fixture = tmp_path/'fixture'
    fixture.mkdir()
    _, old_episode, surface, _, status = episode_fixture(fixture)
    root = tmp_path/'results'
    config = dict(seed=0, campaign=dict(scene='room', difficulty='dyn', protocol='cpu'),
                  habitat=dict(scene_path='room.gs.ply'),
                  episode=dict(clock_mode='realtime_wall_v1', max_sim_time=300))
    plan = campaign.plan_campaign([('room__dyn__s0', Path('/unused/config.yaml'), config)],
        {'estimated': dict(agent='random', options={}, environment='inline')}, root,
        habitat_python='/habitat/python', ros_python='/ros/python', sources={'source': 'fixture'},
        offline_backend='gsplat', assets_dir=surface.parent.parent, asset_record={},
        benchmark_metrics=metric_policy(), native_deadline_policy='final_gaussian_v1',
        evaluate_native_final=True)
    campaign.prepare_campaign(plan, root)
    cell = plan['cells'][0]
    episode = root/'cells'/cell['key']/'episode'
    shutil.copytree(old_episode, episode)
    for descriptor in [status['native_evaluation_result']['evaluations']['cube'],
                       status['native_evaluation_result']['trajectory']]:
        descriptor['path'] = str(episode/Path(descriptor['path']).relative_to(old_episode))
    write_json(episode.parent/'status.json', status)
    return root, plan, episode, status


def test_single_results_root_manifest_and_owned_metric_artifacts(tmp_path):
    root, plan, episode, status = prepared_result(tmp_path)
    manifest = validate_manifest(root, plan)
    summary = campaign.write_campaign_report(plan, root)
    report = root/'report'
    assert all((report/name).is_file() for name in ('results.json', 'results.csv', 'results.md'))
    assert summary['report_markdown'] == str(report/'results.md')
    assert not (root/'results').exists()
    assert not (root/'report.md').exists() and not (report/'report.md').exists()
    assert not any((root/name).exists() for name in ('results.json', 'results.csv', 'scores.json', 'scores.csv'))
    entry = manifest['cells'][0]
    assert root/entry['episode'] == episode
    expected_offline = root/'offline/room__dyn__s0/estimated'
    assert root/entry['offline'] == expected_offline
    row = json.loads((report/'results.json').read_text())['rows'][0]
    assert row['eval_path'] == str(expected_offline/'reconstructions/common-gsplat/eval.json')
    assert row['native_cube_eval_path'] == status['native_evaluation_result']['evaluations']['cube']['path']
    assert row['benchmark_metrics']['trajectory']['artifact_path'] == str(episode/'reconstructions/native-final-evaluation/trajectory.json')
    assert row['benchmark_metrics']['depth']['eval_path'] == str(episode/'reconstructions/native-final-evaluation/eval.json')
    assert row['trajectory_status'] == row['geometry_depth_status'] == row['coverage_status'] == 'completed'
    for descriptor in [status['native_evaluation_result']['evaluations']['cube'], status['native_evaluation_result']['trajectory']]:
        assert Path(descriptor['path']).resolve().is_relative_to((root/'cells').resolve())


def test_interrupted_report_stays_below_report_without_occupying_final(tmp_path):
    root, plan, _, _ = prepared_result(tmp_path)
    snapshot = campaign.write_campaign_report(plan, root, interrupted=True)
    snapshot_path = Path(snapshot['results_json'])
    assert snapshot_path.parent.parent == root/'report'
    assert snapshot_path.parent.name.startswith('interrupted-')
    assert (snapshot_path.parent/'results.md').is_file()
    assert not (root/'report/results.json').exists()
    final = campaign.write_campaign_report(plan, root)
    assert Path(final['results_json']) == root/'report/results.json'
    assert snapshot_path.exists()
    assert campaign.write_campaign_report(plan, root, interrupted=True) == snapshot


def test_imported_catalog_cannot_resume_even_under_expected_results_name(tmp_path):
    root = tmp_path/'results'
    root.mkdir()
    write_json(root/'campaign.json', dict(catalog_only=True, schema='activebench_realtime_campaign_v1'))
    with pytest.raises(ValueError, match='read-only'):
        load_resume(root)
