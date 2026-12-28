"""Real metric collection and terminal reports without a simulator or optimizer."""
import copy
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from activebench.configuration import file_digest, write_json
from activebench.eval.benchmark_metrics import collect_episode_metrics, flatten_metrics, frame_exposure, metric_policy
from activebench.eval.surface_samples import SurfaceSamples
from activebench.campaign_summary import write_results


def episode_fixture(tmp_path):
    root = tmp_path/'campaign'
    key = 'room__dyn__s0__estimated'
    episode = root/'cells'/key/'episode'
    episode.mkdir(parents=True)
    np.save(episode/'depth.npy', np.full((2, 2), 2., dtype=np.float32))
    write_json(episode/'transforms_stream.json', dict(w=2, h=2, fl_x=1., fl_y=1., cx=0., cy=0., frames=[
        dict(time=0., depth_path='depth.npy', transform_matrix=np.diag([1.,-1.,-1.,1.]).tolist())]))
    surface = tmp_path/'assets/surface/room.npz'
    surface.parent.mkdir(parents=True)
    SurfaceSamples(np.array([[0, 0, 2], [10, 0, 2]], dtype=np.float32),
                   np.array([[0, 0, -1], [0, 0, -1]], dtype=np.float32), {'voxel_size': .04}).save(surface)
    proposals = [dict(command_id='first', static_collision=True, dynamic_collision=True, unknown_or_outside=False),
                 dict(command_id='second', static_collision=False, dynamic_collision=False, unknown_or_outside=False)]
    manifest = dict(input_contract=dict(pose='withheld', depth='withheld'), failure=None,
        runtime=dict(method_acknowledged_sensor_count=2),
        sensor_publications=[dict(index=i, eligible_online=True, distractor_pixel_fraction=f)
                             for i, f in enumerate([.05, .10, .20, .21])],
        captures=[dict(sensor_sequence=2), dict(sensor_sequence=2)],
        collision_proposals=dict(schema='activebench_collision_proposals_v1', policy='reject_whole_action_v1',
            available=True, tested_proposals=2, static_collision_actions=1, dynamic_collision_actions=1,
            both_collision_actions=1, any_collision_actions=1, unknown_or_outside_actions=0, proposals=proposals))
    write_json(episode/'manifest.json', manifest)
    depth = episode/'reconstructions/native-final-evaluation/eval.json'
    write_json(depth, dict(appearance_per_stratum=dict(all=dict(depth_mae_fixed=.2, render_coverage=.5, depth_mae=.1))))
    pose = depth.with_name('trajectory.json')
    write_json(pose, dict(schema='activebench_trajectory_metrics_v1', status='completed',
        alignment=dict(method='SE3_first_camera', scale=1.), translation_rmse_m=.3, rotation_rmse_deg=2.,
        rpe_translation_rmse_m=.1, rpe_rotation_rmse_deg=1., source_coverage_fraction=.5, num_poses=2))
    status = dict(acquisition='completed', qualification='qualified', comparable=True, offline_reconstruction='failed',
        offline_failure='separate_offline_failure', native_final_evaluation='completed', native_evaluation_cleanup_qualified=True,
        native_evaluation_result=dict(complete=True, additional_training=False,
            evaluations=dict(cube=dict(path=str(depth), sha256=file_digest(depth))),
            trajectory=dict(status='completed', path=str(pose), sha256=file_digest(pose))))
    write_json(root/'cells'/key/'status.json', status)
    return root, episode, surface, manifest, status


def test_real_collection_all_metric_groups_and_threshold_denominators(tmp_path):
    root, episode, surface, manifest, status = episode_fixture(tmp_path)
    result = collect_episode_metrics(episode, status, metric_policy(), surface_path=surface, scene_path='room.gs.ply')
    assert result['status'] == 'completed'
    assert all(result[name]['status'] == 'completed' for name in ('coverage','collisions','dynamic_view','depth','trajectory'))
    assert result['coverage']['overall']['observed_frac'] == .5
    assert result['coverage']['reference']['type'] == 'gs_rendered_surrogate'
    assert result['coverage']['reference']['sha256'] == file_digest(surface)
    dynamic = result['dynamic_view']
    assert dynamic['captured']['num_frames'] == 4
    assert [r['num_frames'] for r in dynamic['captured']['thresholds']] == [3, 2, 1]
    assert dynamic['decision_anchors']['num_frames'] == 1  # no repeated-decision inflation
    assert dynamic['decision_anchors']['primary']['fraction'] == 1.
    assert dynamic['acknowledged_inputs']['primary']['fraction'] == 0.
    flat = flatten_metrics(result)
    assert flat['collision_static_actions'] == flat['collision_dynamic_actions'] == flat['collision_both_actions'] == 1
    assert flat['native_depth_mae_fixed'] == .2 and flat['trajectory_ate_rmse_m'] == .3


@pytest.mark.parametrize('pose,depth', [('gt','gt'), ('gt','withheld'), ('withheld','gt'), ('withheld','withheld')])
def test_geometry_applicability_uses_actual_input_privileges(tmp_path, pose, depth):
    _, episode, surface, manifest, status = episode_fixture(tmp_path)
    manifest['input_contract'] = dict(pose=pose, depth=depth)
    write_json(episode/'manifest.json', manifest)
    result = collect_episode_metrics(episode, status, metric_policy(), surface_path=surface)
    assert result['trajectory']['status'] == ('not_applicable' if pose == 'gt' else 'completed')
    assert result['depth']['status'] == ('not_applicable' if depth == 'gt' else 'completed')


def test_absent_output_does_not_become_zero_or_not_applicable(tmp_path):
    _, episode, surface, _, status = episode_fixture(tmp_path)
    status.pop('native_evaluation_result')
    result = collect_episode_metrics(episode, status, metric_policy(), surface_path=surface)
    assert result['trajectory']['status'] == result['depth']['status'] == 'unavailable'
    assert flatten_metrics(result)['trajectory_ate_rmse_m'] is None


@pytest.mark.parametrize('unknown,known', [('pose', 'depth'), ('depth', 'pose')])
def test_geometry_privileges_are_assessed_independently(tmp_path, unknown, known):
    _, episode, surface, manifest, status = episode_fixture(tmp_path)
    manifest['input_contract'].pop(unknown)
    write_json(episode/'manifest.json', manifest)
    result = collect_episode_metrics(episode, status, metric_policy(), surface_path=surface)
    section = {'pose': 'trajectory', 'depth': 'depth'}
    assert result[section[unknown]]['reason'] == 'unknown_input_privileges'
    assert result[section[known]]['status'] == 'completed'


@pytest.mark.parametrize('key,bad', [('depth_mae_fixed', -.2), ('render_coverage', 2.), ('depth_mae', float('nan'))])
def test_invalid_native_depth_keeps_other_report_groups(tmp_path, key, bad):
    _, episode, surface, _, status = episode_fixture(tmp_path)
    record = status['native_evaluation_result']['evaluations']['cube']
    value = json.loads(Path(record['path']).read_text())
    value['appearance_per_stratum']['all'][key] = bad
    Path(record['path']).write_text(json.dumps(value))
    record['sha256'] = file_digest(record['path'])
    result = collect_episode_metrics(episode, status, metric_policy(), surface_path=surface)
    assert result['depth']['status'] == 'invalid'
    assert result['trajectory']['status'] == result['coverage']['status'] == 'completed'
    json.dumps(result, allow_nan=False)


def test_operational_refusals_are_separate_from_collision_counts(tmp_path):
    _, episode, surface, manifest, status = episode_fixture(tmp_path)
    ledger = manifest['collision_proposals']
    ledger['proposals'][1]['operational_refusal'] = 'preflight_schedule_expired'
    ledger.update(rejected_actions=2, operational_refusal_actions=1)
    write_json(episode/'manifest.json', manifest)
    result = collect_episode_metrics(episode, status, metric_policy(), surface_path=surface)
    flat = flatten_metrics(result)
    assert flat['collision_rejected_actions'] == 2
    assert flat['collision_operational_refusal_actions'] == flat['collision_both_actions'] == 1


def test_malformed_coverage_cache_does_not_abort_remaining_groups(tmp_path):
    _, episode, surface, _, status = episode_fixture(tmp_path)
    cached = episode/'coverage.json'
    write_json(cached, dict(reference=None))
    result = collect_episode_metrics(episode, status, metric_policy(), surface_path=surface, coverage_path=cached)
    assert result['coverage']['status'] == 'invalid'
    assert result['trajectory']['status'] == result['dynamic_view']['status'] == 'completed'


def test_old_coverage_without_hash_is_recomputed_not_relabelled(tmp_path):
    _, episode, surface, _, status = episode_fixture(tmp_path)
    cached = episode/'coverage.json'
    write_json(cached, dict(overall=dict(num_points=1234, observed_frac=1., well_observed_frac=1.)))
    before = cached.read_bytes()
    result = collect_episode_metrics(episode, status, metric_policy(), surface_path=surface, coverage_path=cached)
    assert result['coverage']['overall']['observed_frac'] == .5
    assert result['coverage']['reference']['num_points'] == 2
    assert cached.read_bytes() == before


def test_downsampled_common_coverage_cannot_replace_full_trajectory_population(tmp_path):
    from dataclasses import asdict
    from activebench.eval.coverage import CoverageParams
    _, episode, surface, _, status = episode_fixture(tmp_path)
    cached = episode/'common-mirror/coverage.json'
    write_json(cached, dict(policy='reference_surface_observation_coverage', params=asdict(CoverageParams()),
        reference=dict(sha256=file_digest(surface)), frame_source=dict(transforms_sha256='downsampled-population'),
        overall=dict(num_points=2, observed_frac=1., well_observed_frac=1.)))
    result = collect_episode_metrics(episode, status, metric_policy(), surface_path=surface, coverage_path=cached)
    assert result['coverage']['overall']['observed_frac'] == .5
    assert result['coverage']['frame_source']['transforms_sha256'] == file_digest(episode/'transforms_stream.json')


@pytest.mark.parametrize('field,bad', [('input_contract', []), ('native_evaluation_result', ['bad'])])
def test_malformed_geometry_never_aborts_remaining_report_groups(tmp_path, field, bad):
    _, episode, surface, manifest, status = episode_fixture(tmp_path)
    if field == 'input_contract':
        manifest[field] = bad
        write_json(episode/'manifest.json', manifest)
    else:
        status[field] = bad
    result = collect_episode_metrics(episode, status, metric_policy(), surface_path=surface)
    assert result['trajectory']['status'] == 'invalid'
    assert result['collisions']['status'] == 'completed'


@pytest.mark.parametrize('key,bad', [('translation_rmse_m',-.5), ('source_coverage_fraction',2.), ('rpe_rotation_rmse_deg',float('nan'))])
def test_invalid_hashed_trajectory_numbers_are_not_completed(tmp_path, key, bad):
    _, episode, surface, _, status = episode_fixture(tmp_path)
    record = status['native_evaluation_result']['trajectory']
    pose = json.loads(Path(record['path']).read_text()); pose[key] = bad
    Path(record['path']).write_text(json.dumps(pose)); record['sha256'] = file_digest(record['path'])
    result = collect_episode_metrics(episode, status, metric_policy(), surface_path=surface)
    assert result['trajectory']['status'] == 'invalid'
    assert result['depth']['status'] == 'completed'


def test_changed_pose_artifact_and_invalid_exposure_have_separate_errors(tmp_path):
    _, episode, surface, manifest, status = episode_fixture(tmp_path)
    Path(status['native_evaluation_result']['trajectory']['path']).write_text('{}')
    manifest['sensor_publications'][0]['distractor_pixel_fraction'] = float('inf')
    (episode/'manifest.json').write_text(json.dumps(manifest))
    result = collect_episode_metrics(episode, status, metric_policy(), surface_path=surface)
    assert result['trajectory']['status'] == result['dynamic_view']['status'] == 'invalid'
    assert result['depth']['status'] == 'completed'


def test_failed_acquisition_keeps_partial_operational_logs(tmp_path):
    _, episode, surface, _, status = episode_fixture(tmp_path)
    status.update(acquisition='failed', failure='estimator_error')
    result = collect_episode_metrics(episode, status, metric_policy(), surface_path=surface)
    assert result['acquisition_scope'] == 'partial_or_disqualified'
    assert result['collisions']['static_collision_actions'] == 1
    assert result['dynamic_view']['captured']['num_frames'] == 4
    assert result['coverage']['status'] == result['trajectory']['status'] == 'blocked_acquisition'


def test_missing_manifest_and_false_collision_counts_are_explicit(tmp_path):
    _, episode, surface, manifest, status = episode_fixture(tmp_path)
    manifest['collision_proposals']['static_collision_actions'] = 0
    write_json(episode/'manifest.json', manifest)
    result = collect_episode_metrics(episode, status, metric_policy(), surface_path=surface)
    assert result['collisions']['status'] == 'invalid'
    (episode/'manifest.json').unlink()
    assert collect_episode_metrics(episode, status, metric_policy())['status'] == 'unavailable'


def test_terminal_real_multicell_report_includes_metrics_despite_offline_failure(tmp_path):
    root, episode, surface, _, status = episode_fixture(tmp_path)
    keys = ['room__dyn__s0__estimated', 'room__dyn__s0__failed', 'room__dyn__s0__unsupported']
    write_json(root/'cells'/keys[1]/'status.json', dict(status, acquisition='failed', failure='estimator_failed'))
    recipe = dict(denominator=3, identity='frozen', offline_backend='gsplat', benchmark_metrics=metric_policy(),
        assets_dir=str(surface.parent.parent), scene_configs=dict(room=dict(habitat=dict(scene_path='room.gs.ply'))),
        roster=[dict(key=key, unsupported_reason='not_supported' if i == 2 else None) for i,key in enumerate(keys)])
    before = file_digest(episode/'manifest.json')
    summary = write_results(root, recipe, campaign_root=root, output_dir=root/'report')
    rows = json.loads((root/'report/results.json').read_text())['rows']
    assert len(rows) == 3 and rows[0]['psnr'] is None
    assert rows[0]['coverage_observed_frac'] == .5 and rows[0]['trajectory_ate_rmse_m'] == .3
    assert rows[1]['trajectory_ate_rmse_m'] is rows[2]['trajectory_ate_rmse_m'] is None
    assert summary['benchmark_metrics_group_counts']['trajectory']['denominator'] == 3
    assert all(x in (root/'report/results.md').read_text() for x in ['Coverage', 'Static / dynamic', 'Pose ATE', 'unsupported'])
    with (root/'report/results.csv').open() as stream:
        csv_rows = list(csv.DictReader(stream))
    assert json.loads(csv_rows[0]['benchmark_metrics'])['dynamic_view']['captured']['num_frames'] == 4
    assert file_digest(episode/'manifest.json') == before
    assert write_results(root, recipe, campaign_root=root, output_dir=root/'report') == summary


@pytest.mark.parametrize('threshold', [True, 0, 1, float('nan'), -.1])
def test_invalid_primary_threshold_refused(threshold):
    with pytest.raises(ValueError):
        metric_policy(threshold)


def test_full_recorded_sidecar_reuses_math_and_preserves_sampled_cache(tmp_path, monkeypatch):
    from activebench.eval import coverage
    _, episode, surface, _, status = episode_fixture(tmp_path)
    sampled = episode/'common/coverage.json'
    write_json(sampled, dict(overall=dict(num_points=999, observed_frac=1., well_observed_frac=1.)))
    original_bytes = sampled.read_bytes()
    calls = []
    original = coverage.coverage_from_frames
    def measured(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)
    monkeypatch.setattr(coverage, 'coverage_from_frames', measured)
    first = collect_episode_metrics(episode, status, metric_policy(), surface_path=surface, coverage_path=sampled)
    second = collect_episode_metrics(episode, status, metric_policy(), surface_path=surface, coverage_path=sampled)
    assert first == second and len(calls) == 1
    assert first['coverage']['overall']['observed_frac'] == .5
    assert sampled.read_bytes() == original_bytes
    sidecar, = episode.glob('coverage-full-recorded-v1-*.json')
    raw = json.loads(sidecar.read_text())
    assert raw['frame_source']['transforms_sha256'] == file_digest(episode/'transforms_stream.json')
    assert raw['reference']['sha256'] == file_digest(surface)
    assert raw['overall']['num_points'] == 2


@pytest.mark.parametrize('section,field,bad', [
    ('frame_source','transforms_sha256','other-population'),
    ('reference','sha256','other-reference'),
    ('params','max_range',7.),
    ('overall','num_points',3),
    (None,'policy','other-policy'),
])
def test_invalid_full_recorded_sidecar_recomputes_without_overwriting(tmp_path, monkeypatch, section, field, bad):
    from activebench.eval import coverage
    _, episode, surface, _, status = episode_fixture(tmp_path)
    collect_episode_metrics(episode, status, metric_policy(), surface_path=surface)
    sidecar, = episode.glob('coverage-full-recorded-v1-*.json')
    invalid = json.loads(sidecar.read_text())
    (invalid[section] if section else invalid)[field] = bad
    sidecar.write_text(json.dumps(invalid))
    before = sidecar.read_bytes()
    calls = []
    original = coverage.coverage_from_frames
    def measured(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)
    monkeypatch.setattr(coverage, 'coverage_from_frames', measured)
    result = collect_episode_metrics(episode, status, metric_policy(), surface_path=surface)
    assert calls == [True] and result['coverage']['overall']['observed_frac'] == .5
    assert sidecar.read_bytes() == before


@pytest.mark.parametrize('change', ['transforms', 'reference'])
def test_changed_full_recorded_inputs_select_a_new_sidecar(tmp_path, monkeypatch, change):
    from activebench.eval import coverage
    _, episode, surface, _, status = episode_fixture(tmp_path)
    collect_episode_metrics(episode, status, metric_policy(), surface_path=surface)
    old, = episode.glob('coverage-full-recorded-v1-*.json')
    before = old.read_bytes()
    if change == 'transforms':
        path = episode/'transforms_stream.json'
        value = json.loads(path.read_text())
        value['frames'][0]['time'] = 1.
        write_json(path, value)
    else:
        data = SurfaceSamples.load(surface)
        data.points[0, 2] = 4.
        data.save(surface)
    result = collect_episode_metrics(episode, status, metric_policy(), surface_path=surface)
    assert result['coverage']['status'] == 'completed'
    assert result['coverage']['overall']['observed_frac'] == (.5 if change == 'transforms' else 0.)
    assert len(list(episode.glob('coverage-full-recorded-v1-*.json'))) == 2
    assert old.read_bytes() == before


def test_full_recorded_sidecar_write_failure_keeps_computed_result(tmp_path, monkeypatch):
    _, episode, surface, _, status = episode_fixture(tmp_path)
    original = Path.open
    def reject_sidecar(path, *args, **kwargs):
        if path.name.startswith('coverage-full-recorded-v1-') and args and args[0] == 'x':
            raise OSError('simulated read-only cache location')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', reject_sidecar)
    result = collect_episode_metrics(episode, status, metric_policy(), surface_path=surface)
    assert result['coverage']['status'] == 'completed'
    assert result['coverage']['overall']['observed_frac'] == .5
    assert not list(episode.glob('coverage-full-recorded-v1-*.json'))
