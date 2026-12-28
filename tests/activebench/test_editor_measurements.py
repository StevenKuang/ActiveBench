"""Derived exposure persistence contracts; synthetic renders are not scene validation."""
import copy
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
import yaml

from activebench.common.camera import CameraIntrinsics
from campaign_editor.backends.activebench import evaluation
from campaign_editor.backends.activebench.document import (
    compile_scene, export_project, load_project, new_project, validate_project)
from campaign_editor.backends.activebench.measurements import (
    attach_measurement, measurement_current, regional_source, source_fingerprint,
    validate_measurement)


@pytest.fixture
def measured_project(tmp_path):
    asset = tmp_path / 'room.glb'
    asset.write_bytes(b'synthetic asset; renderer deliberately not invoked')
    config = dict(habitat=dict(scene_path=str(asset), width=4, height=4, hfov=75.),
        campaign=dict(scene='room', difficulty='dyn'), start_pose=[0., 1., 0., 0., 0.],
        seed=0, trajectory_seed=0, episode=dict(clock_mode='realtime_wall_v1', max_sim_time=2.,
            reconstruction_interval=.1, capture_cost=0.),
        imu=dict(frequency=100., gyroscope_random_walk=1e-5),
        distractors=[dict(name='chair', object_template='chair', object_diag_m=.1,
            trajectory=dict(type='waypoint_patrol', waypoints=[[-5., 0., 0.], [-4., 0., 0.]],
                            speed=.2, mode='pingpong'))], humans=[])
    project = new_project([config], name='receipt-contract')
    project.update(seed=0, trajectory_seed=0, budget_seconds=2.)
    scene = project['scenes'][0]
    views = [dict(position=[-1., 1., 0.], yaw=0., pitch=0.),
             dict(position=[1., 1., 0.], yaw=0., pitch=0.)]
    scene['evaluation']['regional'].update(views=views, severe_count=1, clean_count=1, candidate_count=2)
    labels = [{difficulty: dict(frac=.75, frac_persistent=.75, certified_clean=True, **{'class': 'severe'})
               for difficulty in ('d1', 'd2', 'd3')},
              {difficulty: dict(frac=0., frac_persistent=0., certified_clean=True, **{'class': 'clean'})
               for difficulty in ('d1', 'd2', 'd3')}]
    result = dict(views=copy.deepcopy(views), labels=labels,
        counts={difficulty: dict(severe=1, clean=1, mixed=0) for difficulty in ('d1', 'd2', 'd3')},
        shortfalls=[], reference_times=[0., 1., 2.], protocol=evaluation.REGIONAL_PROTOCOL)
    scene['evaluation']['regional']['measurement'] = attach_measurement(result, project, scene)['measurement']
    return project


def scene_of(project):
    return project['scenes'][0]


def test_measurement_roundtrip_yaml_json_save_as_and_immutable_export(measured_project, tmp_path):
    project = measured_project
    assert measurement_current(project, scene_of(project))
    for name, text in [('edited.yaml', yaml.safe_dump(project)), ('copy.json', json.dumps(project))]:
        path = tmp_path / name
        path.write_text(text)
        loaded = load_project(path)
        assert loaded == project
        assert measurement_current(loaded, scene_of(loaded))
    exported = export_project(project, tmp_path / 'export')
    loaded = load_project(Path(exported['campaign']))
    assert loaded == project
    assert measurement_current(loaded, scene_of(loaded))
    regional = json.loads((tmp_path / 'export/evaluation/room/regional.json').read_text())
    assert regional['settings']['measurement'] == scene_of(project)['evaluation']['regional']['measurement']
    assert regional['status'] == 'pending_reference_preparation'
    assert not list((tmp_path / 'export').rglob('*.png'))
    assert not list((tmp_path / 'export').rglob('*.npy'))


@pytest.mark.parametrize('mutate', [
    lambda p, s: s['difficulty_profiles']['d1']['distractors'][0]['trajectory']['waypoints'][0].__setitem__(0, -6.),
    lambda p, s: s['difficulty_profiles']['d2']['distractors'][0]['trajectory'].__setitem__('speed', .3),
    lambda p, s: s['config']['habitat'].__setitem__('scene_path', 'different.glb'),
    lambda p, s: s['config']['habitat'].__setitem__('width', 8),
    lambda p, s: s['config']['imu'].__setitem__('frequency', 200.),
    lambda p, s: s['start_pose'].__setitem__(0, 1.),
    lambda p, s: s['constraints'].__setitem__('body_radius_m', .2),
    lambda p, s: p.__setitem__('seed', 1),
    lambda p, s: p.__setitem__('trajectory_seed', 1),
    lambda p, s: p.__setitem__('budget_seconds', 3.),
    lambda p, s: s['evaluation']['regional'].__setitem__('seed', 1),
    lambda p, s: s['evaluation']['regional'].__setitem__('reference_interval_s', .5),
    lambda p, s: s['evaluation']['regional'].__setitem__('severe_threshold', .5),
    lambda p, s: s['evaluation']['regional']['views'][0]['position'].__setitem__(0, -2.),
    lambda p, s: s['evaluation']['regional']['views'].reverse(),
])
def test_exact_source_change_preserves_but_invalidates_derived_receipt(measured_project, mutate):
    project = measured_project
    scene = scene_of(project)
    original_receipt = copy.deepcopy(scene['evaluation']['regional']['measurement'])
    mutate(project, scene)
    loaded = validate_project(project)
    assert not measurement_current(loaded, scene_of(loaded))
    assert scene_of(loaded)['evaluation']['regional']['measurement'] == original_receipt


def test_presentation_and_uniform_changes_do_not_invalidate_exposure(measured_project):
    project = measured_project
    scene = scene_of(project)
    project.update(name='new-name', methods=['random'])
    scene.update(label='New label', enabled=False)
    scene['evaluation']['uniform']['points'] = [[10., 1., 0.]]
    assert measurement_current(project, scene)
    # The helper excludes its own receipt to avoid recursive source growth.
    assert 'measurement' not in regional_source(project, scene)['scene']['regional_options']


@pytest.mark.parametrize('mutate,match', [
    (lambda m: m.__setitem__('source_fingerprint', '0' * 64), 'fingerprint'),
    (lambda m: m['labels'][0]['d1'].__setitem__('frac', float('nan')), 'finite'),
    (lambda m: m['labels'][0]['d1'].__setitem__('frac_persistent', .9), 'range'),
    (lambda m: m['labels'][0]['d1'].__setitem__('class', 'clean'), 'class'),
    (lambda m: m['labels'][1]['d1'].__setitem__('certified_clean', False), 'class'),
    (lambda m: m['labels'][1].pop('d3'), 'every dynamic'),
    (lambda m: m['counts']['d1'].__setitem__('clean', 5), 'counts'),
    (lambda m: m['reference_times'].append(1.), 'increase'),
    (lambda m: m['shortfalls'].append(1), 'strings'),
])
def test_invalid_measurement_rejected(measured_project, mutate, match):
    receipt = scene_of(measured_project)['evaluation']['regional']['measurement']
    mutate(receipt)
    with pytest.raises(ValueError, match=match):
        validate_measurement(receipt)


def test_old_projects_compatible_and_camera_objects_cannot_author_class(measured_project):
    scene = scene_of(measured_project)
    scene['evaluation']['regional'].pop('measurement')
    assert validate_project(measured_project) == measured_project
    assert not measurement_current(measured_project, scene)
    scene['evaluation']['regional']['views'][0]['class'] = 'clean'
    with pytest.raises(ValueError, match='cannot be authored'):
        validate_project(measured_project)


@pytest.mark.parametrize('field', ['config', 'constraints', 'difficulty_profiles', 'start_pose', 'regional_options'])
def test_malformed_receipt_source_is_a_validation_error(measured_project, field):
    receipt = scene_of(measured_project)['evaluation']['regional']['measurement']
    receipt['source']['scene'][field] = None
    receipt['source_fingerprint'] = source_fingerprint(receipt['source'])
    with pytest.raises(ValueError, match='source scene'):
        validate_measurement(receipt)


def test_nonempty_labels_require_recorded_probe_times(measured_project):
    receipt = scene_of(measured_project)['evaluation']['regional']['measurement']
    receipt['reference_times'] = []
    with pytest.raises(ValueError, match='reference times'):
        validate_measurement(receipt)


def test_source_fingerprint_survives_actual_browser_number_serialization(measured_project, tmp_path):
    node = shutil.which('node')
    if node is None:
        pytest.skip('Node is required for the real JavaScript serialization regression')
    project = measured_project
    scene = scene_of(project)
    scene['config']['numeric_serialization_probe'] = [1., -0., 1e-5, 1e20, .1, 1e-7]
    old = scene['evaluation']['regional']['measurement']
    old['source'] = regional_source(project, scene)
    old['source_fingerprint'] = source_fingerprint(old['source'])
    result = subprocess.run([node, '-e',
        'let s="";process.stdin.on("data",d=>s+=d);process.stdin.on("end",()=>process.stdout.write(JSON.stringify(JSON.parse(s))));'],
        input=json.dumps(project), text=True, capture_output=True, check=True)
    loaded = json.loads(result.stdout)
    assert measurement_current(loaded, scene_of(loaded))
    validate_project(loaded)
    target = tmp_path / 'browser-save-as.yaml'
    target.write_text(yaml.safe_dump(loaded))
    reopened = load_project(target)
    assert measurement_current(reopened, scene_of(reopened))
    bundle = export_project(reopened, tmp_path / 'browser-export')
    reopened_bundle = load_project(bundle['campaign'])
    assert measurement_current(reopened_bundle, scene_of(reopened_bundle))


class SyntheticSim:
    """Tiny deterministic depth responses, only for simulator boundary contracts."""
    def __init__(self, payload):
        self.payload = payload
        habitat = payload['habitat']
        self.intrinsics = CameraIntrinsics.from_hfov(habitat['width'], habitat['height'], habitat['hfov'])
        self.closed = False

    def render_clean(self, pose):
        return dict(rgb=np.full((4, 4, 3), 70, np.uint8), depth=np.ones((4, 4), np.float32))

    def observe(self, pose, time):
        result = self.render_clean(pose)
        if self.payload['campaign']['difficulty'] != 'd0' and pose.position[0] < 0:
            result['depth'][:3] = .5
        return result

    def close(self):
        self.closed = True


def test_remeasure_uses_exact_edited_views_and_measures_saved_labels_again(measured_project, tmp_path, monkeypatch):
    project, sims = measured_project, []
    scene = scene_of(project)
    # Deliberately replace the stored label with a structurally valid but false
    # receipt. The simulator operation must derive fresh exposure independently.
    receipt = scene['evaluation']['regional']['measurement']
    for profile in ('d1', 'd2', 'd3'):
        receipt['labels'][0][profile].update(frac=0., frac_persistent=0., **{'class': 'clean'})
        receipt['counts'][profile].update(severe=0, clean=2)
    validate_project(project)
    configs = {difficulty: compile_scene(project, scene['id'], difficulty, tmp_path / difficulty)
               for difficulty in ('d0', 'd1', 'd2', 'd3')}
    original = copy.deepcopy(scene['evaluation']['regional']['views'])
    original[0]['yaw'] = scene['evaluation']['regional']['views'][0]['yaw'] = 2 * np.pi
    def factory(payload):
        sim = SyntheticSim(payload)
        sims.append(sim)
        return sim
    monkeypatch.setattr(evaluation.sampling, 'build_candidates',
        lambda *a, **k: pytest.fail('remeasure must not sample replacement cameras'))
    result = evaluation.measure_current_regional(factory, configs, scene, project=project)
    assert result['views'] == original
    assert result['labels'][0]['d1']['class'] == 'severe'
    assert result['labels'][0]['d1']['frac'] == .75
    assert result['labels'][1]['d1']['class'] == 'clean'
    assert result['shortfalls'] == []
    assert all(sim.closed for sim in sims) and len(sims) == 4
    scene['evaluation']['regional']['measurement'] = result['measurement']
    assert measurement_current(project, scene)
    assert not list(tmp_path.rglob('*.png'))
    assert not list(tmp_path.rglob('*.npy'))


def test_sampling_attaches_receipt_to_selected_returned_views(measured_project, tmp_path, monkeypatch):
    project = measured_project
    scene = scene_of(project)
    configs = {difficulty: compile_scene(project, scene['id'], difficulty, tmp_path / difficulty)
               for difficulty in ('d0', 'd1', 'd2', 'd3')}
    sim = SyntheticSim(configs['d0'])
    values = copy.deepcopy(scene['evaluation']['regional']['views'])
    monkeypatch.setattr(evaluation.sampling, 'build_candidates',
        lambda *a, **k: [evaluation._candidate(sim, value) for value in values])
    monkeypatch.setattr(evaluation, '_route_points', lambda configs: [])
    result = evaluation.sample_regional(SyntheticSim, configs, scene, project=project)
    assert result['measurement']['labels'] == result['labels']
    assert result['measurement']['source']['views'] == result['views']
    scene['evaluation']['regional'].update(views=result['views'], measurement=result['measurement'])
    assert measurement_current(project, scene)


def test_empty_sampling_has_persistable_honest_shortfall(measured_project, tmp_path, monkeypatch):
    project = measured_project
    scene = scene_of(project)
    configs = {difficulty: compile_scene(project, scene['id'], difficulty, tmp_path / difficulty)
               for difficulty in ('d0', 'd1', 'd2', 'd3')}
    monkeypatch.setattr(evaluation.sampling, 'build_candidates', lambda *a, **k: [])
    monkeypatch.setattr(evaluation, '_route_points', lambda configs: [])
    # regional_quota_topup_v1 keeps saved views that still qualify; an empty sampling starts from none.
    scene['evaluation']['regional']['views'] = []
    result = evaluation.sample_regional(SyntheticSim, configs, scene, project=project)
    assert result['topup']['drawn'] == evaluation.REGIONAL_TOPUP_CAP and result['candidates_total'] == 0
    scene['evaluation']['regional'].update(views=result['views'], measurement=result['measurement'])
    assert measurement_current(project, scene)
    assert result['shortfalls'] == ['no valid regional candidates']
    assert result['measurement']['counts']['d1'] == dict(severe=0, clean=0, mixed=0)
