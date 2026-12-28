"""Browser labels obey the portable backend measurement provenance contract."""
import base64
import copy
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from campaign_editor.backends.activebench.measurements import attach_measurement, measurement_current, regional_source


def fixture_project():
    scene = dict(id='room', config={'habitat': {'scene_path': '/tmp/room.glb', 'width': 640, 'height': 480, 'hfov': 75}},
        start_pose=[0., 1.4, 0., 0., 0.], constraints={'body_radius_m': .15},
        difficulty_profiles={difficulty: dict(humans=[], distractors=[dict(name='box',
            trajectory=dict(type='waypoint_patrol', waypoints=[[0, 0, 0], [1, 0, 0]], speed=.5))]
            if difficulty != 'd0' else []) for difficulty in ('d0', 'd1', 'd2', 'd3')},
        evaluation=dict(uniform=dict(points=[[0, 1, 0]]), regional=dict(
            views=[dict(position=[0., 1., -2.], yaw=0., pitch=0., stratum='level')],
            seed=7, severe_threshold=.4, reference_interval_s=1., clearance_dt_s=.1,
            clean_margin_m=.25, candidate_count=3, severe_count=1, clean_count=1)))
    project = dict(name='test', seed=0, trajectory_seed=4, budget_seconds=2., methods=['raum'], scenes=[scene])
    result = dict(views=copy.deepcopy(scene['evaluation']['regional']['views']), labels=[dict(
        d1=dict(frac=0., frac_persistent=0., certified_clean=True, **{'class': 'clean'}),
        d2=dict(frac=.2, frac_persistent=0., certified_clean=False, **{'class': 'mixed'}),
        d3=dict(frac=.6, frac_persistent=.3, certified_clean=False, **{'class': 'severe'}))],
        counts=dict(d1=dict(severe=0, clean=1, mixed=0), d2=dict(severe=0, clean=0, mixed=1),
                    d3=dict(severe=1, clean=0, mixed=0)), shortfalls=[], reference_times=[0., 1., 2.])
    scene['evaluation']['regional']['measurement'] = attach_measurement(result, project, scene)['measurement']
    return project


def browser(project):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node is required for browser evaluation contracts')
    path = Path(__file__).resolve().parents[2] / 'src/campaign_editor/static/evaluation.js'
    module = 'data:text/javascript;base64,' + base64.b64encode(path.read_bytes()).decode()
    script = '''
      import fs from 'node:fs';
      const m = await import(process.argv[1]);
      const project = JSON.parse(fs.readFileSync(0, 'utf8')), scene = project.scenes[0];
      process.stdout.write(JSON.stringify({source: m.regionalSource(project, scene),
        status: m.regionalStatus(project, scene),
        profiles: Object.fromEntries(['d0','d1','d2','d3'].map(d => [d, {
          view:m.regionalViewInfo(project,scene,0,d),counts:m.regionalCounts(project,scene,d)}]))}));
    '''
    result = subprocess.run([node, '--input-type=module', '-e', script, module], input=json.dumps(project),
        text=True, capture_output=True, check=True, timeout=15)
    return json.loads(result.stdout)


def test_native_receipt_source_and_profile_classes_match_browser():
    project = fixture_project()
    result = browser(project)
    assert result['source'] == regional_source(project, project['scenes'][0])
    assert result['status']['current'] is True
    assert result['profiles']['d0']['view']['label'] == 'Static'
    assert result['profiles']['d0']['view']['kind'] == 'other'
    assert result['profiles']['d1']['view']['kind'] == 'clean'
    assert result['profiles']['d2']['view']['kind'] == 'other'
    assert result['profiles']['d3']['view']['kind'] == 'severe'
    assert result['profiles']['d3']['view']['metric']['frac'] == .6
    assert result['profiles']['d3']['counts'] == dict(severe=1, clean=0, other=0)


@pytest.mark.parametrize('change', [
    'seed', 'trajectory_seed', 'budget', 'camera', 'calibration', 'path', 'speed',
    'start', 'embodiment', 'threshold', 'interval', 'clearance', 'quota', 'sampling_seed',
])
def test_relevant_edit_cannot_keep_measured_colors(change):
    project = fixture_project()
    scene = project['scenes'][0]
    regional = scene['evaluation']['regional']
    if change in ('seed', 'trajectory_seed'):
        project[change] += 1
    elif change == 'budget':
        project['budget_seconds'] += 1
    elif change == 'camera':
        regional['views'][0]['yaw'] = .1
    elif change == 'calibration':
        scene['config']['habitat']['hfov'] += 1
    elif change == 'path':
        scene['difficulty_profiles']['d2']['distractors'][0]['trajectory']['waypoints'][0][0] += .1
    elif change == 'speed':
        scene['difficulty_profiles']['d3']['distractors'][0]['trajectory']['speed'] += .1
    elif change == 'start':
        scene['start_pose'][0] += 1
    elif change == 'embodiment':
        scene['constraints']['body_radius_m'] += .1
    else:
        key = dict(threshold='severe_threshold', interval='reference_interval_s', clearance='clean_margin_m',
                   quota='severe_count', sampling_seed='seed')[change]
        regional[key] += 1
    assert not measurement_current(project, scene)
    result = browser(project)
    assert result['status']['current'] is False
    assert result['status']['reason'] == 'stale'
    assert all(result['profiles'][difficulty]['view']['kind'] == 'other' for difficulty in ('d1', 'd2', 'd3'))
    assert result['profiles']['d3']['view']['metric']['frac'] == .6  # Earlier evidence stays available.


def test_unrelated_presentation_and_uniform_edits_preserve_measurement():
    project = fixture_project()
    project.update(name='another name', methods=['activegs'])
    project['scenes'][0]['evaluation']['uniform']['points'][0][0] = 10
    assert measurement_current(project, project['scenes'][0])
    assert browser(project)['status']['current'] is True


def test_authored_cameras_have_no_clean_claim_without_receipt():
    project = fixture_project()
    del project['scenes'][0]['evaluation']['regional']['measurement']
    result = browser(project)
    assert result['status']['reason'] == 'not-generated'
    assert result['profiles']['d1']['view']['kind'] == 'other'
    assert result['profiles']['d1']['view']['label'] == 'Unmeasured'
