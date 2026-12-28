"""Public output ownership, frozen resume and reader compatibility contracts."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from activebench import realtime_campaign as campaign
from activebench.campaign_output import (SCHEMA, campaign_lock, load_resume,
    validate_manifest)
from activebench.configuration import write_json


def plan(root, **kwargs):
    config = dict(seed=0, campaign=dict(scene='room', difficulty='dyn', protocol='cpu'),
                  episode=dict(clock_mode='realtime_wall_v1', max_sim_time=300))
    methods = {name: dict(agent='random', options={}, environment='inline')
               for name in ('random', 'other')}
    return campaign.plan_campaign([('room__dyn__s0', Path('/unused/config.yaml'), config)],
        methods, root, habitat_python='/habitat/python', ros_python='/ros/python',
        sources={'source': 'hash'}, **kwargs)


def test_prepare_owns_one_root_and_no_runtime_or_sensor_copies(tmp_path):
    root = tmp_path/'run'
    roster = plan(root)
    campaign.prepare_campaign(roster, root)
    manifest = validate_manifest(root)
    assert manifest['schema'] == SCHEMA and manifest['denominator'] == 2
    assert manifest['paths']['results_csv'] == 'report/results.csv'
    assert set(p.name for p in root.iterdir()) == {
        'campaign.json', 'manifest.json', 'status.json', 'cells', 'offline', 'report', 'viewer', 'README.md'}
    assert (root/'viewer/open.sh').is_file()
    for cell in manifest['cells']:
        assert not (root/cell['episode']).exists()
        assert (root/cell['status']).is_file()
        assert not Path(cell['offline']).is_absolute()
    before = (root/'manifest.json').read_bytes()
    campaign.prepare_campaign(roster, root)
    assert (root/'manifest.json').read_bytes() == before
    assert list(tmp_path.iterdir()) == [root]


def test_browser_entry_exact_reuse_and_preserves_user_files(tmp_path):
    from activebench.campaign_output import initialize_browser_entry
    root=tmp_path/'run';campaign.prepare_campaign(plan(root),root)
    before={p:p.read_bytes() for p in (root/'README.md',root/'viewer/open.sh')}
    assert set(initialize_browser_entry(root).values())=={'exact_reuse'}
    assert all(p.read_bytes()==data for p,data in before.items())
    (root/'README.md').write_text('User notes')
    assert initialize_browser_entry(root)['README.md']=='preserved_existing'
    assert (root/'README.md').read_text()=='User notes'


def test_readme_spark_after_completion_and_import_notes_only_for_catalogs(tmp_path):
    from activebench.campaign_output import initialize_browser_entry
    root=tmp_path/'run';campaign.prepare_campaign(plan(root),root)
    text=(root/'README.md').read_text()
    assert 'after the campaign has completed' in text and 'RViz' in text
    assert 'during acquisition or after completion' not in text and 'imported catalog' not in text
    imported=tmp_path/'imported';(imported/'viewer').mkdir(parents=True)
    initialize_browser_entry(imported,catalog_only=True)
    assert 'This imported catalog links retained historical cells' in (imported/'README.md').read_text()


def test_generated_opener_foreign_cwd_supplies_actual_package_path(tmp_path):
    import os
    import subprocess
    from activebench import campaign_output
    root=tmp_path/'run with spaces';campaign.prepare_campaign(plan(root),root)
    foreign=tmp_path/'foreign';foreign.mkdir()
    fake=tmp_path/'fake python'
    fake.write_text('#!/bin/sh\nprintf "%s\\n" "$PYTHONPATH" "$@"\n')
    fake.chmod(0o755)
    env=dict(os.environ,ACTIVEBENCH_VIEWER_PYTHON=str(fake))
    env.pop('PYTHONPATH',None)
    result=subprocess.run(['sh',str(root/'viewer/open.sh'),'--port','8123',
                           '--viewer-python',str(fake)],cwd=foreign,env=env,
                          text=True,capture_output=True,check=True)
    assert result.stdout.splitlines()==[
        str(Path(campaign_output.__file__).resolve().parent.parent),
        '-m','activebench','browse',str(root),'--port','8123','--viewer-python',str(fake)]


@pytest.mark.parametrize('change', ['schema', 'identity', 'path', 'duplicate'])
def test_manifest_conflicts_fail_without_replacing_evidence(tmp_path, change):
    roster = plan(tmp_path)
    campaign.prepare_campaign(roster, tmp_path)
    path = tmp_path/'manifest.json'
    value = json.loads(path.read_text())
    if change == 'schema': value['schema'] = 'future_version'
    elif change == 'identity': value['campaign_identity'] = 'other'
    elif change == 'path': value['paths']['report'] = '../outside'
    else: value['cells'].append(value['cells'][0])
    write_json(path, value)
    with pytest.raises(ValueError, match='manifest differs'):
        campaign.prepare_campaign(roster, tmp_path)
    assert json.loads(path.read_text()) == value


@pytest.mark.parametrize('scene,alias', [('room__dyn__s0', '../escape'),
    ('../room__dyn__s0', 'random'), ('room__../dyn__s0', 'random'),
    ('room__dyn__s-1', 'random'), ('room__dyn__s0', 'alias__injected')])
def test_names_cannot_create_paths_outside_cell(tmp_path, scene, alias):
    with pytest.raises(ValueError):
        campaign.plan_campaign([(scene, Path('/unused'), {'episode': {'clock_mode': 'realtime_wall_v1'}})],
            {alias: {'agent': 'random', 'options': {}}}, tmp_path,
            habitat_python='/habitat/python', ros_python='/ros/python', sources={})
    assert list(tmp_path.iterdir()) == []


def test_missing_index_can_be_recovered_but_relocated_commands_cannot_execute(tmp_path):
    root = tmp_path/'run'
    roster = plan(root)
    campaign.prepare_campaign(roster, root)
    (root/'manifest.json').unlink()  # Interrupted after campaign freeze, before index publication.
    campaign.prepare_campaign(load_resume(root), root)
    validate_manifest(root)
    moved = tmp_path/'moved'
    root.rename(moved)
    validate_manifest(moved)  # The index is relative and readable.
    with pytest.raises(ValueError, match='another output root'):
        load_resume(moved)  # Actual commands are frozen absolute paths.


def test_frozen_identity_and_symlink_destinations_are_checked(tmp_path):
    root = tmp_path/'run'; other = tmp_path/'outside'; other.mkdir()
    roster = plan(root); campaign.prepare_campaign(roster, root)
    (root/'viewer/open.sh').unlink()
    (root/'viewer').rmdir(); (root/'viewer').symlink_to(other, target_is_directory=True)
    with pytest.raises(ValueError, match='escapes run'):
        validate_manifest(root)
    (root/'viewer').unlink(); (root/'viewer').mkdir()
    tampered = copy.deepcopy(roster); tampered['cells'][0]['command'][0] = '/other/python'
    write_json(root/'campaign.json', tampered)
    with pytest.raises(ValueError, match='identity is invalid'):
        load_resume(root)


def test_legacy_plans_are_not_silently_migrated(tmp_path):
    roster = plan(tmp_path, output_layout=None)
    campaign.prepare_campaign(roster, tmp_path)
    assert not (tmp_path/'manifest.json').exists()
    assert not (tmp_path/'report').exists()
    assert not (tmp_path/'README.md').exists()
    assert not (tmp_path/'viewer/open.sh').exists()
    assert load_resume(tmp_path) == roster


def test_imported_catalog_cannot_be_resumed_as_an_experiment(tmp_path):
    roster = plan(tmp_path); roster['catalog_only'] = True
    campaign.prepare_campaign(roster, tmp_path)
    with pytest.raises(ValueError, match='catalog is read-only'):
        load_resume(tmp_path)
    for execute in (campaign.execute_campaign, campaign.execute_offline):
        with pytest.raises(ValueError, match='catalog is read-only'):
            execute(roster, tmp_path, gpu_check=lambda: pytest.fail('GPU reached'))


@pytest.mark.parametrize('field', ['offline_recipe', 'track', 'denominator', 'output_layout'])
def test_resume_rejects_top_level_changes_under_original_cell_identity(tmp_path, field):
    roster = plan(tmp_path); campaign.prepare_campaign(roster, tmp_path)
    altered = copy.deepcopy(roster)
    if field == 'offline_recipe': altered[field]['iterations'] = 123
    elif field == 'track': altered[field] = 'other'
    elif field == 'denominator': altered[field] = 1
    else: altered[field] = None
    write_json(tmp_path/'campaign.json', altered)
    with pytest.raises(ValueError): load_resume(tmp_path)
    # Even interrupted initialization without a manifest retains recipe guards.
    (tmp_path/'manifest.json').unlink()
    if field != 'output_layout':
        with pytest.raises(ValueError): load_resume(tmp_path)


@pytest.mark.parametrize('state', ['running', 'not_requested'])
def test_offline_unresolved_output_refused_without_state_mutation(tmp_path, state):
    roster = plan(tmp_path, offline_backend='gsplat', assets_dir=tmp_path/'references', asset_record={})
    campaign.prepare_campaign(roster, tmp_path)
    cell = roster['cells'][0]; status_path = tmp_path/'cells'/cell['key']/'status.json'
    status = json.loads(status_path.read_text()); status['offline_reconstruction'] = state
    write_json(status_path, status)
    if state != 'running':
        (tmp_path/'offline'/cell['scene_cell']/cell['alias']).mkdir(parents=True)
    before = status_path.read_bytes()
    with pytest.raises(ValueError, match='offline stage already started'):
        campaign.execute_offline(roster, tmp_path, stages=object(),
            source_check=lambda: pytest.fail('source check reached'),
            gpu_check=lambda: pytest.fail('GPU check reached'))
    assert status_path.read_bytes() == before


def test_public_resume_keeps_failed_denominator_and_launches_each_cell_once(tmp_path, monkeypatch):
    roster = plan(tmp_path)
    campaign.prepare_campaign(roster, tmp_path)
    calls = []
    def launch(command, check):
        calls.append(command)
        episode = Path(command[command.index('--out')+1]); episode.mkdir()
        failure = 'measured fixture failure' if len(calls) == 1 else None
        write_json(episode/'manifest.json', dict(failure=failure,
            clock={'mode': 'realtime_wall_v1'}, runtime={'cleanup': dict(
                reaped=True, threads_stopped=True, remaining_owned_pids=[])}))
        return SimpleNamespace(returncode=1 if failure else 0)
    execute = campaign.execute_campaign
    monkeypatch.setattr(campaign, 'source_identity', lambda: {'source': 'hash'})
    monkeypatch.setattr(campaign, 'execute_campaign', lambda p, r: execute(
        p, r, run=launch, source_check=lambda: {'source': 'hash'}, gpu_check=lambda: []))
    # A resumed plan needs no surviving original config directory or source YAML.
    args = ['--resume', '--out-dir', str(tmp_path), '--execute']
    assert campaign.main(args) == 1
    assert campaign.main(args) == 1
    assert len(calls) == 2
    report = json.loads((tmp_path/'report/results.json').read_text())
    assert report['denominator'] == 2 and report['acquisition_counts'] == {'completed': 1, 'failed': 1}
    status = json.loads((tmp_path/'status.json').read_text())
    assert status['acquisition_finished'] and not status['all_acquisitions_qualified']
    assert status['qualified_acquisitions'] == 1 and status['report_available']
    assert not any(p.name.endswith('02') for p in tmp_path.iterdir())


def test_resume_rejects_recipe_flags_source_drift_and_running_output(tmp_path, monkeypatch):
    roster = plan(tmp_path); campaign.prepare_campaign(roster, tmp_path)
    args = ['--resume', '--out-dir', str(tmp_path)]
    with pytest.raises(SystemExit): campaign.main(args+['--budget-seconds', '10'])
    monkeypatch.setattr(campaign, 'source_identity', lambda: {'source': 'changed'})
    with pytest.raises(SystemExit): campaign.main(args+['--execute'])
    assert json.loads((tmp_path/'status.json').read_text())['acquisition_counts'] == {'planned': 2}
    cell = tmp_path/'cells'/roster['cells'][0]['key']
    (cell/'episode').mkdir()
    with pytest.raises(ValueError, match='already started'):
        campaign.execute_campaign(roster, tmp_path, source_check=lambda: {'source': 'hash'}, gpu_check=lambda: [])


def test_output_owner_lock_refuses_second_owner_and_releases(tmp_path):
    with campaign_lock(tmp_path):
        with pytest.raises(ValueError, match='another process owns'):
            with campaign_lock(tmp_path):
                pytest.fail('second owner acquired the output')
    with campaign_lock(tmp_path):
        pass


def test_viewer_reads_new_root_and_rejects_modified_layout(tmp_path):
    from activebench.replay import RunIndex
    from activebench.web_live import discover_live_rounds, live_catalog
    roster = plan(tmp_path); campaign.prepare_campaign(roster, tmp_path)
    index = RunIndex.scan([tmp_path])
    assert index.episode_dir('room', 'dyn', 's0', 'random') == tmp_path/'cells/room__dyn__s0__random/episode'
    catalog = live_catalog(discover_live_rounds([tmp_path]))
    assert catalog['outcomes']['total'] == 2 and len(catalog['unavailable']) == 2
    path = tmp_path/'manifest.json'; value = json.loads(path.read_text()); value['paths']['cells'] = '../other'
    write_json(path, value)
    with pytest.raises(ValueError, match='manifest differs'):
        RunIndex.scan([tmp_path])


def test_public_viewer_cache_defaults_inside_run_without_new_siblings(tmp_path):
    from scripts.export_web_demo import default_live_cache_dir
    roster = plan(tmp_path); campaign.prepare_campaign(roster, tmp_path)
    assert default_live_cache_dir([tmp_path], None) == tmp_path/'viewer'
