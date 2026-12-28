"""File-open contracts preserve editable state and immutable export ownership."""
import copy
import json
from pathlib import Path

import pytest
import yaml

from campaign_editor.backends.activebench.backend import ActiveBenchBackend
from campaign_editor.backends.activebench.document import (
    export_project, import_project, load_project, new_project, validate_save_path,
)


@pytest.fixture
def project(tmp_path):
    stage = tmp_path / 'room.glb'
    stage.write_bytes(b'CPU fixture; never rendered')
    payload = dict(habitat=dict(scene_path=str(stage)), start_pose=[1., 2., 3., .4, -.2],
        episode=dict(clock_mode='realtime_wall_v1', max_sim_time=4., capture_cost=0.),
        campaign=dict(scene='room', difficulty='dyn'),
        distractors=[dict(name='chair', object_template='chair', trajectory=dict(
            type='waypoint_patrol', waypoints=[[0, 0, 0], [1, 0, 0]], speed=.2))])
    result = new_project([payload], name='original-project')
    result['methods'] = ['random', 'raum', 'r3con-pano']
    scene = result['scenes'][0]
    for i, difficulty in enumerate(('d1', 'd2', 'd3'), start=1):
        scene['difficulty_profiles'][difficulty]['distractors'][0]['trajectory']['speed'] = .2 * i
    scene['evaluation']['uniform']['points'] = [[1., 2., 3.], [4., 5., 6.]]
    scene['evaluation']['regional']['views'] = [dict(position=[7., 8., 9.], yaw=.5, pitch=-.3, stratum='edited')]
    scene['constraints']['max_yaw_rate_deg_s'] = 27.
    return result


@pytest.mark.parametrize('suffix', ['.yaml', '.yml', '.json'])
def test_native_project_roundtrip_preserves_exact_state(project, tmp_path, suffix):
    path = tmp_path / ('saved' + suffix)
    content = json.dumps(project) if suffix == '.json' else yaml.safe_dump(project)
    path.write_text(content)
    imported = import_project(path)
    assert imported == dict(project=project, path=str(path.resolve()), source_path=str(path),
                            writable=True, format='editor_project')
    assert load_project(path) == project
    assert path.read_text() == content
    assert ActiveBenchBackend().import_project(path) == imported


def test_native_project_directory_and_ambiguous_choices(project, tmp_path):
    folder = tmp_path / 'draft'
    folder.mkdir()
    (folder / 'project.json').write_text(json.dumps(project))
    assert import_project(folder)['project'] == project
    (folder / 'project.yaml').write_text(yaml.safe_dump(project))
    with pytest.raises(ValueError, match='multiple project files'):
        import_project(folder)


@pytest.mark.parametrize('selection', ['.', 'campaign.yaml', 'provenance/project.yaml', 'compiled'])
def test_export_import_recovers_complete_original_project_read_only(project, tmp_path, selection):
    root = tmp_path / 'export'
    export_project(project, root)
    path = next((root / 'configs').glob('*.yaml')) if selection == 'compiled' else root / selection
    before = {str(p): p.read_bytes() for p in root.rglob('*') if p.is_file()}
    imported = import_project(path)
    assert imported == dict(project=project, path=str(root / 'provenance' / 'project.yaml'),
                            source_path=str(path.absolute()), writable=False, format='campaign_bundle')
    assert load_project(path) == project
    assert {str(p): p.read_bytes() for p in root.rglob('*') if p.is_file()} == before


def test_symlink_to_frozen_project_keeps_export_ownership(project, tmp_path):
    root = tmp_path / 'export'
    export_project(project, root)
    link = tmp_path / 'aliased.yaml'
    link.symlink_to(root / 'provenance' / 'project.yaml')
    imported = import_project(link)
    assert not imported['writable']
    assert imported['source_path'] == str(link)
    assert imported['path'] == str(root / 'provenance' / 'project.yaml')


@pytest.mark.parametrize('target', ['project', 'campaign', 'manifest', 'escape'])
def test_corrupted_or_incomplete_bundle_is_never_writable(project, tmp_path, target):
    root = tmp_path / 'export'
    export_project(project, root)
    if target in ('project', 'campaign'):
        file = root / ('provenance/project.yaml' if target == 'project' else 'campaign.yaml')
        file.write_text(file.read_text() + '\nextra: changed\n')
    elif target == 'manifest':
        (root / 'provenance' / 'manifest.json').unlink()
    else:
        file = root / 'campaign.yaml'
        value = yaml.safe_load(file.read_text())
        value['project'] = '../../outside.yaml'
        file.write_text(yaml.safe_dump(value))
    with pytest.raises((ValueError, FileNotFoundError)):
        import_project(root / 'provenance' / 'project.yaml')


def test_episode_import_resolves_asset_files_but_preserves_template_handles(project, tmp_path):
    payload = copy.deepcopy(project['scenes'][0]['config'])
    payload['habitat'].update(scene_path='room.glb', physics_config_file='physics.json')
    payload['distractors'][0]['object_template'] = 'objects/chair.object_config.json'
    payload['distractors'].append(dict(name='handle', object_template='chair', trajectory=dict(
        type='waypoint_patrol', waypoints=[[0, 0, 0], [1, 0, 0]], speed=.1)))
    payload['humans'] = [dict(name='walker', asset='person.urdf', motion='walk.pkl',
        trajectory=dict(type='recorded_crowd', path='tracks.npz', index=0))]
    path = tmp_path / 'episode.yaml'
    path.write_text(yaml.safe_dump(payload))
    content = path.read_bytes()
    imported = import_project(path)
    config = imported['project']['scenes'][0]['config']
    assert imported['writable'] is False and imported['format'] == 'episode_config'
    assert config['habitat']['scene_path'] == str(tmp_path / 'room.glb')
    assert config['habitat']['physics_config_file'] == str(tmp_path / 'physics.json')
    assert config['distractors'][0]['object_template'] == str(tmp_path / 'objects/chair.object_config.json')
    assert config['distractors'][1]['object_template'] == 'chair'
    assert config['humans'][0]['asset'] == str(tmp_path / 'person.urdf')
    assert config['humans'][0]['motion'] == str(tmp_path / 'walk.pkl')
    assert config['humans'][0]['trajectory']['path'] == str(tmp_path / 'tracks.npz')
    assert path.read_bytes() == content


def test_episode_dataset_handle_stays_a_handle(tmp_path):
    path = tmp_path / 'episode.json'
    path.write_text(json.dumps(dict(habitat=dict(scene_path='apt_0', scene_dataset_config_file='dataset.json'))))
    habitat = import_project(path)['project']['scenes'][0]['config']['habitat']
    assert habitat == dict(scene_path='apt_0', scene_dataset_config_file=str(tmp_path / 'dataset.json'))


@pytest.mark.parametrize('payload', [[], None, {'foo': 1}, {'habitat': {}},
    {'schema': 'future_campaign'}, {'schema': 'activebench_editor_campaign_v1'}])
def test_unsupported_or_incomplete_configuration_rejected(tmp_path, payload):
    path = tmp_path / 'invalid.yaml'
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError):
        import_project(path)


def test_invalid_yaml_has_actionable_import_failure(tmp_path):
    path = tmp_path / 'invalid.yaml'
    path.write_text('project: [unterminated')
    with pytest.raises(ValueError, match='invalid YAML/JSON'):
        import_project(path)


def test_empty_catalog_can_be_initialized_but_not_opened_as_an_editable_document(tmp_path):
    project = new_project([])
    assert project['scenes'] == []
    path = tmp_path / 'empty.yaml'
    path.write_text(yaml.safe_dump(project))
    with pytest.raises(ValueError, match='contains no scenes'):
        import_project(path)


def test_save_destinations_cannot_mutate_any_part_of_frozen_bundle(project, tmp_path):
    root = tmp_path / 'export'
    export_project(project, root)
    before = {str(p): p.read_bytes() for p in root.rglob('*') if p.is_file()}
    for destination in (root / 'new.yaml', root / 'provenance' / 'project.yaml',
                        root / 'not-created' / 'nested' / 'new.json'):
        with pytest.raises(ValueError, match='outside the immutable campaign bundle'):
            ActiveBenchBackend().validate_save_path(destination)
    alias = tmp_path / 'alias'
    alias.symlink_to(root, target_is_directory=True)
    with pytest.raises(ValueError, match='outside the immutable campaign bundle'):
        validate_save_path(alias / 'copy.yaml')
    validate_save_path(tmp_path / 'editable-copy.yaml')
    assert {str(p): p.read_bytes() for p in root.rglob('*') if p.is_file()} == before
