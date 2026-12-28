"""2026-11-06 platform defaults and portable episode paths; CPU only, no simulator."""
import copy
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from activebench.episode import EpisodeSpec
from activebench.realtime_protocol import RealtimeConfig

ASYNC_SENSOR = 'causal_required_async_sensor_v1'


def test_code_defaults_are_the_qualified_async_writer_and_long_grace():
    default = RealtimeConfig()
    assert default.capture_persistence_policy == ASYNC_SENSOR
    assert (default.sensor_writer_max_jobs, default.sensor_writer_io_workers) == (32, 16)
    assert default.cleanup_grace_s == 60.
    # Unchanged protocol choices stay at their historical defaults.
    assert (default.evaluator_writer_max_jobs, default.evaluator_writer_io_workers) == (16, 1)
    assert default.anchor_motion_policy == 'stationary' and default.pose_source_age_policy == 'bounded_v1'
    assert (default.max_source_age_s, default.action_ttl_s, default.max_rgb_queue) == (2., 2., 1200)
    assert RealtimeConfig.from_dict(asdict(default)) == default


@pytest.mark.parametrize('policy', ['inline_v1', 'causal_required_async_eval_v1'])
def test_historical_policies_stay_selectable_with_their_single_worker(policy):
    config = RealtimeConfig.from_dict({'capture_persistence_policy': policy})
    assert config.sensor_writer_io_workers == 1
    assert RealtimeConfig.from_dict(asdict(config)) == config
    with pytest.raises(ValueError, match='requires causal_required_async_sensor_v1'):
        RealtimeConfig(capture_persistence_policy=policy, sensor_writer_io_workers=16)


def test_omitted_worker_count_follows_policy_and_job_budget_but_explicit_values_stay_strict():
    assert RealtimeConfig(sensor_writer_max_jobs=8).sensor_writer_io_workers == 8
    assert RealtimeConfig(sensor_writer_io_workers=1).sensor_writer_io_workers == 1
    old = dict(capture_persistence_policy=ASYNC_SENSOR, sensor_writer_max_jobs=16, sensor_writer_io_workers=1)
    assert asdict(RealtimeConfig(**old))['sensor_writer_io_workers'] == 1
    for value in (None, 0, 17, True, 2.):
        with pytest.raises(ValueError, match='sensor_writer_io_workers'):
            RealtimeConfig(sensor_writer_io_workers=value)
    with pytest.raises(ValueError, match='sensor_writer_max_jobs'):
        RealtimeConfig(sensor_writer_max_jobs=33)


def episode_payload(proxy, scene):
    return {'habitat': {'scene_path': scene}, 'motion': {'speed': .5, 'body_radius_m': .15},
            'episode': {'clock_mode': 'realtime_wall_v1', 'max_sim_time': 300., 'collision': 'swept3d_v1',
                        'collision_config': {'proxy_path': proxy, 'proxy_sha256': 'a' * 64,
                                             'body_radius_m': .15, 'contact_margin_m': .005},
                        'collision_response': 'reject_whole_action_v1'},
            'campaign': {'protocol': 'activebench-editor-ros-v1', 'scene': 'apartment_1', 'difficulty': 'd0'}}


def test_episode_dict_and_yaml_expand_portable_paths_without_mutating_payload(tmp_path, monkeypatch):
    monkeypatch.setenv('ACTIVEBENCH_DATA', str(tmp_path / 'data'))
    monkeypatch.setenv('ACTIVEBENCH_ROOT', str(tmp_path / 'repo'))
    payload = episode_payload('${ACTIVEBENCH_ROOT}/scenes/apartment_1/collision/proxy.npz',
                              '${ACTIVEBENCH_DATA}/scenes/apartment_1.glb')
    before = copy.deepcopy(payload)
    spec = EpisodeSpec.from_dict(payload)
    assert payload == before
    assert spec.collision_config['proxy_path'] == str(tmp_path / 'repo/scenes/apartment_1/collision/proxy.npz')
    assert spec.scene.habitat.scene_path == str(tmp_path / 'data/scenes/apartment_1.glb')
    path = tmp_path / 'episode.yaml'
    path.write_text(yaml.safe_dump(payload))
    assert EpisodeSpec.from_yaml(path).collision_config == spec.collision_config
    from activebench.configuration import cell_identity
    assert cell_identity(payload) == ('apartment_1', 'd0', 0)


def test_unresolved_variable_is_an_error_not_an_empty_or_relative_path(monkeypatch):
    monkeypatch.delenv('ACTIVEBENCH_UNSET_FOR_TEST', raising=False)
    payload = episode_payload('${ACTIVEBENCH_UNSET_FOR_TEST}/proxy.npz', '/tmp/scene.glb')
    with pytest.raises(ValueError, match='unresolved environment variable'):
        EpisodeSpec.from_dict(payload)


def test_campaign_selection_freezes_expanded_paths(tmp_path, monkeypatch):
    from activebench.campaign import select_configs
    monkeypatch.setenv('ACTIVEBENCH_DATA', str(tmp_path / 'data'))
    folder = tmp_path / 'episodes'; folder.mkdir()
    (folder / 'apartment_1__d0__s0.yaml').write_text(yaml.safe_dump(
        episode_payload('${ACTIVEBENCH_DATA}/proxy.npz', '${ACTIVEBENCH_DATA}/scene.glb')))
    [(_, _, payload)] = select_configs(folder)
    assert payload['episode']['collision_config']['proxy_path'] == str(tmp_path / 'data/proxy.npz')
    assert payload['habitat']['scene_path'] == str(tmp_path / 'data/scene.glb')


def test_relocated_asset_path_still_maps_archived_simulator_roots(tmp_path, monkeypatch):
    from activebench.runtime import relocated_asset_path
    monkeypatch.setenv('HABITAT_SIM_ROOT', str(tmp_path / 'sim'))
    monkeypatch.setenv('HABITAT_GS_ROOT', str(tmp_path / 'gs'))
    assert relocated_asset_path('/home/old/Projects/habitat-sim/data/a.glb') == tmp_path / 'sim/data/a.glb'
    assert relocated_asset_path('/home/old/Projects/habitat-gs/data/b.ply') == tmp_path / 'gs/data/b.ply'
    assert relocated_asset_path('/elsewhere/c.glb') == Path('/elsewhere/c.glb')


def test_editor_starter_states_the_new_runtime_defaults_and_requires_a_proxy():
    pytest.importorskip('campaign_editor')
    from campaign_editor.backends.activebench.catalog import _starter
    from campaign_editor.backends.activebench.document import collision_requirements
    starter = _starter(dict(scene_path='/tmp/discovered.glb', name='discovered', dataset='fixture'))
    runtime = starter['episode']['realtime']
    assert {k: runtime[k] for k in ('capture_persistence_policy', 'sensor_writer_max_jobs',
                                     'sensor_writer_io_workers', 'cleanup_grace_s')} == dict(
        capture_persistence_policy=ASYNC_SENSOR, sensor_writer_max_jobs=32, sensor_writer_io_workers=16,
        cleanup_grace_s=60.)
    RealtimeConfig.from_dict(runtime)
    # No proxy exists for a newly discovered scene: the editor asks for one.
    assert starter['episode']['collision'] == 'none'
    assert collision_requirements(starter, {})['requires_prepare_collision'] is True


def test_packaged_proxy_binds_to_relocated_simulator_root_by_content(tmp_path, monkeypatch):
    from activebench.configuration import input_file_hashes
    from activebench.realtime_runner import proxy_scene_binding
    root = tmp_path / 'cluster/habitat-sim'
    scene = root / 'data/scene_datasets/room/room.glb'
    scene.parent.mkdir(parents=True)
    scene.write_bytes(b'mesh'); scene.with_suffix('.navmesh').write_bytes(b'nav')
    files = input_file_hashes({'habitat': {'scene_path': str(scene)}})
    archived = '/home/author/Projects/habitat-sim/data/scene_datasets/room/room'
    source = dict(scene_path=archived + '.glb', scene_files={archived + '.glb': files[str(scene.resolve())],
                  archived + '.navmesh': files[str(scene.with_suffix('.navmesh').resolve())]})
    exact = dict(scene_path=str(scene.resolve()), scene_files=files)
    assert proxy_scene_binding(exact, files, str(scene)) == 'exact_path_v1'
    monkeypatch.setenv('HABITAT_SIM_ROOT', str(root))
    assert proxy_scene_binding(source, files, str(scene)) == 'relocated_root_v1'
    # Content still binds: a changed file, a missing file or another scene is refused.
    changed = copy.deepcopy(source); changed['scene_files'][archived + '.navmesh'] = 'b' * 64
    with pytest.raises(ValueError, match='static asset identities differ'):
        proxy_scene_binding(changed, files, str(scene))
    partial = copy.deepcopy(source); del partial['scene_files'][archived + '.navmesh']
    with pytest.raises(ValueError, match='static asset identities differ'):
        proxy_scene_binding(partial, files, str(scene))
    other = dict(source, scene_path=archived + '-other.glb')
    with pytest.raises(ValueError, match='different scene'):
        proxy_scene_binding(other, files, str(scene))
    monkeypatch.setenv('HABITAT_SIM_ROOT', str(tmp_path / 'elsewhere'))
    with pytest.raises(ValueError, match='static asset identities differ'):
        proxy_scene_binding(source, files, str(scene))
