"""ActiveGAMER adapter v2 contracts: released per-dataset configuration, otherwise v1 (CPU)."""
import ast
import copy
from pathlib import Path
import re
import sys

import numpy as np
import pytest
import yaml

from activebench import registry
from activebench.adapters.activegamer import ActiveGAMERAgent
from activebench.adapters.activegamer_adapter_v2 import (CONFIG_FAMILIES, PROTOCOL, RESOLVE_PER_SCENE,
                                                         ActiveGAMERAdapterV2, released_config_family,
                                                         resolve_cell_options)
from activebench.embodiment_receivers import configure_receiver, validate_receipt
from activebench.realtime_campaign import plan_campaign
from activebench.runtime import external_repo

ROOT = Path(__file__).resolve().parents[2]
VARIANT = 'activegamer-adapter-v2'


def campaign_scenes():
    config = yaml.safe_load((ROOT / 'configs/campaign/default.yaml').read_text())
    return {scene['id']: scene['config']['habitat'] for scene in config['scenes']}


def test_campaign_scenes_resolve_to_their_released_family():
    families = {name: released_config_family(habitat) for name, habitat in campaign_scenes().items()}
    assert families == {'apartment_1': 'replica_office0', 'mp3d_17DRP5sb8fy': 'mp3d',
                        'interior_0007': 'replica_office0', 'interior_0044': 'replica_office0'}


def test_cell_resolution_only_touches_the_v2_sentinel():
    mp3d = campaign_scenes()['mp3d_17DRP5sb8fy']
    options = {'config_family': RESOLVE_PER_SCENE, 'config_overrides': {'a': 1}}
    assert resolve_cell_options(VARIANT, options, mp3d) == {'config_family': 'mp3d', 'config_overrides': {'a': 1}}
    assert options['config_family'] == RESOLVE_PER_SCENE
    assert resolve_cell_options('activegamer', options, mp3d) == options
    assert resolve_cell_options(VARIANT, {'config_family': 'replica_office0'}, mp3d) == {'config_family': 'replica_office0'}


def released_value(text, key):
    match = re.search(r'^\s*%s\s*=\s*([^,#\n]+)' % key, text, re.M)
    return match.group(1).strip() if match else None


def test_released_files_exist_and_differ_as_declared():
    repo = Path(external_repo('ActiveGAMER'))
    if not (repo / CONFIG_FAMILIES['mp3d'][0]).is_file():
        pytest.skip('ActiveGAMER checkout absent')
    for main, room in CONFIG_FAMILIES.values():
        assert (repo / main).is_file() and (repo / room).is_file()
    replica = (repo / CONFIG_FAMILIES['replica_office0'][0]).read_text()
    mp3d = (repo / CONFIG_FAMILIES['mp3d'][0]).read_text()
    assert {key: (released_value(replica, key), released_value(mp3d, key)) for key in
            ('num_iter', 'surface_dist_thre', 'find_free_indices_bs', 'dataset', 'use_traj_pose')} == {
        'num_iter': ('2000', '5000'), 'surface_dist_thre': ('0.5', '0.3'), 'find_free_indices_bs': (None, '1000'),
        'dataset': ('"Replica"', '"MP3D"'), 'use_traj_pose': ('True', 'False')}
    # Stage z-levels equal for both families; 17DRP5sb8fy is 2.8 m high (the [20, 50] group of the release).
    assert '[20, 50]' in replica and '[20, 50]' in mp3d


def initialize_ast(path, cls):
    tree = ast.parse((ROOT / path).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    return next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == '_initialize')


def test_initialize_equals_v1_except_the_configuration_paths_and_record():
    v1 = initialize_ast('src/activebench/adapters/activegamer.py', 'ActiveGAMERAgent')
    v2 = initialize_ast('src/activebench/adapters/activegamer_adapter_v2.py', 'ActiveGAMERAdapterV2')
    main, room = CONFIG_FAMILIES['replica_office0']

    class ToV1(ast.NodeTransformer):
        def visit_Assign(self, node):
            if isinstance(node.targets[0], ast.Tuple) and [e.id for e in node.targets[0].elts] == ['main_config', 'room_config']:
                return None
            if ast.unparse(node) == 'skipped_evaluations = self._skipped_evaluations = []':
                return None
            return self.generic_visit(node)

        def visit_FunctionDef(self, node):
            # The only added method: the skipped released offline evaluation hook.
            if node.name == 'print_and_save_result':
                return None
            return self.generic_visit(node)

        def visit_Name(self, node):
            if node.id in ('main_config', 'room_config'):
                return ast.copy_location(ast.Constant(main if node.id == 'main_config' else room), node)
            if node.id == 'PROTOCOL':
                return ast.copy_location(ast.Constant('published_loop_v1'), node)
            return node

        def visit_Dict(self, node):
            self.generic_visit(node)
            keep = [(k, v) for k, v in zip(node.keys, node.values)
                    if not (isinstance(k, ast.Constant) and k.value in ('config_family', 'config_files'))]
            node.keys, node.values = [k for k, _ in keep], [v for _, v in keep]
            return node

    normalized = ToV1().visit(copy.deepcopy(v2))
    assert ast.dump(normalized, include_attributes=False) == ast.dump(v1, include_attributes=False)


def test_info_factory_and_family_validation(monkeypatch):
    monkeypatch.setattr(sys, 'path', list(sys.path))
    agent = ActiveGAMERAdapterV2(scene_bbox=np.zeros((2, 3)), config_family='mp3d')
    old = ActiveGAMERAgent(scene_bbox=np.zeros((2, 3))).info()
    info = agent.info()
    assert info.protocol == PROTOCOL and info.name == old.name == 'activegamer'
    assert (info.pose_access, info.required_priors, info.required_services) == (
        old.pose_access, old.required_priors, old.required_services)
    with pytest.raises(ValueError, match='config_family'):
        ActiveGAMERAdapterV2(scene_bbox=np.zeros((2, 3)), config_family='hm3d')
    factory = registry._REGISTRY[VARIANT]['factory']
    built = factory({'scene_bbox': [[0, 0, 0], [1, 1, 1]], 'config_family': 'mp3d', 'start_pose': [0] * 5,
                     'surface_samples_path': '/unused.npz', 'config_overrides': {'x': 1}})
    assert isinstance(built, ActiveGAMERAdapterV2) and built.config_family == 'mp3d'
    assert built.config_overrides == {'x': 1}
    assert factory({'scene_bbox': [[0, 0, 0], [1, 1, 1]]}).config_family == 'replica_office0'
    with pytest.raises(ValueError, match='resolved'):
        factory({'scene_bbox': [[0, 0, 0], [1, 1, 1]], 'config_family': RESOLVE_PER_SCENE})
    with pytest.raises(ValueError, match='Removed experimental'):
        factory({'scene_bbox': [[0, 0, 0], [1, 1, 1]], 'max_frames': 3})


def limits():
    return dict(schema='activebench_embodiment_limits_v1', max_speed_m_s=.5, max_yaw_rate_rad_s=np.pi / 3,
                max_pitch_rate_rad_s=np.pi / 3, body_radius_m=.15, contact_margin_m=.005)


def test_embodiment_receiver_installs_the_same_clearance_as_v1():
    agent = ActiveGAMERAdapterV2(scene_bbox=np.zeros((2, 3)), config_overrides={'planner': {'other': 3}})
    returned, receipt = configure_receiver(agent, VARIANT, limits(), 'native_optional_v1')
    assert returned is agent and agent.config_overrides['planner.collision_thre'] == .155
    assert agent.config_overrides['planner'] == {'other': 3, 'collision_thre': .155}
    assert receipt['fields']['body_radius_m'] == {'status': 'configured',
        'consumer': 'config_overrides.planner.collision_thre', 'note': 'Installed adapter setting; native execution not verified.'}
    assert validate_receipt(receipt, VARIANT, limits(), 'native_optional_v1') is receipt
    with pytest.raises(TypeError):
        configure_receiver(ActiveGAMERAgent(scene_bbox=np.zeros((2, 3))), VARIANT, limits(), 'native_optional_v1')
    # MAGICIAN v3 has no native consumer, like v2.
    _, magician = configure_receiver(object(), 'magician-adapter-v3', limits(), 'native_optional_v1')
    assert not magician['native_variant']


def test_campaign_cells_freeze_family_and_magician_surface_prior(tmp_path):
    scenes = campaign_scenes()
    selected = [('%s__d0__s0' % name, Path('/frozen/%s.yaml' % name),
                 {'habitat': habitat, 'episode': {'clock_mode': 'realtime_wall_v1', 'max_sim_time': 300}})
                for name, habitat in scenes.items() if name in ('apartment_1', 'mp3d_17DRP5sb8fy')]
    methods = {VARIANT: {'agent': VARIANT, 'environment': 'activegamer',
                         'options': {'config_family': RESOLVE_PER_SCENE}},
               'magician-adapter-v3': {'agent': 'magician-adapter-v3', 'environment': 'magician',
                                       'options': {'beam_width': 10, 'beam_steps': 10}}}
    roster = plan_campaign(selected, methods, tmp_path, habitat_python='/habitat/bin/python',
                           ros_python='/ros/bin/python', sources={'source': 'hash'}, assets_dir='/assets')
    cells = {cell['key']: cell for cell in roster['cells']}
    assert {cell['identity_data']['source_guard_scope'] for cell in cells.values()} == {'independent_baselines_v1'}
    for scene, family in (('apartment_1', 'replica_office0'), ('mp3d_17DRP5sb8fy', 'mp3d')):
        cell = cells['%s__d0__s0__%s' % (scene, VARIANT)]
        assert cell['identity_data']['method']['options'] == {'config_family': family}
        assert '"config_family": "%s"' % family in cell['command'][cell['command'].index('--agent-options') + 1]
        magician = cells['%s__d0__s0__magician-adapter-v3' % scene]
        assert magician['identity_data']['method']['options']['surface_samples_path'] == '/assets/surface/%s.npz' % scene
    assert methods[VARIANT]['options'] == {'config_family': RESOLVE_PER_SCENE}
