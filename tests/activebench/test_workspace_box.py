"""Workspace box policy: which box a method declaring workspace_bounds receives as scene_bbox (CPU only)."""
import json
import sys

import numpy as np
import pytest

from activebench import workspace_box
from activebench.workspace_box import DEFAULT_POLICY, ENV, SCENE_METHODS_ENV, resolve

BOX = 'start_box_40x40x10_v1'
SCENE_BOX = np.array([[-3.35, 0., 0.], [13.35, 4.96, 16.95]])
SCENE_RECEIPT = {'source': 'scene_declared_workspace_v1', 'rule': 'scene_declared_workspace_v1'}
START = [1., 1.5, -3.]
START_BOX = [[-19.1, -0.6, -23.1], [20.9, 9.4, 16.9]]


@pytest.fixture(autouse=True)
def unset_environment(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.delenv(SCENE_METHODS_ENV, raising=False)


def test_default_delivers_the_scene_box_and_label_unchanged_without_asking_for_the_start():
    def forbidden():
        raise AssertionError('scene_v1 must not evaluate the start position')
    box, receipt = resolve(SCENE_BOX, SCENE_RECEIPT, forbidden, 'activegs')
    assert DEFAULT_POLICY == 'scene_v1' and workspace_box.POLICIES == ('scene_v1', BOX)
    assert box.tolist() == SCENE_BOX.tolist() and box is not SCENE_BOX
    assert receipt == {'schema': 'activebench_workspace_box_v1', 'policy': 'scene_v1', 'policy_source': 'default',
                       'env': 'ACTIVEBENCH_WORKSPACE_BOX_POLICY', 'campaign_policy': 'scene_v1',
                       'scene_box_exception': False, 'scene_methods': [],
                       'source': 'scene_declared_workspace_v1', 'box': SCENE_BOX.tolist(),
                       'scene_source': 'scene_declared_workspace_v1', 'scene_box': SCENE_BOX.tolist()}
    json.dumps(receipt, allow_nan=False)


@pytest.mark.parametrize('label', ['scene_declared_workspace_v1', 'simulator_scene_aabb_gt', 'gs_stage_workspace_aabb_gt_v1'])
def test_default_keeps_every_scene_label(label):
    _, receipt = resolve(SCENE_BOX, {'source': label}, START, 'trace')
    assert receipt['source'] == receipt['scene_source'] == label


def test_start_box_has_the_declared_numbers_and_its_own_label(monkeypatch):
    monkeypatch.setenv(ENV, BOX)
    box, receipt = resolve(SCENE_BOX, SCENE_RECEIPT, lambda: np.array(START), 'activegs')
    np.testing.assert_allclose(box, START_BOX, rtol=0, atol=1e-12)
    np.testing.assert_allclose(box[1] - box[0], [40., 10., 40.], rtol=0, atol=1e-12)
    assert workspace_box.START_BOX_OFFSETS_M[BOX] == {'x': (-20.1, 19.9), 'y': (-2.1, 7.9), 'z': (-20.1, 19.9)}
    assert receipt['policy'] == receipt['source'] == receipt['campaign_policy'] == BOX
    assert receipt['policy_source'] == 'environment' and receipt['scene_box_exception'] is False
    assert receipt['box'] == box.tolist() and receipt['start_position'] == START
    # The scene's own label and box are recorded, never delivered.
    assert receipt['scene_source'] == 'scene_declared_workspace_v1' and receipt['scene_box'] == SCENE_BOX.tolist()
    assert list(receipt) == ['schema', 'policy', 'policy_source', 'env', 'campaign_policy', 'scene_box_exception',
                             'scene_methods', 'source', 'box', 'start_position', 'scene_source', 'scene_box']
    json.dumps(receipt, allow_nan=False)


def test_start_box_does_not_depend_on_the_scene_box():
    first, _ = resolve(SCENE_BOX, SCENE_RECEIPT, START, 'activegs', policy=BOX)
    other_scene = np.array([[100., 50., -70.], [101., 51., -69.]])
    second, receipt = resolve(other_scene, {'source': 'simulator_scene_aabb_gt'}, START, 'activegs', policy=BOX)
    assert first.tolist() == second.tolist() and receipt['source'] == BOX
    # A scene box that is not even finite does not reach the start box either.
    third, receipt = resolve(np.full((2, 3), np.nan), {'source': 'simulator_scene_aabb_gt'}, START, 'activegs', policy=BOX)
    assert third.tolist() == first.tolist() and receipt['scene_box'] == [[None] * 3] * 2
    moved, _ = resolve(SCENE_BOX, SCENE_RECEIPT, [11., 1.5, -3.], 'activegs', policy=BOX)
    np.testing.assert_allclose(moved - first, [[10., 0., 0.]] * 2, rtol=0, atol=1e-12)


def test_argument_precedes_the_environment_and_names_its_source(monkeypatch):
    monkeypatch.setenv(ENV, BOX)
    box, receipt = resolve(SCENE_BOX, SCENE_RECEIPT, START, 'activegs', policy='scene_v1')
    assert box.tolist() == SCENE_BOX.tolist()
    assert (receipt['policy'], receipt['policy_source'], receipt['source']) == (
        'scene_v1', 'argument', 'scene_declared_workspace_v1')
    assert workspace_box.resolve_policy() == (BOX, 'environment')
    assert workspace_box.resolve_policy('scene_v1') == ('scene_v1', 'argument')
    monkeypatch.delenv(ENV)
    assert workspace_box.resolve_policy() == ('scene_v1', 'default')


@pytest.mark.parametrize('value', ['scene', 'start_box_40x40x10', 'START_BOX_40X40X10_V1', ''])
def test_unknown_policy_is_refused_and_names_the_allowed_policies(monkeypatch, value):
    with pytest.raises(ValueError, match='scene_v1, start_box_40x40x10_v1'):
        resolve(SCENE_BOX, SCENE_RECEIPT, START, 'activegs', policy=value)
    monkeypatch.setenv(ENV, value)
    with pytest.raises(ValueError, match='ACTIVEBENCH_WORKSPACE_BOX_POLICY'):
        resolve(SCENE_BOX, SCENE_RECEIPT, START, 'activegs')
    with pytest.raises(ValueError):
        workspace_box.identity_entry('activegs')


@pytest.mark.parametrize('start', [None, [0., 1.], [0., np.nan, 0.], [np.inf, 0., 0.]])
def test_start_box_requires_a_finite_start_position(start):
    with pytest.raises(ValueError, match='finite episode start position'):
        resolve(SCENE_BOX, SCENE_RECEIPT, start, 'activegs', policy=BOX)


def test_a_policy_table_entry_must_give_min_below_max(monkeypatch):
    monkeypatch.setitem(workspace_box.START_BOX_OFFSETS_M, BOX, {'x': (1., 1.), 'y': (-2.1, 7.9), 'z': (-20.1, 19.9)})
    with pytest.raises(ValueError, match='min < max'):
        resolve(SCENE_BOX, SCENE_RECEIPT, START, 'activegs', policy=BOX)


def test_scene_policy_passes_a_degenerate_scene_box_through_as_before():
    degenerate = np.array([[0., 0., 0.], [0., np.inf, 0.]])
    box, receipt = resolve(degenerate, {'source': 'simulator_scene_aabb_gt'}, START, 'random')
    assert box.tolist() == degenerate.tolist()
    assert receipt['box'] == receipt['scene_box'] == [[0., 0., 0.], [0., None, 0.]]
    json.dumps(receipt, allow_nan=False)
    with pytest.raises(ValueError, match=r'shape \(2, 3\)'):
        resolve(np.zeros(3), SCENE_RECEIPT, START, 'random')


def test_listed_method_keeps_the_scene_box_by_declared_exception(monkeypatch):
    monkeypatch.setenv(ENV, BOX)
    monkeypatch.setenv(SCENE_METHODS_ENV, ' activegamer-adapter-v2 ,, gleam,\t')
    assert workspace_box.scene_methods() == ['activegamer-adapter-v2', 'gleam']
    box, receipt = resolve(SCENE_BOX, SCENE_RECEIPT, START, 'activegamer-adapter-v2')
    assert box.tolist() == SCENE_BOX.tolist()
    assert receipt == {'schema': 'activebench_workspace_box_v1', 'policy': 'scene_v1',
                       'policy_source': 'environment_exception', 'env': ENV, 'campaign_policy': BOX,
                       'scene_box_exception': True, 'scene_methods': ['activegamer-adapter-v2', 'gleam'],
                       'source': 'scene_declared_workspace_v1', 'box': SCENE_BOX.tolist(),
                       'scene_source': 'scene_declared_workspace_v1', 'scene_box': SCENE_BOX.tolist()}
    # Names are compared exactly: neither a prefix, another revision nor another case is excepted.
    for other in ('activegamer', 'activegamer-adapter-v2 ', 'ActiveGAMER-adapter-v2', 'gleam-v2', 'activegs', None):
        box, receipt = resolve(SCENE_BOX, SCENE_RECEIPT, START, other)
        np.testing.assert_allclose(box, START_BOX, rtol=0, atol=1e-12)
        assert receipt['policy'] == receipt['source'] == BOX and receipt['policy_source'] == 'environment'
        assert receipt['scene_box_exception'] is False
        assert receipt['scene_methods'] == ['activegamer-adapter-v2', 'gleam']


def test_exception_list_has_no_effect_under_the_scene_policy(monkeypatch):
    monkeypatch.setenv(SCENE_METHODS_ENV, 'gleam')
    for policy, source in ((None, 'default'), ('scene_v1', 'argument')):
        box, receipt = resolve(SCENE_BOX, SCENE_RECEIPT, START, 'gleam', policy=policy)
        assert box.tolist() == SCENE_BOX.tolist()
        assert (receipt['policy'], receipt['policy_source'], receipt['campaign_policy']) == ('scene_v1', source, 'scene_v1')
        assert receipt['scene_box_exception'] is False and receipt['scene_methods'] == ['gleam']
    monkeypatch.setenv(ENV, 'scene_v1')
    assert workspace_box.method_policy('gleam') == {'policy': 'scene_v1', 'policy_source': 'environment',
        'campaign_policy': 'scene_v1', 'scene_box_exception': False, 'scene_methods': ['gleam']}
    assert workspace_box.identity_entry('gleam') == {}
    monkeypatch.setenv(SCENE_METHODS_ENV, ' , ')
    assert workspace_box.scene_methods() == []


def test_identity_entry_is_empty_under_the_scene_policy_and_per_method_otherwise(monkeypatch):
    assert workspace_box.identity_entry('activegs') == {}
    monkeypatch.setenv(SCENE_METHODS_ENV, 'gleam')
    assert workspace_box.identity_entry('gleam') == {}
    monkeypatch.setenv(ENV, BOX)
    assert workspace_box.identity_entry('activegs') == {'workspace_box_policy': BOX}
    assert workspace_box.identity_entry('gleam') == {'workspace_box_policy': 'scene_v1'}
    assert workspace_box.IDENTITY_KEY == 'workspace_box_policy'


def test_frozen_cell_is_refused_under_another_policy_or_exception_list(monkeypatch):
    require = workspace_box.require_frozen_policy
    require({}, 'activegs')                                    # frozen before the setting, flown with the default
    require({'source': 'unrelated'}, None)
    monkeypatch.setenv(SCENE_METHODS_ENV, 'activegs')
    require({}, 'activegs')                                    # the list alone changes nothing
    monkeypatch.setenv(ENV, BOX)
    with pytest.raises(ValueError, match='frozen with no entry .* gives scene_v1'):
        require({}, 'activegs')
    with pytest.raises(ValueError, match='frozen with no entry .* gives start_box_40x40x10_v1'):
        require({}, 'gleam')
    require({'workspace_box_policy': 'scene_v1'}, 'activegs')
    require({'workspace_box_policy': BOX}, 'gleam')
    with pytest.raises(ValueError, match='ACTIVEBENCH_WORKSPACE_BOX_SCENE_METHODS'):
        require({'workspace_box_policy': BOX}, 'activegs')     # excepted now, frozen with the box
    monkeypatch.delenv(SCENE_METHODS_ENV)
    with pytest.raises(ValueError, match='frozen with scene_v1'):
        require({'workspace_box_policy': 'scene_v1'}, 'activegs')
    monkeypatch.delenv(ENV)
    with pytest.raises(ValueError, match='changed since freeze'):
        require({'workspace_box_policy': BOX}, 'gleam')


# --- activebench.cli.run_main with a fake simulator, method transport and runner -----------------

class FakeSim:
    start_pose_calls = 0

    def __init__(self, scene):
        self.closed = False

    def workspace_aabb(self):
        return SCENE_BOX.copy(), dict(SCENE_RECEIPT)

    def start_pose(self):
        from activebench.common.camera import CameraPose
        type(self).start_pose_calls += 1
        return CameraPose.from_xyz_yaw_pitch([9., 9., 9.])   # replaced by the episode's configured start

    def close(self):
        self.closed = True


def launch(tmp_path, monkeypatch, agent, *extra):
    """Run the episode CLI up to the runner; returns the transport's keyword arguments and the runner's."""
    import yaml
    import activebench.cli as cli
    import activebench.realtime_rpc as realtime_rpc
    seen = {}

    class Proxy:
        def __init__(self, **kwargs):
            seen['proxy'] = kwargs

        def close(self):
            seen['closed'] = True

    def run_episode(spec, agent, out_dir, sim=None, **kwargs):
        seen['run'] = kwargs
        return {'captures': [], 'num_captures': 0, 'clock': {'final_sim_time': 0., 'path_length_m': 0.}}

    FakeSim.start_pose_calls = 0
    monkeypatch.setattr(cli, 'DynamicSceneSim', FakeSim)
    monkeypatch.setattr(cli, 'run_episode', run_episode)
    monkeypatch.setattr(realtime_rpc, 'RealtimeProcessProxy', Proxy)
    tmp_path.mkdir(exist_ok=True)
    config = tmp_path/'episode.yaml'
    config.write_text(yaml.safe_dump({'habitat': {'scene_path': str(tmp_path/'scene.glb')}, 'start_pose': START + [0., 0.],
                                      'episode': {'clock_mode': 'realtime_wall_v1', 'max_sim_time': 5.}}))
    cli.run_main(['--config', str(config), '--agent', agent, '--out', str(tmp_path/'run'),
                  '--agent-python', sys.executable, *extra])
    assert seen['closed']
    return seen['proxy'], seen['run']


def test_cli_default_hands_the_scene_box_and_label_to_the_factory(tmp_path, monkeypatch):
    proxy, run = launch(tmp_path, monkeypatch, 'trace')
    assert proxy['options']['scene_bbox'] == SCENE_BOX.tolist()
    assert proxy['factory_option_sources']['scene_bbox'] == 'scene_declared_workspace_v1'
    assert run['workspace_box']['policy'] == 'scene_v1' and run['workspace_box']['policy_source'] == 'default'
    assert run['workspace_box']['box'] == SCENE_BOX.tolist() and 'start_position' not in run['workspace_box']
    assert FakeSim.start_pose_calls == 0     # the default adds no simulator call


def test_cli_start_box_policy_reaches_the_factory_with_its_own_label(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV, BOX)
    proxy, run = launch(tmp_path, monkeypatch, 'trace')
    np.testing.assert_allclose(proxy['options']['scene_bbox'], START_BOX, rtol=0, atol=1e-12)
    assert proxy['factory_option_sources']['scene_bbox'] == BOX
    assert run['workspace_box']['box'] == proxy['options']['scene_bbox']
    assert run['workspace_box']['start_position'] == START   # the episode's configured start, not the simulator default
    assert run['workspace_box']['scene_source'] == 'scene_declared_workspace_v1'


def test_cli_passes_its_agent_name_so_a_listed_method_keeps_the_scene_box(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV, BOX)
    monkeypatch.setenv(SCENE_METHODS_ENV, 'activegs, trace')
    proxy, run = launch(tmp_path, monkeypatch, 'trace')
    assert proxy['options']['scene_bbox'] == SCENE_BOX.tolist()
    assert proxy['factory_option_sources']['scene_bbox'] == 'scene_declared_workspace_v1'
    assert run['workspace_box']['scene_box_exception'] is True and run['workspace_box']['campaign_policy'] == BOX
    assert run['workspace_box']['policy_source'] == 'environment_exception'
    assert FakeSim.start_pose_calls == 0


def test_cli_keeps_the_explicit_option_and_withholds_the_box_from_raum(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV, BOX)
    explicit = [[0., 0., 0.], [1., 2., 3.]]
    proxy, run = launch(tmp_path, monkeypatch, 'trace', '--agent-options', json.dumps({'scene_bbox': explicit}))
    assert proxy['options']['scene_bbox'] == explicit
    assert proxy['factory_option_sources']['scene_bbox'] == 'explicit_agent_option'
    assert run['workspace_box']['source'] == BOX         # the platform's resolution; the factory label shows the override
    proxy, run = launch(tmp_path/'own', monkeypatch, 'raum')
    assert 'scene_bbox' not in proxy['options'] and 'scene_bbox' not in proxy['factory_option_sources']
    assert run['workspace_box']['policy'] == BOX


# --- the receipt in the realtime manifest ---------------------------------------------------------

def test_realtime_manifest_records_the_receipt_next_to_owner_gc(tmp_path, monkeypatch):
    from itertools import repeat
    from platform_fixture import Clock, Sim, Transport
    from activebench.api import AgentAction
    from activebench.episode import EpisodeSpec
    from activebench.realtime_runner import run_realtime_episode
    spec = EpisodeSpec.from_dict({'habitat': {'scene_path': '/tmp/fake.glb'},
        'episode': {'clock_mode': 'realtime_wall_v1', 'max_sim_time': 1., 'max_captures': 10, 'capture_cost': 0.,
                    'realtime': {'rgb_hz': 10., 'capture_persistence_policy': 'inline_v1'}}})
    _, receipt = resolve(SCENE_BOX, SCENE_RECEIPT, START, 'activegs', policy=BOX)

    def fly(folder, **kwargs):
        clock = Clock()
        transport = Transport(clock, repeat(AgentAction.hover(.1)), repeat(0.))
        result = run_realtime_episode(spec, transport, folder, Sim(clock), clock=clock, sleep=clock.sleep, **kwargs)
        assert result['failure'] is None
        return json.loads((folder/'manifest.json').read_text())['runtime']
    runtime = fly(tmp_path/'with', workspace_box=receipt)
    assert runtime['workspace_box'] == receipt and 'owner_gc' in runtime
    assert 'workspace_box' not in fly(tmp_path/'without')   # a caller that supplies none records none
    # The public entry hands the launcher's receipt to the realtime owner.
    import activebench.realtime_runner as realtime_runner
    from activebench.runner import run_episode
    seen = {}
    monkeypatch.setattr(realtime_runner, 'run_realtime_episode',
                        lambda *args, **kwargs: seen.update(kwargs) or {'manifest': True})
    assert run_episode(spec, object(), tmp_path/'entry', sim=object(), workspace_box=receipt) == {'manifest': True}
    assert seen['workspace_box'] == receipt
