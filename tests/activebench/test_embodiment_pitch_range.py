"""Declared camera pitch range: motion spec, embodiment limits, receivers and editor export."""
import copy

import numpy as np
import pytest

from activebench.baselines import RandomAgent
from activebench.embodiment_receivers import configure_receiver
from activebench.episode import AgentMotionModel, EpisodeSpec
from activebench.editor.document import compile_scene, new_project, validate_project
from activebench.realtime_protocol import embodiment_limits, validate_embodiment


def test_motion_pitch_range_reaches_embodiment_limits_only_when_declared():
    assert 'min_pitch_rad' not in embodiment_limits(AgentMotionModel())
    limits = embodiment_limits(AgentMotionModel(pitch_range=(-np.pi / 3, np.pi / 6)))
    assert (limits['min_pitch_rad'], limits['max_pitch_rad']) == pytest.approx((-np.pi / 3, np.pi / 6))
    for bad in [(.2, .1), (-2., 0.), (0., 2.)]:
        with pytest.raises(ValueError, match='pitch_range'):
            AgentMotionModel(pitch_range=bad)
    half = dict(limits)
    del half['max_pitch_rad']
    with pytest.raises(ValueError, match='both'):
        validate_embodiment(half)
    with pytest.raises(ValueError, match='pi/2'):
        validate_embodiment(dict(limits, min_pitch_rad=-2.))


def test_episode_yaml_declares_pitch_range_in_degrees():
    base = dict(habitat=dict(scene_path='x.glb'), motion=dict(pitch_min_deg=-45., pitch_max_deg=30.))
    spec = EpisodeSpec.from_dict(base)
    assert spec.motion.pitch_range == pytest.approx((-np.pi / 4, np.pi / 6))
    assert EpisodeSpec.from_dict(dict(habitat=dict(scene_path='x.glb'))).motion.pitch_range is None
    with pytest.raises(ValueError, match='both'):
        EpisodeSpec.from_dict(dict(habitat=dict(scene_path='x.glb'), motion=dict(pitch_min_deg=-45.)))


def test_random_baseline_receives_a_range_only_by_tightening_its_level_clamp():
    limits = embodiment_limits(AgentMotionModel(pitch_range=(-np.radians(20.), np.radians(60.))))
    agent = RandomAgent()
    _, receipt = configure_receiver(agent, 'random', limits, 'native_optional_v1')
    assert agent.max_pitch == pytest.approx(np.radians(20.))
    assert receipt['fields']['min_pitch_rad']['status'] == 'configured'
    assert receipt['fields']['max_pitch_rad']['consumer'] == 'max_pitch'
    wide = RandomAgent()
    configure_receiver(wide, 'random', embodiment_limits(AgentMotionModel(pitch_range=(-1.5, 1.5))),
                       'native_optional_v1')
    assert wide.max_pitch == pytest.approx(np.radians(30.))  # never widened
    # A range excluding level has no equivalent native clamp: platform-only.
    above = RandomAgent()
    _, receipt = configure_receiver(above, 'random', embodiment_limits(AgentMotionModel(pitch_range=(.1, .5))),
                                    'native_optional_v1')
    assert above.max_pitch == pytest.approx(np.radians(30.))
    assert receipt['fields']['min_pitch_rad']['status'] == 'environment_only' and not receipt['native_variant']


def test_unsupported_baselines_acknowledge_pitch_range_as_platform_only():
    limits = embodiment_limits(AgentMotionModel(pitch_range=(-.5, .5)))
    _, receipt = configure_receiver(object(), 'activegs', limits, 'report_only_v1')
    assert receipt['fields']['max_pitch_rad'] == dict(status='environment_only', consumer='platform_execution',
        note='Acknowledged limit; no reviewed equivalent native algorithm consumer applied.')


@pytest.fixture
def config(tmp_path):
    stage = tmp_path / 'stage.glb'
    stage.write_bytes(b'fixture; rendering deliberately not invoked')
    return dict(habitat=dict(scene_path=str(stage)), start_pose=[1., 1.2, 3., .2, -.1],
        motion=dict(speed=.5, yaw_rate_deg=60., pitch_rate_deg=50.),
        episode=dict(clock_mode='realtime_wall_v1', max_sim_time=2., collision='none'), distractors=[], humans=[])


def test_editor_pitch_range_is_optional_validated_and_exported(config, tmp_path):
    project = new_project([config])
    scene = project['scenes'][0]
    assert (scene['constraints']['min_pitch_deg'], scene['constraints']['max_pitch_deg']) == (-90., 25.)
    scene['constraints'].update(min_pitch_deg=-80., max_pitch_deg=20.)
    payload = compile_scene(project, scene['id'], 'd0', tmp_path / 'tracks')
    assert (payload['motion']['pitch_min_deg'], payload['motion']['pitch_max_deg']) == (-80., 20.)
    assert EpisodeSpec.from_dict(payload).motion.pitch_range == pytest.approx((-np.radians(80.), np.radians(20.)))
    legacy = copy.deepcopy(project)  # documents saved before the field existed stay valid
    for key in ('min_pitch_deg', 'max_pitch_deg'):
        del legacy['scenes'][0]['constraints'][key]
    validate_project(legacy)
    assert 'pitch_min_deg' not in compile_scene(legacy, scene['id'], 'd0', tmp_path / 'legacy')['motion']
    for bad in [dict(min_pitch_deg=10., max_pitch_deg=10.), dict(min_pitch_deg=-95., max_pitch_deg=0.),
                dict(min_pitch_deg=0., max_pitch_deg=95.)]:
        broken = copy.deepcopy(project)
        broken['scenes'][0]['constraints'].update(bad)
        with pytest.raises(ValueError):
            validate_project(broken)
    half = copy.deepcopy(legacy)
    half['scenes'][0]['constraints']['min_pitch_deg'] = -10.
    with pytest.raises(ValueError, match='pitch range'):
        validate_project(half)
