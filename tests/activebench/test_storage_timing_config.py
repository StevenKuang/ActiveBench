"""Diagnostic selection reaches both owners without changing acquisition limits."""
import copy
from dataclasses import asdict
import importlib.util
from pathlib import Path

import pytest

from activebench import overnight_campaign
from activebench.realtime_campaign import plan_campaign
from activebench.realtime_protocol import RealtimeConfig


POLICY = 'causal_required_async_sensor_v1'
ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('value', [True, False, -1, 200001, 1., 0., '1', None,
                                   float('nan'), float('inf')])
def test_rejects_noninteger_or_unbounded_diagnostic_memory(value):
    with pytest.raises(ValueError, match='storage_writer_timing_max_events'):
        RealtimeConfig(capture_persistence_policy=POLICY, storage_writer_timing_max_events=value)


@pytest.mark.parametrize('policy', ['inline_v1', 'causal_required_async_eval_v1', POLICY])
def test_default_disabled_and_explicit_policy_boundary(policy):
    config = RealtimeConfig(capture_persistence_policy=policy)
    assert config.storage_writer_timing_max_events == 0
    assert asdict(RealtimeConfig.from_dict(asdict(config))) == asdict(config)
    if policy != POLICY:
        with pytest.raises(ValueError, match='requires causal_required_async_sensor_v1'):
            RealtimeConfig(capture_persistence_policy=policy, storage_writer_timing_max_events=1)


def test_enabled_diagnostic_preserves_causal_budget_and_physics_settings():
    original = RealtimeConfig(capture_persistence_policy=POLICY, sensor_writer_io_workers=8,
                              evaluator_writer_io_workers=8, embodiment_policy='native_optional_v1')
    updated = RealtimeConfig.from_dict(asdict(original) | {'storage_writer_timing_max_events': 200000})
    expected = asdict(original)
    expected['storage_writer_timing_max_events'] = 200000
    assert asdict(updated) == expected
    assert updated.action_ttl_s == updated.max_source_age_s == 2
    # 2026-11-06 defaults: 32 required-sensor jobs; the evaluator writer keeps 16.
    assert updated.sensor_writer_max_jobs == 32 and updated.evaluator_writer_max_jobs == 16
    assert updated.sensor_writer_max_bytes == updated.evaluator_writer_max_bytes == 134217728


@pytest.mark.parametrize('limit', [0, 12000])
def test_actual_runner_selects_independent_required_and_evaluator_owners(tmp_path, monkeypatch, limit):
    path = ROOT / 'tests/activebench/test_async_required_capture.py'
    spec = importlib.util.spec_from_file_location('storage_timing_runner_fixture', path)
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    original_spec = fixture.specification

    def specification(**kwargs):
        value = original_spec(**kwargs)
        value.realtime['storage_writer_timing_max_events'] = limit
        return value

    monkeypatch.setattr(fixture, 'specification', specification)
    original_init = fixture.Writer.__init__
    calls = []

    def observed(self, root, **options):
        calls.append((type(self).__name__, options))
        original_init(self, root, **options)

    monkeypatch.setattr(fixture.Writer, '__init__', observed)
    fixture.execute(tmp_path, monkeypatch, duration=1.2)
    assert {role for role, _ in calls} == {'Writer', 'SensorWriter'}
    assert len(calls) == 2
    for role, options in calls:
        if limit:
            assert options['storage_timing_max_events'] == limit
        else:
            assert 'storage_timing_max_events' not in options
        # Omitted job budgets: required sensor 32 (2026-11-06 default), evaluator 16.
        assert options['max_jobs'] == (32 if role == 'SensorWriter' else 16)
        assert options['max_bytes'] == 134217728


def test_all_eight_campaign_families_keep_inputs_options_and_clocks():
    original = dict(habitat=dict(width=640, height=480, hfov=75.1781789379499),
                    seed=0, start_pose=[1, 2, 3, .4, 0], campaign={'scene': 'apartment_1'},
                    episode={}, distractors=[], motion={})
    base, _ = overnight_campaign.converted_config(original, 'apartment_1',
                                                 capture_persistence_policy=POLICY)
    enabled = copy.deepcopy(base)
    enabled['episode']['realtime']['storage_writer_timing_max_events'] = 12000
    aliases = ('random', 'r3con-pano', 'activegs-zero-step-fix1', 'activegamer',
               'fisherrf', 'gavis-fix1', 'magician', 'raum')
    methods = {alias: dict(agent=alias, options={}) for alias in aliases}
    plans = [plan_campaign([('apartment_1__dyn__s0', ROOT / 'cpu-fixture.yaml', config)],
                           methods, ROOT / 'cpu-fixture-output', habitat_python='/habitat/python',
                           ros_python='/ros/python', sources={'CPU': 'fixture'})
             for config in (base, enabled)]
    assert len(plans[0]['cells']) == len(plans[1]['cells']) == 8
    for before, after in zip(plans[0]['cells'], plans[1]['cells']):
        expected = copy.deepcopy(before['config'])
        expected['episode']['realtime']['storage_writer_timing_max_events'] = 12000
        assert after['config'] == expected
        assert before['identity_data']['method'] == after['identity_data']['method']
        assert before['command'] == after['command']
