"""Additive evaluator worker configuration and real runtime call boundaries."""
import copy
from dataclasses import asdict
import json

import pytest

from activebench import overnight_campaign as overnight
from activebench.realtime_protocol import RealtimeConfig
from activebench.realtime_runner import run_realtime_episode
from platform_fixture import Clock, Sim, Transport, specification


ASYNC_POLICIES = ('causal_required_async_eval_v1', 'causal_required_async_sensor_v1')


@pytest.mark.parametrize('policy', ('inline_v1', *ASYNC_POLICIES))
def test_default_worker_count_and_roundtrip(policy):
    config = RealtimeConfig(capture_persistence_policy=policy)
    assert config.evaluator_writer_io_workers == 1
    assert asdict(RealtimeConfig.from_dict(json.loads(json.dumps(asdict(config))))) == asdict(config)


@pytest.mark.parametrize('policy', ASYNC_POLICIES)
def test_explicit_eight_preserves_other_runtime_contracts(policy):
    default = RealtimeConfig(capture_persistence_policy=policy)
    parallel = RealtimeConfig(capture_persistence_policy=policy, evaluator_writer_io_workers=8)
    expected = asdict(default)
    expected['evaluator_writer_io_workers'] = 8
    assert asdict(parallel) == expected


@pytest.mark.parametrize('workers', [True, False, 0, -1, 1.0, 8.0, 17, '8', None])
def test_strict_worker_type_and_bounds(workers):
    with pytest.raises(ValueError, match='evaluator_writer_io_workers'):
        RealtimeConfig(capture_persistence_policy=ASYNC_POLICIES[0], evaluator_writer_io_workers=workers)


def test_workers_cannot_exceed_admitted_jobs_or_enable_inline_pool():
    with pytest.raises(ValueError, match='evaluator_writer_io_workers'):
        RealtimeConfig(capture_persistence_policy=ASYNC_POLICIES[0],
                       evaluator_writer_max_jobs=7, evaluator_writer_io_workers=8)
    with pytest.raises(ValueError, match='asynchronous evaluator persistence'):
        RealtimeConfig(capture_persistence_policy='inline_v1', evaluator_writer_io_workers=8)
    RealtimeConfig(evaluator_writer_io_workers=8)  # the 2026-11-06 default policy is asynchronous
    with pytest.raises(ValueError, match='capture_persistence_policy'):
        RealtimeConfig(capture_persistence_policy='unknown', evaluator_writer_io_workers=8)


def original():
    return dict(habitat={'width': 640, 'height': 480, 'hfov': 75.1781789379499}, seed=0,
                start_pose=[1, 2, 3, .4, 0], campaign={'scene': 'apartment_1'},
                episode={}, distractors=[], motion={})


@pytest.mark.parametrize('policy', ASYNC_POLICIES)
def test_campaign_config_explicit_workers_are_the_only_difference(policy):
    old, conversion = overnight.converted_config(original(), 'apartment_1', capture_persistence_policy=policy)
    new, new_conversion = overnight.converted_config(original(), 'apartment_1',
        capture_persistence_policy=policy, evaluator_writer_io_workers=8)
    assert 'evaluator_writer_io_workers' not in old['episode']['realtime']
    expected = copy.deepcopy(old)
    expected['episode']['realtime']['evaluator_writer_io_workers'] = 8
    assert new == expected and new_conversion == conversion


def test_freeze_propagates_explicit_workers_to_every_generated_scene_config(tmp_path, monkeypatch):
    from activebench import realtime_campaign
    from activebench.configuration import load_yaml

    monkeypatch.setattr(realtime_campaign, 'source_identity', lambda: {'CPU': 'fixture'})
    archive = tmp_path / 'archive'
    for scene, version in overnight.SCENES.items():
        folder = archive / 'configs' / 'bench' / ('campaign_' + version)
        folder.mkdir(parents=True, exist_ok=True)
        for condition in ('d0', 'dyn'):
            config = original()
            config['campaign']['scene'] = scene
            config['habitat']['scene_path'] = '/fixture/' + scene + '.glb'
            (folder / f'{scene}__{condition}__s0.yaml').write_text(json.dumps(config))
    recipe = overnight.freeze_inputs(tmp_path / 'frozen', archive=archive, offline_backend='raum-native',
        capture_persistence_policy=ASYNC_POLICIES[1], sensor_writer_io_workers=8, evaluator_writer_io_workers=8)
    assert len(recipe['configs']) == 8
    for record in recipe['configs']:
        runtime = load_yaml(record['config'])['episode']['realtime']
        assert runtime['evaluator_writer_io_workers'] == runtime['sensor_writer_io_workers'] == 8
        assert runtime['evaluator_writer_max_jobs'] == runtime['sensor_writer_max_jobs'] == 16
        assert runtime['evaluator_writer_max_bytes'] == runtime['sensor_writer_max_bytes'] == 134217728
        assert runtime['rgb_hz'] == 10 and runtime['max_source_age_s'] == runtime['action_ttl_s'] == 2


@pytest.mark.parametrize('workers', [True, 8.0, 17])
def test_campaign_conversion_and_freeze_reject_invalid_workers_before_writes(tmp_path, workers):
    with pytest.raises(ValueError, match='evaluator_writer_io_workers'):
        overnight.converted_config(original(), 'apartment_1', evaluator_writer_io_workers=workers)
    output = tmp_path / 'not-created'
    with pytest.raises(ValueError, match='evaluator_writer_io_workers'):
        overnight.freeze_inputs(output, evaluator_writer_io_workers=workers)
    assert not output.exists()


@pytest.mark.parametrize('arguments,expected', [([], 1), (['--evaluator-writer-io-workers', '8'], 8)])
def test_public_campaign_cli_passes_worker_option(tmp_path, monkeypatch, arguments, expected):
    calls = []
    monkeypatch.setattr(overnight, 'freeze_inputs', lambda *a, **kw: calls.append(kw) or {})
    monkeypatch.setattr(overnight, 'prepare_commands', lambda *a: [])
    assert overnight.main(['prepare', '--root', str(tmp_path / 'campaign'), *arguments]) == 0
    assert calls[0]['evaluator_writer_io_workers'] == expected
    assert calls[0]['sensor_writer_io_workers'] == 1


@pytest.mark.parametrize('policy', ASYNC_POLICIES)
@pytest.mark.parametrize('workers', [1, 8])
def test_real_runner_forwards_explicit_workers_and_omits_default_keyword(tmp_path, monkeypatch, policy, workers):
    import activebench.realtime_eval_writer as writers
    calls = []

    class AtWriterBoundary(RuntimeError):
        pass

    def writer(root, *, max_jobs, max_bytes, setup_deadline_monotonic_s, **options):
        calls.append(dict(options=options, max_jobs=max_jobs, max_bytes=max_bytes))
        raise AtWriterBoundary('captured actual runtime constructor call')

    monkeypatch.setattr(writers, 'EvalWriter', writer)
    clock = Clock()
    spec = specification(capture_persistence_policy=policy, evaluator_writer_io_workers=workers)
    transport = Transport(clock, [], [])
    with pytest.raises(AtWriterBoundary):
        run_realtime_episode(spec, transport, tmp_path, Sim(clock), clock=clock, sleep=clock.sleep)
    assert calls == [dict(options={} if workers == 1 else {'io_workers': 8},
                          max_jobs=16, max_bytes=134217728)]


@pytest.mark.parametrize('failed_role', ['required_sensor', 'evaluator'])
def test_shared_admission_failure_tags_actual_writer(tmp_path, monkeypatch, failed_role):
    import activebench.realtime_eval_writer as writers
    calls = []

    class Writer:
        role = 'evaluator'

        def __init__(self, root, **options):
            pass

        def submit(self, *args):
            calls.append(self.role)
            if self.role == failed_role:
                raise RuntimeError('shared-input capacity overflow fixture')

        def poll(self):
            return []

        def receipt(self):
            return dict(process_integrity_pass=True, remaining_owned_pids=[])

        def begin_close(self, *args):
            pass

        def finish_close(self, *args):
            return self.receipt()

    class SensorWriter(Writer):
        role = 'required_sensor'

    monkeypatch.setattr(writers, 'EvalWriter', Writer)
    monkeypatch.setattr(writers, 'RequiredSensorWriter', SensorWriter)
    clock = Clock()
    spec = specification(capture_persistence_policy=ASYNC_POLICIES[1])
    with pytest.raises(RuntimeError, match='capacity overflow fixture'):
        run_realtime_episode(spec, Transport(clock, [], []), tmp_path, Sim(clock), clock=clock, sleep=clock.sleep)
    events = [json.loads(line) for line in (tmp_path / 'runtime-events.jsonl').read_text().splitlines()]
    failures = [row for row in events if row['type'] == 'required_sensor_admission_failed']
    assert len(failures) == 1
    assert failures[0]['writer_role'] == failed_role
    assert failures[0]['failure_scope'] == failed_role + '_writer_admission'
    assert calls == (['required_sensor'] if failed_role == 'required_sensor' else ['required_sensor', 'evaluator'])
