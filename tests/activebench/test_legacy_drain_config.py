"""CPU configuration and independent recording-close windows for legacy drain."""
import ast
from pathlib import Path
from types import SimpleNamespace
import time
import pytest
from activebench.realtime_protocol import RealtimeConfig


@pytest.mark.parametrize('value', [-1, 121, True, False, float('nan'), float('inf'), '120', None])
def test_invalid_drain_timeout(value):
    with pytest.raises(ValueError):
        RealtimeConfig(legacy_drain_timeout_s=value)


def test_default_disabled_and_explicit_roundtrip():
    assert RealtimeConfig().legacy_drain_timeout_s == 0
    for value in (0, .5, 120):
        cfg = RealtimeConfig.from_dict({'legacy_drain_timeout_s': value})
        assert RealtimeConfig.from_dict(cfg.to_dict()).legacy_drain_timeout_s == value
        assert cfg.cleanup_grace_s == 60  # 2026-11-06 default (was 1)


def test_cli_constructor_wires_recipe_drain_and_existing_grace():
    from activebench import cli
    tree = ast.parse(Path(cli.__file__).read_text())
    call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name) and n.func.id == 'RealtimeProcessProxy')
    kwargs = {k.arg: k.value for k in call.keywords}
    cfg = RealtimeConfig(legacy_drain_timeout_s=120, cleanup_grace_s=5)
    for key, expected in [('legacy_drain_timeout_s', 120), ('legacy_cleanup_grace_s', 5)]:
        assert key in kwargs
        expr = ast.Expression(body=kwargs[key]); ast.fix_missing_locations(expr)
        assert eval(compile(expr, '<actual CLI proxy argument>', 'eval'), {'realtime_config': cfg}) == expected


@pytest.mark.parametrize('late_persistence', [False, True])
def test_already_exited_real_writer_after_method_drain_keeps_original_window(tmp_path, monkeypatch, late_persistence):
    from activebench.realtime_eval_writer import EvalWriter
    from activebench.realtime_runner import RealtimeEpisodeRunner
    import activebench.realtime_runner as runtime
    writer = EvalWriter(tmp_path/'writer', setup_deadline_monotonic_s=time.monotonic()+10)
    start = time.monotonic()
    endpoints = (start+2, start+3, start+4)
    writer.begin_close(*endpoints)
    writer._proc.wait(timeout=5)
    assert writer._proc.returncode == 0
    if late_persistence:
        # Authenticated child completion times remain decisive, even when the
        # child has exited before its parent observes it after the method drain.
        writer._history.append({'completion': {'e': endpoints[0]+.1}})
    owner = object.__new__(RealtimeEpisodeRunner)
    owner.config = RealtimeConfig(cleanup_grace_s=2, legacy_drain_timeout_s=120)
    owner._eval_writer = writer
    owner._eval_writer_cleanup = None
    owner._cleanup_endpoints = endpoints
    owner._eval_writer_setup = None
    calls = []
    class Transport:
        def close(self, **kwargs):
            calls.append(kwargs)
            return {'reaped': True, 'threads_stopped': True, 'remaining_owned_pids': [],
                    'legacy_drain': {'completed': True, 'acquisition_credit': False}}
    monkeypatch.setattr(runtime.time, 'monotonic', lambda: start+20)
    receipt = owner._close_runtime(Transport())
    assert calls == [{'grace_s': 0., 'term_s': 0., 'kill_s': 0.}]
    assert writer._deadlines == endpoints
    assert receipt['recording_cleanup_deadlines']['grace_monotonic_s'] == endpoints[0]
    assert receipt['evaluator_writer']['process_integrity_pass'] is (not late_persistence)
    assert receipt['evaluator_writer']['remaining_owned_pids'] == []
    assert receipt['legacy_drain']['acquisition_credit'] is False
