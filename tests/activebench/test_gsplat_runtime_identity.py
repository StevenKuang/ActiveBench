"""CPU contracts for actual loaded gsplat implementation provenance."""
import hashlib
import sys
from types import ModuleType

import pytest

from activebench.eval import gsplat_backend as backend


@pytest.fixture
def fake_gsplat(tmp_path, monkeypatch):
    modules = {}
    for name, content in [('fixture_strategy', 'class DefaultStrategy: pass\n'),
                          ('gsplat.strategy.ops', '# actual loaded ops bytes\n'),
                          ('fixture_rendering', 'def rasterization(*args, **kwargs): pass\n')]:
        path = tmp_path/(name.replace('.', '_')+'.py')
        path.write_text(content)
        module = ModuleType(name)
        module.__file__ = str(path)
        exec(compile(content, str(path), 'exec'), module.__dict__)
        monkeypatch.setitem(sys.modules, name, module)
        modules[name] = module
    package = ModuleType('gsplat')
    package.__version__ = 'actual-fixture-version'
    package.DefaultStrategy = modules['fixture_strategy'].DefaultStrategy
    package.rasterization = modules['fixture_rendering'].rasterization
    monkeypatch.setitem(sys.modules, 'gsplat', package)
    monkeypatch.setattr(backend, 'ensure_gsplat_build_env', lambda: None)
    return package, modules


def test_identity_uses_actual_exported_modules_and_file_bytes(fake_gsplat):
    _, modules = fake_gsplat
    result = backend.gsplat_runtime_identity()
    assert result['schema'] == 'activebench_gsplat_runtime_identity_v1'
    assert result['python_executable'] == sys.executable
    assert result['gsplat_version'] == 'actual-fixture-version'
    expected = dict(default_strategy='fixture_strategy', strategy_ops='gsplat.strategy.ops', rendering='fixture_rendering')
    for key, name in expected.items():
        from pathlib import Path
        path = Path(modules[name].__file__).resolve()
        assert result['files'][key] == dict(module=name, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    assert 'cuda_initialized' not in result


def test_hash_drift_fails_before_seed_pointcloud_or_training(fake_gsplat, monkeypatch):
    from pathlib import Path
    _, modules = fake_gsplat
    expected = backend.gsplat_runtime_identity()
    Path(modules['gsplat.strategy.ops'].__file__).write_text('# changed installed implementation\n')
    torch = ModuleType('torch')
    torch.manual_seed = lambda _: pytest.fail('seed reached after implementation identity mismatch')
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setattr(backend, '_initial_point_cloud', lambda *args: pytest.fail('training reached after implementation drift'))
    with pytest.raises(ValueError, match='actual loaded implementation'):
        backend.GsplatVanilla3DGSBackend().reconstruct(None, iterations=3000, seed=0,
                                                     options=dict(runtime_identity=expected))


@pytest.mark.parametrize('frozen', [False, True])
def test_default_none_and_matching_identity_preserve_training_entry(fake_gsplat, monkeypatch, frozen):
    seeds = []
    torch = ModuleType('torch')
    torch.manual_seed = seeds.append
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setattr(backend.np.random, 'seed', lambda _: None)
    monkeypatch.setattr(backend.random, 'seed', lambda _: None)
    class TrainingReached(Exception):
        pass
    def initialize(*args):
        raise TrainingReached()
    monkeypatch.setattr(backend, '_initial_point_cloud', initialize)
    options = dict(runtime_identity=backend.gsplat_runtime_identity()) if frozen else {}
    with pytest.raises(TrainingReached):
        backend.GsplatVanilla3DGSBackend().reconstruct(None, iterations=3000, seed=7, options=options)
    assert seeds == [7]


def test_unattributable_loaded_module_fails_closed(fake_gsplat, monkeypatch):
    _, modules = fake_gsplat
    monkeypatch.delattr(modules['fixture_strategy'], '__file__')
    with pytest.raises(RuntimeError, match='attributable module file'):
        backend.gsplat_runtime_identity()
