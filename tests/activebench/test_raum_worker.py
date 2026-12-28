"""CPU-only provenance, exact module selection and unchanged launch contracts."""
import importlib
import json
from pathlib import Path
import sys
import sysconfig
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from activebench.eval import raum_worker as worker


@pytest.fixture
def selection(tmp_path):
    repo = tmp_path/'maintained'
    for relative in worker.REQUIRED_SOURCES:
        target = repo/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('# held '+relative+'\n')
    binary = tmp_path/('raum_dynamics'+sysconfig.get_config_var('EXT_SUFFIX'))
    binary.write_bytes(b'opaque existing binary identity; never dlopened by these unit tests')
    original = Path('/historical/raum-native')/binary.name
    origin = tmp_path/'deployment.json'
    rows = [dict(path=str(original), sha256=worker.digest(binary))]
    rows += [dict(path=str(original.parent/relative), sha256=worker.digest(repo/relative))
             for relative in ('src/uncertainty.cpp', 'src/uncertainty_kernels.cu')]
    origin.write_text(json.dumps(rows))
    manifest = dict(schema=worker.SCHEMA, python_abi='cp%d%d' % sys.version_info[:2],
        module=dict(name='raum_dynamics', path=str(binary), sha256=worker.digest(binary)),
        sources={relative: worker.digest(repo/relative) for relative in worker.REQUIRED_SOURCES},
        origin_receipt=dict(path=str(origin), sha256=worker.digest(origin)),
        origin_binary_path=str(original), rebuilt_in_this_selection=False)
    path = tmp_path/'selection.json'
    path.write_text(json.dumps(manifest))
    return repo, binary, origin, path, manifest


@pytest.mark.parametrize('target', ['manifest', 'binary', 'source', 'origin'])
def test_manifest_binary_sources_and_origin_drift_rejected_before_import(selection, target, monkeypatch):
    repo, binary, origin, path, _ = selection
    frozen = worker.digest(path)
    victim = {'manifest': path, 'binary': binary, 'source': repo/'estimator/dynamics.py', 'origin': origin}[target]
    victim.write_bytes(victim.read_bytes()+b' drift')
    monkeypatch.setattr(worker.importlib, 'import_module', lambda _: pytest.fail('native import before guard'))
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        worker.verify_selection(path, repo, frozen)


def test_rehashed_receipt_still_must_substantiate_real_binary_source(selection):
    repo, _, origin, path, manifest = selection
    origin.write_text(json.dumps([dict(path='invented', sha256='0'*64)]))
    manifest['origin_receipt']['sha256'] = worker.digest(origin)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='does not substantiate'):
        worker.verify_selection(path, repo, worker.digest(path))


def test_exact_extension_preload_preserves_solver_argv_and_maintained_source_roots(selection, monkeypatch, tmp_path):
    repo, binary, _, path, _ = selection
    monkeypatch.setattr(worker, 'MAINTAINED_REPO', repo)
    monkeypatch.setattr(sys, 'path', list(sys.path))
    monkeypatch.setattr(sys, 'argv', ['before-wrapper'])
    monkeypatch.delitem(sys.modules, 'raum_dynamics', raising=False)
    imported = []
    fake_torch = SimpleNamespace(__version__='cpu-contract', version=SimpleNamespace(cuda=None),
                                cuda=SimpleNamespace(is_initialized=lambda: False))
    monkeypatch.setattr(worker.importlib, 'import_module', lambda name: imported.append(name) or fake_torch)
    module = ModuleType('raum_dynamics')
    module.__file__ = str(binary)
    def step():
        """step(..., collect_losses: bool = True)"""
    module.step = step
    def exact_spec(name, actual_path):
        assert imported == ['torch']
        assert name == 'raum_dynamics' and actual_path == str(binary)
        return SimpleNamespace(loader=SimpleNamespace(exec_module=lambda actual: None))
    monkeypatch.setattr(worker.importlib.util, 'spec_from_file_location', exact_spec)
    monkeypatch.setattr(worker.importlib.util, 'module_from_spec', lambda _: module)
    monkeypatch.setattr(worker, 'module_identity', lambda name, **_: dict(available=name!='imu_integrator_cpp',
        module_path=None if name=='imu_integrator_cpp' else '/existing/env/'+name))
    seen = []
    monkeypatch.setattr(worker.runpy, 'run_path', lambda script, **kwargs: seen.append((script, kwargs, list(sys.argv))))
    argv = [str(repo/'reconstruct.py'), '--session', '/original/input', '--output', '/new/native',
            '--final-iterations', '1000', '--seed', '7', '--skip-render-eval']
    receipt = tmp_path/'runtime.json'
    try:
        worker.run_selected(path, repo, receipt, argv, manifest_sha256=worker.digest(path))
        assert seen == [(str(repo/'reconstruct.py'), {'run_name': '__main__'}, argv)]
        assert sys.path[:2] == [str(repo), str(repo/'estimator')]
        assert str(binary.parent) not in sys.path
        provenance = json.loads(receipt.read_text())
        assert provenance['actual_module_path'] == str(binary)
        assert provenance['solver_argv'] == argv and not provenance['rebuilt_in_this_selection']
        assert not provenance['native_imu_available']
    finally:
        sys.modules.pop('raum_dynamics', None)


@pytest.mark.parametrize('selected', [False, True])
def test_backend_default_command_unchanged_and_selection_is_explicit(tmp_path, monkeypatch, selected):
    from activebench.eval import raum_backend as backend
    repo = tmp_path/'repo'
    (repo/'config').mkdir(parents=True)
    (repo/'reconstruct.py').write_text('# entry')
    (repo/'config/rpng_dynamic.yaml').write_text('{}')
    noise = dict(frequency=100., accelerometer_noise_density=.002, gyroscope_noise_density=.002,
                 accelerometer_random_walk=.002, gyroscope_random_walk=.002)
    dataset = SimpleNamespace(imu_metadata=dict(config=noise, source='executed_kinematic_trajectory'),
                              timestamps=np.arange(12)/10, width=640, height=480)
    monkeypatch.setattr(backend, 'select_training_frames', lambda data, _: (data, None))
    monkeypatch.setattr(backend, 'write_raum_inputs', lambda *args, **kwargs: None)
    monkeypatch.setattr(backend, 'RaumNativeReconstruction', lambda native, times, metadata: metadata)
    calls = []
    def run(command, **kwargs):
        if command[0] == 'git':
            return SimpleNamespace(stdout='source-id' if 'rev-parse' in command else '', returncode=0)
        calls.append((command, kwargs))
        solver = command[command.index('--')+1:] if selected else command[1:]
        native = Path(solver[solver.index('--output')+1])
        native.mkdir(parents=True)
        status = dict(status='completed', imu_initialized=True, finite_states=True, finite_gaussians=True,
                      solver_calls=dict(inertial_ba_steps=1))
        (native/'status.json').write_text(json.dumps(status))
        (native/'gaussians.npz').touch()
        np.savez(native/'states.npz', image_size=[480, 640])
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(backend.subprocess, 'run', run)
    options = dict(repo=str(repo), python=sys.executable)
    if selected:
        manifest = tmp_path/'selection.json'
        manifest.write_text('{}')
        options.update(native_manifest=str(manifest), native_manifest_sha256=worker.digest(manifest))
    result = backend.RaumNativeBackend(work_dir=tmp_path/'attempts').reconstruct(dataset, iterations=1000, seed=7, options=options)
    command, kwargs = calls[0]
    assert 'PYTHONPATH' not in kwargs['env']
    assert command[0] == sys.executable
    if selected:
        assert command[1] == str(Path(worker.__file__).resolve())
        solver = command[command.index('--')+1:]
        assert result['native_selection']['manifest_sha256'] == worker.digest(manifest)
    else:
        solver = command[1:]
        assert 'native_selection' not in result
        assert 'raum_worker.py' not in ' '.join(command)
    assert solver[0] == str(repo/'reconstruct.py')
    assert solver[solver.index('--final-iterations')+1:] == ['1000', '--seed', '7', '--buffer', '512', '--skip-render-eval']


def test_backend_requires_frozen_manifest_hash_before_creating_attempt(tmp_path):
    from activebench.eval.raum_backend import RaumNativeBackend
    path = tmp_path/'selection.json'
    path.write_text('{}')
    with pytest.raises(ValueError, match='exact frozen'):
        RaumNativeBackend(work_dir=tmp_path/'attempts').reconstruct(None, iterations=1, seed=0,
            options=dict(native_manifest=str(path)))
    assert not (tmp_path/'attempts').exists()
