"""Explicit, guarded selection of an existing Estimator dynamics binary.

This does not rebuild/install extensions or redirect Python source to a sibling
checkout. The original reconstruct argv and estimator algorithms stay intact.
"""
import argparse
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import runpy
import sys
import sysconfig

SCHEMA = 'activebench_raum_native_selection_v1'
REQUIRED_SOURCES = {'reconstruct.py', 'estimator/dynamics.py', 'setup_dynamics.py',
                    'src/uncertainty.cpp', 'src/uncertainty_kernels.cu'}
MAINTAINED_REPO = Path(__file__).resolve().parents[3] / 'native'


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_selection(manifest_path, repo, manifest_sha256):
    """Validate identities before importing torch or any selected extension."""
    manifest_path, repo = Path(manifest_path).resolve(strict=True), Path(repo).resolve(strict=True)
    require(digest(manifest_path) == manifest_sha256, 'Estimator native selection manifest SHA256 mismatch')
    manifest = json.loads(manifest_path.read_text())
    require(manifest.get('schema') == SCHEMA, 'unknown Estimator native selection schema')
    require(manifest.get('python_abi') == 'cp%d%d' % sys.version_info[:2], 'selected Estimator Python ABI mismatch')
    require(manifest.get('rebuilt_in_this_selection') is False, 'existing binary selection must not claim a rebuild')
    module = manifest.get('module', {})
    require(module.get('name') == 'raum_dynamics', 'only raum_dynamics may be explicitly selected')
    binary = Path(module['path']).expanduser().resolve(strict=True)
    require(binary.name == 'raum_dynamics'+sysconfig.get_config_var('EXT_SUFFIX'), 'selected Estimator extension suffix mismatch')
    require(digest(binary) == module.get('sha256'), 'selected Estimator binary SHA256 mismatch')
    sources = manifest.get('sources', {})
    require(REQUIRED_SOURCES <= set(sources), 'native selection omits required current source hashes')
    for relative, expected in sources.items():
        path = (repo / relative).resolve(strict=True)
        require(not Path(relative).is_absolute() and path.is_relative_to(repo), 'source guard must remain within maintained fork')
        require(digest(path) == expected, 'maintained Estimator source SHA256 mismatch: '+relative)
    origin = manifest.get('origin_receipt', {})
    origin_path = Path(origin['path']).expanduser().resolve(strict=True)
    require(digest(origin_path) == origin.get('sha256'), 'Estimator origin receipt SHA256 mismatch')
    rows = json.loads(origin_path.read_text())
    require(isinstance(rows, list), 'Estimator origin deployment receipt must be an item list')
    original_binary = Path(manifest['origin_binary_path'])
    require(original_binary.is_absolute(), 'original binary build/deployment path must be explicit')
    expected_origins = {str(original_binary): module['sha256']}
    for source in ('src/uncertainty.cpp', 'src/uncertainty_kernels.cu'):
        expected_origins[str(original_binary.parent / source)] = sources[source]
    for path, expected in expected_origins.items():
        require(any(row.get('path') == path and row.get('sha256') == expected for row in rows),
                'origin receipt does not substantiate selected binary/source: '+path)
    return manifest, dict(manifest_path=str(manifest_path), manifest_sha256=digest(manifest_path),
        module_path=str(binary), module_sha256=module['sha256'], source_hashes=dict(sources),
        origin_receipt_path=str(origin_path), origin_receipt_sha256=origin['sha256'],
        origin_binary_path=str(original_binary), rebuilt_in_this_selection=False)


def module_identity(name, *, optional=False):
    spec = importlib.util.find_spec(name)
    if spec is None:
        if optional:
            return dict(available=False, module_path=None, scope='before_reconstruct')
        raise ImportError('required native runtime module unavailable: '+name)
    module = importlib.import_module(name)
    path = Path(module.__file__).resolve(strict=True)
    return dict(available=True, module_path=str(path), sha256=digest(path), scope='before_reconstruct')


def run_selected(manifest_path, repo, provenance_path, solver_argv, *, manifest_sha256):
    repo = Path(repo).resolve(strict=True)
    require(repo == MAINTAINED_REPO.resolve(), 'guarded selection requires the maintained Estimator fork')
    require(solver_argv and Path(solver_argv[0]).resolve() == repo/'reconstruct.py',
            'selected launch must preserve the maintained reconstruct.py entrypoint')
    manifest, record = verify_selection(manifest_path, repo, manifest_sha256)
    provenance_path = Path(provenance_path)
    require(not provenance_path.exists(), 'native runtime provenance already exists')
    require('raum_dynamics' not in sys.modules, 'selected dynamics requires a fresh process')
    # Only current maintained Python roots enter sys.path. Never add the old
    # binary/source directory, even when its extension has a matching basename.
    sys.path[:0] = [str(repo), str(repo/'estimator')]
    torch = importlib.import_module('torch')
    spec = importlib.util.spec_from_file_location('raum_dynamics', record['module_path'])
    require(spec is not None and spec.loader is not None, 'selected dynamics loader unavailable')
    module = importlib.util.module_from_spec(spec)
    sys.modules['raum_dynamics'] = module
    spec.loader.exec_module(module)
    require(Path(module.__file__).resolve() == Path(record['module_path']), 'actual dynamics module origin mismatch')
    require(digest(module.__file__) == record['module_sha256'], 'live dynamics binary SHA256 mismatch')
    require('collect_losses' in (getattr(module.step, '__doc__', '') or ''), 'selected dynamics API omits collect_losses')
    dependencies = {name: module_identity(name, optional=name == 'imu_integrator_cpp')
                    for name in ('raum_backends', 'lietorch', 'lietorch_backends', 'imu_integrator_cpp')}
    record.update(schema=SCHEMA, python_executable=sys.executable,
        python_version=sys.version, torch_version=torch.__version__, torch_compiled_cuda=torch.version.cuda,
        actual_module_path=str(Path(module.__file__).resolve()), actual_step_signature=module.step.__doc__,
        dependencies=dependencies, solver_argv=list(solver_argv),
        maintained_python_roots=[str(repo), str(repo/'estimator')],
        native_imu_available=dependencies['imu_integrator_cpp']['available'],
        native_imu_selection='unchanged existing import resolution; no corrected-exposure override',
        cuda_initialized_before_solver=torch.cuda.is_initialized())
    provenance_path.parent.mkdir(parents=True, exist_ok=True)
    with provenance_path.open('x') as handle:
        json.dump(record, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps(dict(event='raum_native_selection_verified', module_path=record['actual_module_path'],
                         module_sha256=record['module_sha256'], provenance=str(provenance_path))), flush=True)
    sys.argv = list(solver_argv)
    runpy.run_path(str(repo/'reconstruct.py'), run_name='__main__')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-manifest', required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--repo', required=True)
    parser.add_argument('--provenance', required=True)
    parser.add_argument('solver_argv', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    solver = args.solver_argv[1:] if args.solver_argv[:1] == ['--'] else args.solver_argv
    run_selected(args.native_manifest, args.repo, args.provenance, solver,
                 manifest_sha256=args.manifest_sha256)


if __name__ == '__main__':
    main()
