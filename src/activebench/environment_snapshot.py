"""Bounded setup-time provenance; static fingerprints are not ABI qualification."""
import json
import os
from pathlib import Path
import subprocess

MAX_OUTPUT_BYTES = 2 * 1024 * 1024
MAX_SOURCE_FILES = 20000
MAX_SOURCE_BYTES = 512 * 1024 * 1024
SOURCE_SUFFIXES = {'.py', '.pyi', '.c', '.cc', '.cpp', '.cu', '.cuh', '.h', '.hpp',
                   '.yaml', '.yml', '.json', '.toml', '.cfg', '.ini', '.cmake', '.sh'}
EXCLUDED = {'data', 'datasets', 'weights', 'pretrained_models', 'build', 'dist',
            '__pycache__', '.git', '.venv', 'venv', 'node_modules', 'outputs',
            'results', 'logs', 'wandb', 'cache', '.cache', 'checkpoints', 'assets'}

# Executed by the target interpreter, using only the standard library. In
# particular, never import torch or a CUDA extension to identify a file.
PROBE = r'''
import hashlib, importlib.metadata as md, importlib.util, json, pathlib, platform, sys
result = dict(schema='environment_snapshot_v1', executable=sys.executable,
    version=sys.version, prefix=sys.prefix, base_prefix=sys.base_prefix,
    platform=platform.platform(), distributions=[], native_binding_fingerprints=[])
candidates = {}
for dist in md.distributions():
    name = dist.metadata.get('Name', 'unknown')
    result['distributions'].append(dict(name=name, version=dist.version))
    for member in dist.files or []:
        label = str(member)
        if label.endswith('.so') and any(token in label.lower() for token in ('raster', 'knn', 'torch_splines')):
            path = pathlib.Path(dist.locate_file(member))
            candidates[str(path)] = name
# Top-level find_spec does not import the package; explicit modules also cover
# editable/native distributions whose wheel metadata does not enumerate files.
for name in ('diff_gauss', 'diff_gaussian_rasterization', 'diff_gaussian_rasterization_2d',
             'modified_diff_gaussian_rasterization', 'gavis_rasterizer', 'simple_knn', 'torch_splines'):
    try:
        spec = importlib.util.find_spec(name)
        if spec:
            if spec.origin and spec.origin.endswith('.so'):
                candidates[spec.origin] = name
            for location in spec.submodule_search_locations or []:
                for path in pathlib.Path(location).glob('*.so'):
                    candidates[str(path)] = name
    except (ImportError, ValueError, OSError):
        pass
selected = sorted(candidates.items())[:20]
for name, owner in selected:
    path = pathlib.Path(name)
    h = hashlib.sha256()
    try:
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                h.update(block)
        result['native_binding_fingerprints'].append(dict(path=name, owner=owner,
            bytes=path.stat().st_size, sha256=h.hexdigest()))
    except OSError as exc:
        result['native_binding_fingerprints'].append(dict(path=name, owner=owner, error=str(exc)))
result['distributions'].sort(key=lambda item: (item['name'].lower(), item['version']))
result['coverage'] = dict(native_candidate_count=len(candidates), native_file_limit=20,
    native_omitted_count=max(0, len(candidates)-20),
    native_scope='Selected raster/knn/torch_splines shared objects from distribution files and top-level specs; not all binaries, dependencies, build provenance or ABI validation')
print(json.dumps(result, allow_nan=False))
'''


def _run(command, *, timeout_s):
    import selectors
    import time
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='')) as proc:
        chunks = {proc.stdout: bytearray(), proc.stderr: bytearray()}
        deadline = time.monotonic() + timeout_s
        try:
            with selectors.DefaultSelector() as selector:
                for stream in chunks:
                    selector.register(stream, selectors.EVENT_READ)
                while selector.get_map():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError('provenance probe timed out')
                    for key, _ in selector.select(remaining):
                        block = os.read(key.fileobj.fileno(), 65536)
                        if not block:
                            selector.unregister(key.fileobj)
                            continue
                        chunks[key.fileobj].extend(block)
                        if len(chunks[key.fileobj]) > MAX_OUTPUT_BYTES:
                            raise RuntimeError('provenance probe output exceeds 2 MiB limit')
            proc.wait(timeout=max(.001, deadline - time.monotonic()))
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        if proc.returncode:
            raise RuntimeError('provenance probe failed: ' + bytes(chunks[proc.stderr][:4096]).decode(errors='replace'))
        return bytes(chunks[proc.stdout]).decode('utf-8')


def capture_environment(python_exe, *, timeout_s=15):
    """Probe the exact interpreter entry path, retaining venv symlink semantics."""
    entry = os.path.abspath(os.path.expanduser(os.fspath(python_exe)))
    try:
        result = json.loads(_run([entry, '-B', '-c', PROBE], timeout_s=timeout_s))
    except (ValueError, UnicodeError) as exc:
        raise RuntimeError('invalid environment probe JSON') from exc
    if (not isinstance(result, dict) or result.get('schema') != 'environment_snapshot_v1' or
            any(not isinstance(result.get(key), str) for key in
                ('executable', 'version', 'prefix', 'base_prefix', 'platform')) or
            not isinstance(result.get('coverage'), dict) or
            not isinstance(result.get('distributions'), list) or
            not isinstance(result.get('native_binding_fingerprints'), list)):
        raise RuntimeError('invalid environment probe record')
    return dict(result, requested_executable=entry)


def capture_repository(path):
    """Hash bounded source/config files without following source symlinks."""
    import hashlib
    root = Path(os.path.abspath(os.path.expanduser(os.fspath(path))))
    def git(*args):
        return _run(['git', '-C', str(root), *args], timeout_s=15)
    head = git('rev-parse', 'HEAD').strip()
    status = git('status', '--porcelain=v1', '--untracked-files=normal')
    files = git('ls-files', '-z', '--cached', '--others', '--exclude-standard').split('\0')
    hashes, omitted = {}, {}
    total = 0
    for name in sorted(set(files) - {''}):
        relative = Path(name)
        reason = None
        if relative.is_absolute() or '..' in relative.parts:
            reason = 'unsafe_path'
        elif any(part.lower() in EXCLUDED or part.lower().endswith('.egg-info') for part in relative.parts):
            reason = 'excluded_directory'
        elif relative.suffix.lower() not in SOURCE_SUFFIXES and relative.name not in ('CMakeLists.txt', 'Makefile', 'Dockerfile'):
            reason = 'not_source_or_config'
        candidate = root / relative
        if reason is None and any(p.is_symlink() for p in [candidate, *candidate.parents]):
            reason = 'symlink'
        if reason is None and not candidate.is_file():
            reason = 'missing_or_nonfile'
        if reason is None:
            size = candidate.stat().st_size
            if len(hashes) >= MAX_SOURCE_FILES or total + size > MAX_SOURCE_BYTES:
                reason = 'source_limit'
            else:
                h = hashlib.sha256()
                with candidate.open('rb') as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b''):
                        h.update(block)
                hashes[name] = h.hexdigest()
                total += size
        if reason:
            omitted[reason] = omitted.get(reason, 0) + 1
    return dict(schema='repository_snapshot_v1', path=str(root), git_head=head,
                git_status_porcelain=status, source_sha256=hashes,
                coverage=dict(scope='Tracked and untracked nonignored source/config files; excluded data/build/weights and symlinks; not all repository bytes',
                              file_limit=MAX_SOURCE_FILES, byte_limit=MAX_SOURCE_BYTES,
                              hashed_files=len(hashes), hashed_bytes=total, omitted_counts=omitted))
