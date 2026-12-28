import os
from pathlib import Path
import subprocess
import sys
import venv

import pytest

from activebench.environment_snapshot import capture_environment, capture_repository


def git(root, *args):
    return subprocess.run(['git', '-C', str(root), *args], check=True, capture_output=True)


def test_repository_dirty_untracked_and_exclusions(tmp_path):
    git(tmp_path, 'init')
    (tmp_path / 'method.py').write_text('initial = 1\n')
    git(tmp_path, 'add', 'method.py')
    git(tmp_path, '-c', 'user.name=Test', '-c', 'user.email=test@example.org', 'commit', '-m', 'initial')
    first = capture_repository(tmp_path)
    (tmp_path / 'method.py').write_text('initial = 2\n')
    (tmp_path / 'new.cu').write_text('native source')
    (tmp_path / 'weights').mkdir()
    (tmp_path / 'weights' / 'config.json').write_text('{}')
    (tmp_path / 'linked.py').symlink_to(tmp_path / 'method.py')
    second = capture_repository(tmp_path)
    assert first['git_head'] == second['git_head']
    assert first['source_sha256']['method.py'] != second['source_sha256']['method.py']
    assert 'new.cu' in second['source_sha256']
    assert 'linked.py' not in second['source_sha256']
    assert 'weights/config.json' not in second['source_sha256']
    assert second['coverage']['omitted_counts']['symlink'] == 1
    assert 'method.py' in second['git_status_porcelain']


def test_venv_entry_preserved(tmp_path):
    root = tmp_path / 'venv'
    venv.EnvBuilder(with_pip=False, symlinks=True).create(root)
    entry = root / 'bin/python'
    result = capture_environment(entry)
    assert result['requested_executable'] == str(entry)
    assert result['prefix'] == str(root)
    assert result['executable'] == str(entry)
    assert result['coverage']['native_file_limit'] == 20


def executable(tmp_path, body):
    path = tmp_path / 'probe'
    path.write_text('#!' + sys.executable + '\n' + body)
    path.chmod(0o700)
    return path


def test_timeout(tmp_path):
    entry = executable(tmp_path, 'import time; time.sleep(2)\n')
    with pytest.raises(TimeoutError):
        capture_environment(entry, timeout_s=.05)


@pytest.mark.parametrize('body', ["print('not json')", "print('{}')", "print('[]')",
                                      "print('x' * (3 * 1024 * 1024))"])
def test_reject_invalid_or_excessive_probe(tmp_path, body):
    with pytest.raises(RuntimeError):
        capture_environment(executable(tmp_path, body))


def test_native_spec_fingerprint_does_not_import_package(tmp_path, monkeypatch):
    package = tmp_path / 'gavis_rasterizer'
    package.mkdir()
    (package / '__init__.py').write_text("raise RuntimeError('package must not import')")
    binary = package / '_C.so'
    binary.write_bytes(b'static binding fingerprint')
    monkeypatch.setenv('PYTHONPATH', str(tmp_path))
    result = capture_environment(sys.executable, timeout_s=30)
    records = [r for r in result['native_binding_fingerprints'] if r['path'] == str(binary)]
    assert records and records[0]['bytes'] == binary.stat().st_size
    assert len(records[0]['sha256']) == 64
