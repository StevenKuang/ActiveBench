"""Expose application packages without importing another environment's ABI stack."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from campaign_editor.processes import worker_environment


def _package(root, name, source):
    folder = root / name
    folder.mkdir(parents=True)
    (folder/'__init__.py').write_text(source)
    return folder


def test_import_bridge_preserves_simulator_dependencies(tmp_path, monkeypatch):
    editor_site = tmp_path/'editor-env'/'site-packages'
    platform_site = tmp_path/'platform-env'/'site-packages'
    editor = _package(editor_site, 'campaign_editor', "VALUE = 'editor'\n")
    platform = _package(platform_site, 'activebench', "VALUE = 'platform'\n")
    # A foreign environment must never replace the simulator's actual NumPy.
    for site in (editor_site, platform_site):
        _package(site, 'numpy', "raise RuntimeError('foreign environment NumPy loaded')\n")
    inherited = tmp_path/'explicit-path'
    _package(inherited, 'inherited_probe', 'VALUE = 123\n')
    actual_find_spec = importlib.util.find_spec
    specs = {name: importlib.util.spec_from_file_location(name, folder/'__init__.py',
                submodule_search_locations=[str(folder)])
             for name, folder in [('campaign_editor', editor), ('activebench', platform)]}
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: specs.get(name) if name in specs else actual_find_spec(name))
    bridge = tmp_path/'job'/'python-packages'
    original = dict(os.environ, PYTHONPATH=str(inherited))
    env = worker_environment(original, import_root=bridge)
    assert original['PYTHONPATH'] == str(inherited)
    assert env['PYTHONPATH'].split(os.pathsep) == [str(bridge), str(inherited)]
    assert editor_site not in map(Path, env['PYTHONPATH'].split(os.pathsep))
    assert platform_site not in map(Path, env['PYTHONPATH'].split(os.pathsep))
    assert {p.name for p in bridge.iterdir()} == {'campaign_editor', 'activebench'}
    assert (bridge/'campaign_editor').resolve() == editor
    assert (bridge/'activebench').resolve() == platform
    code = ('import campaign_editor,activebench,inherited_probe,numpy,json; '
            'print(json.dumps(dict(editor=campaign_editor.VALUE, platform=activebench.VALUE, '
            'inherited=inherited_probe.VALUE, numpy=numpy.__file__)))')
    child = subprocess.run([sys.executable, '-c', code], env=env, cwd=tmp_path,
                           capture_output=True, text=True, check=True, timeout=20)
    result = json.loads(child.stdout)
    assert result['editor'] == 'editor' and result['platform'] == 'platform'
    assert result['inherited'] == 123
    assert Path(result['numpy']).resolve() == Path(actual_find_spec('numpy').origin).resolve()


def test_source_bridge_is_lazy_idempotent_and_does_not_overwrite(tmp_path, monkeypatch):
    actual_find_spec = importlib.util.find_spec
    editor_spec = actual_find_spec('campaign_editor')
    calls = []
    def discover(name):
        calls.append(name)
        if name == 'activebench':
            raise ModuleNotFoundError('optional platform not installed')
        return editor_spec
    monkeypatch.setattr(importlib.util, 'find_spec', discover)
    bridge = tmp_path/'python-packages'
    first = worker_environment({}, import_root=bridge)
    assert set(calls) == {'campaign_editor', 'activebench'}
    assert {p.name for p in bridge.iterdir()} == {'campaign_editor'}
    assert (bridge/'campaign_editor').resolve() == Path(editor_spec.submodule_search_locations[0]).resolve()
    assert worker_environment({}, import_root=bridge) == first
    with pytest.raises(TypeError):
        worker_environment({})
    foreign = tmp_path/'foreign'
    foreign.mkdir()
    (foreign/'evidence.txt').write_text('preserve me')
    (bridge/'activebench').symlink_to(foreign, target_is_directory=True)
    with pytest.raises(ValueError, match='does not match'):
        worker_environment({}, import_root=bridge)
    assert (foreign/'evidence.txt').read_text() == 'preserve me'
    root_link = tmp_path/'root-link'
    root_link.symlink_to(foreign, target_is_directory=True)
    with pytest.raises(ValueError, match='must not be a symlink'):
        worker_environment({}, import_root=root_link)
    (bridge/'activebench').unlink()
    (bridge/'unexpected.py').write_text('preserve me too')
    with pytest.raises(ValueError, match='unexpected entries'):
        worker_environment({}, import_root=bridge)
    assert (bridge/'unexpected.py').read_text() == 'preserve me too'
