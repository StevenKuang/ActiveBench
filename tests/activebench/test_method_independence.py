"""ActiveBench does not depend on a method package.

The platform flies its own baselines with no method package installed, and it never names one: a method that lives
in its own distribution registers itself (``activebench.method_packages``). These tests fail when a platform file
imports the reference method's package again, by statement, by string or by program text.

1. Static: no file under ``src/activebench`` or ``src/campaign_editor`` imports ``raum`` or reaches into
   ``activebenchcontrib`` directly, and no string names the package as a module: a dotted module path
   (``'raum.agent'``), program text that imports it, a path into its sources, or ``'raum'`` handed to an import
   function. The bare string ``'raum'`` is the method's registry key, which the platform's rules for RAUM's
   campaign cells name (the package and the key share the name since 2026-12-04). Comments and docstrings may
   mention it. Adapter directories that a checkout adds next to the released adapters (a leading underscore,
   ``activebench.adapters.__path__``) are not part of the released platform and are not read here.
2. Runtime, in a fresh interpreter where the method package cannot be imported: every platform module that this
   interpreter can import is imported, the registry is listed, the light agents are built, and no import of the
   method package is attempted. Run twice: with the registration namespace absent as well (the platform alone),
   and with it present where this checkout has one (registration must stay lazy).
"""
import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
PLATFORM_PACKAGES = ('activebench', 'campaign_editor')
METHOD_PACKAGE = 'raum'
NAMESPACE = 'activebenchcontrib'


def added_directory(parts):
    """A directory a checkout added next to the released modules: one leading underscore (not a dunder name)."""
    return any(part.startswith('_') and not part.startswith('__') for part in parts[:-1])


def platform_files():
    for package in PLATFORM_PACKAGES:
        for path in sorted((SRC / package).rglob('*.py')):
            if not added_directory(path.relative_to(SRC).parts):
                yield path


def docstrings(tree):
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) \
                    and isinstance(first.value.value, str):
                found.add(id(first.value))
    return found


IMPORT_FUNCTIONS = {'import_module', '__import__', 'find_spec', 'find_loader', 'spec_from_file_location'}


def names_module(value):
    """A string that names the method package as a module (not the registry key ``raum`` on its own)."""
    package = re.escape(METHOD_PACKAGE)
    return bool(re.search(r'(^|[\s\'"(])%s\.[A-Za-z_]|\b(import|from)\s+%s\b|\bsrc/%s\b|%s' % (
        package, package, package, re.escape(NAMESPACE)), value))


def import_arguments(tree):
    """ids of string constants handed to an import function (importlib.import_module('raum'), __import__...)."""
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, 'id', '')
            if name in IMPORT_FUNCTIONS:
                found.update(id(arg) for arg in node.args)
    return found


def references(path):
    """(line, kind, text) for every import of, and every string naming, the method package or its namespace."""
    tree = ast.parse(path.read_text(), filename=str(path))
    documentation = docstrings(tree)
    imported = import_arguments(tree)
    forbidden = (METHOD_PACKAGE, NAMESPACE)
    rows = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split('.')[0] in forbidden:
                    rows.append((node.lineno, 'import', alias.name))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if node.module.split('.')[0] in forbidden:
                rows.append((node.lineno, 'import', node.module))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in documentation:
            if names_module(node.value) or (id(node) in imported and node.value.split('.')[0] in forbidden):
                rows.append((node.lineno, 'string', node.value.strip().splitlines()[0][:100]))
    return rows


def test_no_platform_file_imports_or_names_the_method_package():
    found = {}
    for path in platform_files():
        rows = references(path)
        if path == SRC / 'activebench' / 'method_packages.py':
            # the discovery itself: it may hold the namespace's name, and nothing of a method
            rows = [row for row in rows if names_module(row[2].replace(NAMESPACE, ''))]
        if rows:
            found[path.relative_to(ROOT).as_posix()] = rows
    assert not found, 'platform files depend on the method package:\n' + json.dumps(found, indent=1)


PROBE = r'''
import importlib, json, sys
from pathlib import Path

src, block_namespace = Path(sys.argv[1]), sys.argv[2] == 'absent'
METHOD, NAMESPACE = 'raum', 'activebenchcontrib'
requested = []


class Absent:
    """The method package (and, for the platform alone, the registration namespace) does not exist here."""
    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split('.')[0]
        if top == METHOD or (block_namespace and top == NAMESPACE):
            requested.append(fullname)
            raise ModuleNotFoundError('No module named %r' % fullname, name=fullname)
        return None


sys.meta_path.insert(0, Absent())
imported, unavailable = [], {}
for package in ('activebench', 'campaign_editor'):
    for path in sorted((src / package).rglob('*.py')):
        parts = path.relative_to(src).with_suffix('').parts
        if parts[-1] == '__main__' or any(part.startswith('_') and not part.startswith('__') for part in parts[:-1]):
            continue
        name = '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)
        try:
            importlib.import_module(name)
            imported.append(name)
        except ImportError as error:
            missing = getattr(error, 'name', None) or ''
            if missing.split('.')[0] in (METHOD, NAMESPACE):
                raise
            unavailable[name] = missing or str(error)[:80]

from activebench import method_packages, registry, terminal_persistence
from activebench.plugins import FACTORY_INPUT_POLICY, adapt_agent

declared = method_packages.registration()
agents = registry.available_agents()
built = [type(registry.build_agent('random', {})).__name__]
built.append(type(registry.build_agent('random', {'scene_bbox': [[0, 0, 0], [1, 1, 1]]},
                                       factory_input_policy=FACTORY_INPUT_POLICY)).__name__)


class Foreign:
    class Record:
        pass

    def info(self):
        return self.Record()


try:
    adapt_agent(Foreign())
    foreign = 'accepted'
except TypeError:
    foreign = 'refused'
cell = {'identity_data': {'method': {'agent': 'raum', 'options': {'persistence_policy': 'end_of_run'}}}}
print(json.dumps({
    'imported': len(imported), 'unavailable': unavailable, 'requested': requested,
    'declared_modules': declared.modules, 'declared_methods': sorted(declared.methods),
    'agents': agents, 'built': built, 'foreign_record': foreign,
    'checkpoint_required': terminal_persistence.required(cell),
    'method_modules_loaded': sorted(name for name in sys.modules if name.split('.')[0] == METHOD)}))
'''


def probe(namespace):
    environment = dict(os.environ, PYTHONPATH=str(SRC), PYTHONDONTWRITEBYTECODE='1')
    result = subprocess.run([sys.executable, '-c', PROBE, str(SRC), namespace], env=environment, cwd=str(ROOT),
                            text=True, capture_output=True, timeout=300)
    assert result.returncode == 0, result.stderr[-3000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


RELEASED = ['activegamer-adapter-v2', 'activegs-native-loop-v1', 'fisherrf-public-api-v1', 'gavis-public-api-v1',
            'magician-adapter-v3', 'r3con-pano-native-loop-v1', 'random', 'random-public-v1', 'trace']


def literal_names(module, assignment):
    tree = ast.parse((SRC / 'activebench' / module).read_text())
    for node in tree.body:
        target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0] if isinstance(node, ast.Assign) \
            else None
        if isinstance(target, ast.Name) and target.id == assignment:
            return sorted(ast.literal_eval(key) for key in node.value.keys)
    raise AssertionError('registry literal not found')


def literal_registry_names():
    """The names this checkout registers by itself: the released entries, and those of a module
    ``activebench.registry_archive`` where the checkout carries one (the registry merges it)."""
    names = literal_names('registry.py', '_REGISTRY')
    assert names == RELEASED
    if (SRC / 'activebench' / 'registry_archive.py').is_file():
        names = sorted(names + literal_names('registry_archive.py', 'ENTRIES'))
    return names


def test_the_platform_alone_imports_lists_and_builds_without_asking_for_a_method_package():
    report = probe('absent')
    assert report['imported'] > 150, report['unavailable']
    # the discovery asks once for the namespace and for nothing of a method
    assert report['requested'] == [NAMESPACE]
    assert report['method_modules_loaded'] == []
    assert report['declared_modules'] == [] and report['declared_methods'] == []
    assert report['agents'] == literal_registry_names()
    assert 'raum' not in report['agents']
    assert report['built'] == ['RandomAgent', 'RandomAgent']
    assert report['foreign_record'] == 'refused'
    assert report['checkpoint_required'] is False
    # modules this interpreter cannot import miss a third-party dependency, never a method package
    assert not [name for name, missing in report['unavailable'].items()
                if missing.split('.')[0] in (METHOD_PACKAGE, NAMESPACE)]


def test_a_registered_method_package_stays_unimported_until_its_factory_runs():
    if not (SRC / NAMESPACE).is_dir():
        pytest.skip('this tree has no method registration (the platform alone)')
    report = probe('present')
    assert report['requested'] == [] and report['method_modules_loaded'] == []
    assert report['declared_modules'] and report['declared_methods']
    assert report['agents'] == sorted(set(literal_registry_names()) | set(report['declared_methods']))
    assert report['built'] == ['RandomAgent', 'RandomAgent']
    assert report['foreign_record'] == 'refused'
