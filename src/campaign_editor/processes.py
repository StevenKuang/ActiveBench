"""Environment setup shared by editor jobs and immutable campaign workers."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path


def worker_environment(environ=None, *, import_root):
    """Expose only editor/platform packages to an isolated simulator interpreter.

    A job-local import directory links the actual package directories. Adding a
    service environment's complete site-packages would override the simulator's
    qualified NumPy, Torch and native dependencies. No source files are copied,
    and the interpreter entry and explicitly inherited paths stay untouched.
    """
    env = dict(os.environ if environ is None else environ)
    root = Path(import_root).expanduser().absolute()
    if root.is_symlink():
        raise ValueError('worker import bridge must not be a symlink: ' + str(root))
    root.mkdir(parents=True, exist_ok=True)
    names = ('campaign_editor', 'activebench')
    unexpected = {entry.name for entry in root.iterdir()} - set(names)
    if unexpected:
        raise ValueError('worker import bridge contains unexpected entries: ' + ', '.join(sorted(unexpected)))
    targets = {}
    for name in names:
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            spec = None
        if spec is None:
            continue
        locations = list(spec.submodule_search_locations or ())
        if len(locations) != 1:
            raise ValueError('worker package must have one concrete package directory: ' + name)
        target = Path(locations[0]).resolve(strict=True)
        if not target.is_dir():
            raise ValueError('worker package directory is missing: ' + str(target))
        targets[name] = target
    # Never overwrite existing directories/files, stale links or caller content.
    # Reusing identical links permits repeated checks of the same owned job.
    for name in names:
        entry = root / name
        if entry.exists() or entry.is_symlink():
            if name not in targets or not entry.is_symlink() or entry.resolve() != targets[name]:
                raise ValueError('worker import bridge entry does not match the installed package: ' + str(entry))
    for name, target in targets.items():
        entry = root / name
        if not entry.is_symlink():
            entry.symlink_to(target, target_is_directory=True)
    roots = [str(root)]
    for path in env.get('PYTHONPATH', '').split(os.pathsep):
        if path and path not in roots:
            roots.append(path)
    env['PYTHONPATH'] = os.pathsep.join(roots)
    return env
