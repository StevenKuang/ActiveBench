"""Locate platform resources in a checkout or an independent installation."""
from pathlib import Path


def resource_path(relative):
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('platform resource must be a relative path inside its resource root')
    package = Path(__file__).resolve().parent
    for root in (package.parent.parent, package / '_release_resources'):
        path = root / relative
        if path.is_file():
            return path
    raise FileNotFoundError('ActiveBench resource is missing: ' + str(relative))
