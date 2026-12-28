"""Portable project paths: the one place the editor turns a project path value into a local file.

Tracked projects write paths as ``${ACTIVEBENCH_ROOT}/...``, ``${ACTIVEBENCH_DATA}/...``,
``${HABITAT_SIM_ROOT}/...`` or ``${HABITAT_GS_ROOT}/...`` (docs/DEPLOYMENT.md). Expansion follows the
platform exactly (``activebench.configuration.expand_text``: an exported variable wins, the four roots
fall back to ``root_defaults()``, any other unresolved variable raises ``ValueError``). It is applied
only when a file is read, hashed or served; the project text, Save and exports keep the value as
written. Values without ``$`` keep their historical meaning (``~`` expansion only) and never import the
platform, so the application core stays backend independent.
"""
from __future__ import annotations

import os
from pathlib import Path


def is_portable(value) -> bool:
    """True for a project path value that names a variable root (``$VAR`` or ``${VAR}``)."""
    return isinstance(value, (str, os.PathLike)) and '$' in os.fspath(value)


def expand(value) -> str:
    """The local path text of one project path value; raises ValueError for an unresolved variable."""
    text = os.fspath(value)
    if '$' not in text:
        return os.path.expanduser(text)
    from activebench.configuration import expand_text
    return expand_text(text)


def local_path(value, base=None) -> Path:
    """The local file a project path value names (not symlink-resolved). A relative result is joined
    to ``base`` when given, as the caller's own relative-path rule did before."""
    path = Path(expand(value))
    if base is not None and not path.is_absolute():
        path = Path(base) / path
    return path


def expanded_values(value):
    """Expanded copy of a nested project value (string values and mapping keys, as the runtime's
    ``expand_values``) for platform constructors that read files themselves, e.g. ``HumanSpec``."""
    from activebench.configuration import expand_values
    return expand_values(value)


def child_key(parent_key, value):
    """Portable identity text of a file that a portable file declares by a relative path (a template's
    render_asset, a stage's nav_asset, a glTF buffer). None when no portable form exists."""
    if (not is_portable(parent_key) or not isinstance(value, str) or not value
            or Path(value).is_absolute() or value.startswith('~') or '$' in value):
        return None
    return os.path.normpath(os.path.join(os.path.dirname(os.fspath(parent_key)), value))
