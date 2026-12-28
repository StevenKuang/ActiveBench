"""Identity of a packaged file: its sha256, and the digest of its numeric content.

Episodes, campaign documents and scene manifests name packaged files (collision proxies, actor geometry receipts,
campaign documents) by sha256. The public repository publishes some of these files with cleaned metadata: the
paths of the machine they were built on, recorded inside the file, are written in path-root notation
(``${HABITAT_SIM_ROOT}/...``, ``${ACTIVEBENCH_DATA}/...``) or reduced to a file name, and a few notes are reworded.
Their bytes, and so their sha256, differ from the files the paper's flights used; their numeric content does not.

``scenes/cleaned_files.json`` of the checkout lists each such file: its path, the sha256 of the paper's file
(``paper_sha256``, the identity that episodes and plans name), the sha256 of the published file (``sha256``) and
the content digest of both (``content_digest``). Wherever the platform checks a file against a pinned sha256
(``matches``; the collision proxy loader, the campaign editor), the published file is accepted in place of the
paper's file exactly when it is listed for that path with that paper identity, its sha256 is the listed one and
its content digest, recomputed from the file, is the listed one. Any other mismatch is refused as before.

The content digest (``content_digest``) is defined here and nowhere else:

* ``.npz``: every member whose dtype is numeric or boolean (numpy kinds b, i, u, f, c), in order of member name:
  the member name, the dtype (``dtype.str``), the shape and the C-order bytes. String members are not part of it:
  for a collision proxy these are the schema name, the build record ``source`` (where the paths are) and the
  build recipe ``proxyrecipe``.
* ``.json``, ``.yaml``, ``.yml``: every number and boolean of the parsed document, with its position (the keys and
  list indices from the root, mappings in sorted key order): one JSON line ``[position, type, value]`` each.
  Strings are not part of it (paths and notes are strings).

The digest is the sha256 of a header line naming the scheme and the format, followed by those records.
"""
import hashlib
import json
from pathlib import Path

SCHEME = 'activebench_numeric_content_v1'
TABLE = Path('scenes') / 'cleaned_files.json'
TABLE_SCHEMA = 'activebench_cleaned_files_v1'
_NUMERIC_KINDS = 'biufc'


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _numeric_leaves(value, position=()):
    if isinstance(value, dict):
        for key in sorted(value, key=str):
            yield from _numeric_leaves(value[key], position + (str(key),))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _numeric_leaves(item, position + (index,))
    elif isinstance(value, bool):
        yield [list(position), 'bool', value]
    elif isinstance(value, (int, float)):
        yield [list(position), type(value).__name__, value]


def content_digest(path):
    """sha256 of the numeric content of an ``.npz``, ``.json`` or ``.yaml`` file (see the module docstring)."""
    path = Path(path)
    suffix = path.suffix.lower()
    digest = hashlib.sha256()
    if suffix == '.npz':
        import numpy as np
        digest.update(('%s npz\n' % SCHEME).encode())
        with np.load(path, allow_pickle=False) as arrays:
            for name in sorted(arrays.files):
                array = np.asarray(arrays[name])
                if array.dtype.kind not in _NUMERIC_KINDS:
                    continue
                digest.update(json.dumps([name, array.dtype.str, list(array.shape)]).encode() + b'\n')
                digest.update(np.ascontiguousarray(array).tobytes())
        return digest.hexdigest()
    if suffix == '.json':
        document = json.loads(path.read_text())
    elif suffix in ('.yaml', '.yml'):
        import yaml
        document = yaml.safe_load(path.read_text())
    else:
        raise ValueError('no content digest is defined for %s files: %s' % (suffix or 'suffixless', path))
    digest.update(('%s %s\n' % (SCHEME, suffix.lstrip('.'))).encode())
    for leaf in _numeric_leaves(document):
        digest.update(json.dumps(leaf, allow_nan=True).encode() + b'\n')
    return digest.hexdigest()


def _table_for(path):
    """The checkout root and the cleaned-file table that hold ``path``, or (None, None)."""
    resolved = Path(path).resolve()
    for root in resolved.parents:
        table = root / TABLE
        if table.is_file():
            return root, table
    return None, None


def cleaned_entry(path, pinned_sha256, actual_sha256):
    """The table entry under which the file at ``path`` (sha256 ``actual_sha256``) stands for the paper's file
    ``pinned_sha256``, or None. The content digest is not checked here (``matches`` and the proxy loader do)."""
    root, table = _table_for(path)
    if table is None:
        return None
    document = json.loads(table.read_text())
    if document.get('schema') != TABLE_SCHEMA or document.get('content_digest') != SCHEME:
        raise ValueError('unsupported cleaned-file table: %s' % table)
    relative = Path(path).resolve().relative_to(root).as_posix()
    for entry in document['files']:
        if (entry['path'] == relative and entry['paper_sha256'] == pinned_sha256
                and entry['sha256'] == actual_sha256):
            return dict(entry, table=TABLE.as_posix())
    return None


def matches(path, pinned_sha256, actual_sha256=None):
    """Whether the file at ``path`` is the file ``pinned_sha256`` names: the same bytes, or its published version
    with cleaned metadata (listed in the checkout's table, with the listed sha256 and the listed content digest).
    Returns None when it is not, else a record: ``{'sha256': ...}`` for the same bytes, the table entry otherwise."""
    actual = actual_sha256 or file_sha256(path)
    if actual == pinned_sha256:
        return dict(sha256=actual)
    entry = cleaned_entry(path, pinned_sha256, actual)
    if entry is None or content_digest(path) != entry['content_digest']:
        return None
    return entry
