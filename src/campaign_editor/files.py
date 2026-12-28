"""Backend-neutral editor documents, atomic saves and local file navigation."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile

import yaml


EXTENSIONS = frozenset({'.yaml', '.yml', '.json'})
MAX_DOCUMENT_BYTES = 16 * 1024 * 1024


def _path(value, base=None):
    if not isinstance(value, (str, os.PathLike)) or not str(value).strip():
        raise ValueError('Choose a configuration path')
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() if base is None else base) / path
    return path.resolve()


def _revision(path):
    if path.stat().st_size > MAX_DOCUMENT_BYTES:
        raise ValueError('Configuration exceeds the 16 MiB document limit')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _document_revision(document, content_revision):
    identity = {key: document[key] for key in ('path', 'source_path', 'writable', 'format')}
    return hashlib.sha256((json.dumps(identity, sort_keys=True) + '\n' + content_revision).encode()).hexdigest()


def _write(path, text, *, exclusive=False):
    """Install a complete sibling temporary file; Save As never replaces a file."""
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp', dir=path.parent)
    temporary = Path(temporary)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        if not exclusive and path.exists():
            temporary.chmod(stat.S_IMODE(path.stat().st_mode))
        if exclusive:
            # A hard link publishes the completed file atomically and fails if
            # another process creates this name, including a dangling symlink.
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class DocumentStore:
    """Track one selected file without copying its assets or its configuration."""

    def __init__(self, root, backend, initial):
        self.root = root
        self.backend = backend
        self.session_path = root / '.document.json'
        self.document = None
        self.project = None
        self.warning = None
        if self.session_path.exists():
            try:
                session = json.loads(self.session_path.read_text())
                self.open(session['source_path'], persist=False)
                return
            except (ValueError, KeyError, OSError, TypeError) as exc:
                self.warning = 'Could not reopen the previous configuration; opened the workspace project instead. ' + str(exc)
        path = root / 'project.yaml'
        if not path.exists():
            project = backend.validate_project(initial)
            _write(path, yaml.safe_dump(project, sort_keys=False), exclusive=True)
        warning = self.warning
        # Keep a failed selection pointer available for retry. A subsequent
        # explicit Open/Save/Save As selects a new persisted document.
        self.open(path, persist=warning is None)
        self.warning = warning

    def _read(self, selected):
        path = _path(selected)
        before = _revision(path) if path.is_file() else None
        importer = getattr(self.backend, 'import_project', None)
        try:
            if importer is None:
                result = dict(project=self.backend.load_project(path), path=str(path),
                              source_path=str(path), writable=True, format='project')
            else:
                result = dict(importer(path))
        except yaml.YAMLError as exc:
            raise ValueError('Invalid YAML configuration: ' + str(exc)) from exc
        project = self.backend.validate_project(result['project'])
        actual = _path(result.get('path', path))
        if not actual.is_file():
            raise ValueError('The imported configuration has no source file: ' + str(actual))
        revision = _revision(actual)
        if actual == path and before != revision:
            raise ValueError('The configuration changed while opening it; retry Open')
        document = dict(path=str(actual), source_path=str(_path(result.get('source_path', path))),
                        writable=bool(result.get('writable', True)),
                        format=str(result.get('format', 'project')))
        document['revision'] = _document_revision(document, revision)
        return project, document

    def _persist(self):
        _write(self.session_path, json.dumps(dict(source_path=self.document['source_path']), indent=2) + '\n')

    def payload(self):
        result = dict(project=copy.deepcopy(self.project), document=copy.deepcopy(self.document))
        if self.warning:
            result['document_warning'] = self.warning
        return result

    def open(self, path, *, persist=True):
        # Validate before switching; failed opens preserve the selected draft.
        project, document = self._read(_path(path, self.path.parent if self.document else self.root))
        if persist:
            previous = self.project, self.document
            self.project, self.document = project, document
            try:
                self._persist()
            except Exception:
                self.project, self.document = previous
                raise
        else:
            self.project, self.document = project, document
        self.warning = None
        return self.payload()

    @property
    def path(self):
        return Path(self.document['path'])

    def reload(self):
        self.project, self.document = self._read(self.document['source_path'])
        return self.payload()

    def save(self, project, revision=None):
        project = self.backend.validate_project(project)
        if not self.document['writable']:
            raise ValueError('This configuration is an imported source; use Save As to create an editable project')
        validate_destination = getattr(self.backend, 'validate_save_path', None)
        if validate_destination is not None:
            validate_destination(self.path)
        current = _document_revision(self.document, _revision(self.path))
        if current != self.document['revision'] or (revision is not None and revision != current):
            raise ValueError('The configuration changed on disk. Reload it or use Save As to preserve your edits')
        text = (json.dumps(project, indent=2, allow_nan=False) + '\n' if self.path.suffix.lower() == '.json'
                else yaml.safe_dump(project, sort_keys=False))
        _write(self.path, text)
        self.project = project
        self.document['revision'] = _document_revision(self.document, _revision(self.path))
        self._persist()
        self.warning = None
        return dict(path=str(self.path), **self.payload())

    def save_as(self, project, path):
        project = self.backend.validate_project(project)
        if not isinstance(path, (str, os.PathLike)) or not str(path).strip():
            raise ValueError('Choose a configuration path')
        chosen = Path(path).expanduser()
        if not chosen.is_absolute():
            chosen = self.path.parent / chosen
        if chosen.exists() or chosen.is_symlink():
            raise ValueError('The destination already exists. Open it to update it or choose a new filename')
        path = _path(chosen)
        if path.suffix.lower() not in EXTENSIONS:
            raise ValueError('Save As requires a .yaml, .yml or .json filename')
        if not path.parent.is_dir():
            raise ValueError('The destination directory does not exist: ' + str(path.parent))
        validate_destination = getattr(self.backend, 'validate_save_path', None)
        if validate_destination is not None:
            validate_destination(path)
        text = (json.dumps(project, indent=2, allow_nan=False) + '\n' if path.suffix.lower() == '.json'
                else yaml.safe_dump(project, sort_keys=False))
        try:
            _write(path, text, exclusive=True)
        except FileExistsError as exc:
            raise ValueError('The destination already exists. Open it to update it or choose a new filename') from exc
        # Saving an imported project as a native document must be recognized by
        # its backend; the source campaign remains untouched.
        return dict(path=str(path), **self.open(path))

    def list_files(self, path=None):
        folder = _path(path, self.path.parent) if path else self.path.parent
        if not folder.is_dir():
            raise ValueError('Choose a directory: ' + str(folder))
        entries = []
        with os.scandir(folder) as listing:
            for entry in listing:
                try:
                    directory = entry.is_dir()
                    if directory or (entry.is_file() and Path(entry.name).suffix.lower() in EXTENSIONS):
                        entries.append(dict(name=entry.name, path=str(folder / entry.name), directory=directory))
                except OSError:
                    continue
        entries.sort(key=lambda item: (not item['directory'], item['name'].casefold(), item['name']))
        roots = []
        for name, root in [('Current document', self.path.parent), ('Workspace', self.root), ('Working directory', Path.cwd())]:
            if not any(item['path'] == str(root) for item in roots):
                roots.append(dict(name=name, path=str(root)))
        return dict(path=str(folder), parent=str(folder.parent) if folder.parent != folder else None,
                    entries=entries[:500], truncated=len(entries) > 500, roots=roots)
