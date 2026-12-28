"""Explicit simulator adapter boundary for the campaign authoring application.

The HTTP service and command help can load without ActiveBench or Habitat. A
backend is loaded only when a workspace is opened or a backend command is run.
"""
from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Mapping, Protocol


class BackendUnavailable(ImportError):
    """An optional simulator adapter or one of its dependencies is unavailable."""


class Backend(Protocol):
    name: str
    worker_module: str
    operations: frozenset[str]

    def validate_project(self, project: dict) -> dict: ...
    def validate_request(self, request: dict) -> dict: ...
    def load_project(self, path: Path) -> dict: ...
    # Optional richer file-open contract. Core falls back to load_project for
    # plugins that only support native editable project files. Frozen/imported
    # formats return writable=False and require Save As before any update.
    # Keys: project, path (actual revision source), source_path (user selection),
    # writable, format (adapter-defined descriptive label).
    def import_project(self, path: Path) -> dict: ...
    # Optional ownership guard, called before creating/updating a project file.
    def validate_save_path(self, path: Path) -> None: ...
    # Optional viewer-only asset metadata; explicit source files are registered
    # by the core, without loading a simulator or copying the model.
    def scene_assets(self, project: dict, scene_id: str) -> dict: ...
    # Optional original actor appearance for catalog thumbnails. The core chooses
    # the preset from its catalog; the adapter resolves source files without
    # loading simulator dependencies or changing the editable project.
    def actor_assets(self, project: dict, scene_id: str, kind: str, spec: dict) -> dict: ...
    # Optional actual current-profile models and native gait metadata. The core
    # supplies trusted catalog humanoids; the backend selects actors exclusively
    # from the validated project and returns explicit per-actor errors.
    def actor_instances(self, project: dict, scene_id: str, difficulty: str,
                        trusted_humans: list[dict]) -> dict: ...
    # Optional CPU-only placement correction. Catalog spec is selected by the
    # core; the adapter returns a bound proposal without mutating the document.
    def actor_placement(self, project: dict, scene_id: str, difficulty: str,
                        kind: str, actor_index: int, spec: dict) -> dict: ...
    def export_project(self, project: dict, destination: Path) -> dict: ...
    def build_catalog(self, configs_dir=None, campaign_root=None,
                      dataset_roots=None, catalog_path=None) -> dict: ...
    def select_interpreter(self, request: dict, habitat_python: str,
                           python_by_scene: Mapping[str, str] | None = None,
                           gs_python: str | None = None) -> str: ...
    def requires_gpu(self, request: dict) -> bool: ...


def load_backend(name: str = 'activebench') -> Backend:
    """Load a built-in adapter or an explicitly named ``module:factory`` plugin.

    The plugin factory takes no arguments and returns the same backend contract.
    Neither path is loaded as a side effect of importing the editor core.
    """
    if name == 'activebench':
        module_name, factory_name = 'campaign_editor.backends.activebench.backend', 'ActiveBenchBackend'
    elif isinstance(name, str) and ':' in name:
        module_name, factory_name = name.split(':', 1)
        if not module_name or not factory_name:
            raise ValueError('backend plugins use module:factory')
    else:
        raise ValueError('unknown backend; use activebench or module:factory')
    try:
        factory: Any = getattr(importlib.import_module(module_name), factory_name)
        return factory()
    except (ImportError, AttributeError) as exc:
        hint = ('Install campaign-editor[activebench] in the editor environment, or install the matching '
                'ActiveBench and campaign-editor wheels built by scripts/build_independent_release.py.'
                if name == 'activebench' else 'Install the package providing the selected backend and its dependencies.')
        raise BackendUnavailable('Cannot load campaign editor backend %r: %s. %s' % (name, exc, hint)) from exc
