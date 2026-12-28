"""ActiveBench-specific project and isolated simulator adapter."""
from __future__ import annotations

from pathlib import Path


class ActiveBenchBackend:
    name = 'activebench'
    worker_module = 'campaign_editor.backends.activebench.worker'
    operations = frozenset({'geometry', 'motion', 'preview', 'validate', 'sample_uniform',
                            'sample_regional', 'measure_regional', 'prepare_references',
                            'prepare_collision', 'editable_path'})

    def __init__(self):
        # Keep platform imports out of the editor application's import graph.
        from . import catalog, document
        self._catalog, self._document = catalog, document

    def validate_project(self, project):
        return self._document.validate_project(project)

    def validate_request(self, request):
        if request.get('operation') not in self.operations:
            raise ValueError('unsupported editor operation')
        request['project'] = self.validate_project(request['project'])
        if request.get('scene_id') not in {s['id'] for s in request['project']['scenes']}:
            raise ValueError('unknown scene')
        if request.get('difficulty', 'd1') not in ('d0', 'd1', 'd2', 'd3'):
            raise ValueError('unknown difficulty')
        if request['operation'] == 'measure_regional':
            scene = next(s for s in request['project']['scenes'] if s['id'] == request['scene_id'])
            if not scene['evaluation']['regional']['views']:
                raise ValueError('Generate or add regional cameras before measuring existing views')
        return request

    def load_project(self, path):
        return self._document.load_project(path)

    def import_project(self, path):
        return self._document.import_project(path)

    def validate_save_path(self, path):
        self._document.validate_save_path(path)

    def export_project(self, project, destination):
        return self._document.export_project(project, destination)

    def scene_assets(self, project, scene_id):
        from .assets import scene_assets
        return scene_assets(self.validate_project(project), scene_id)

    def actor_assets(self, project, scene_id, kind, spec):
        from .actor_assets import actor_assets
        return actor_assets(self.validate_project(project), scene_id, kind, spec)

    def actor_instances(self, project, scene_id, difficulty, trusted_humans=()):
        from .actor_instances import actor_instances
        return actor_instances(self.validate_project(project), scene_id, difficulty, trusted_humans)

    def actor_placement(self, project, scene_id, difficulty, kind, actor_index, spec):
        from .actor_placement import actor_placement
        return actor_placement(self.validate_project(project), scene_id, difficulty, kind, actor_index, spec)

    def build_catalog(self, configs_dir=None, campaign_root=None, dataset_roots=None, catalog_path=None):
        return self._catalog.build_catalog(configs_dir, campaign_root, dataset_roots, catalog_path)

    def select_interpreter(self, request, habitat_python, python_by_scene=None, gs_python=None):
        scene = next(s for s in request['project']['scenes'] if s['id'] == request['scene_id'])
        scene_path = scene['config']['habitat']['scene_path']
        default = gs_python if gs_python and scene_path.endswith('.gs.ply') else habitat_python
        # Preserve the qualified virtual environment entry rather than resolving symlinks.
        return str(Path((python_by_scene or {}).get(request['scene_id'], default)).expanduser().absolute())

    def requires_gpu(self, request):
        operation = request['operation']
        if operation in ('editable_path', 'motion'):
            return False
        if operation == 'geometry':
            from campaign_editor.paths import local_path
            scene = next(s for s in request['project']['scenes'] if s['id'] == request['scene_id'])
            try:
                return not local_path(scene['config']['habitat']['scene_path']).is_file()
            except ValueError:  # unresolved variable: only the simulator could still resolve a handle
                return True
        return True
