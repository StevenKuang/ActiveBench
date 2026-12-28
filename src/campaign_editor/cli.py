"""Launch the local campaign editor or operate an exported campaign."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys
import webbrowser

from campaign_editor.backend import BackendUnavailable, load_backend

# Tracked ActiveBench default campaign (source checkout). A NEW workspace starts from a copy of it
# unless --project or --starter-project is given; existing workspaces keep their selected document.
DEFAULT_PROJECT = Path(__file__).resolve().parents[2] / 'configs' / 'campaign' / 'default.yaml'


def _parser():
    parser = argparse.ArgumentParser(description=__doc__,
        epilog='Exported ActiveBench campaigns: campaign-editor campaign --help')
    parser.add_argument('--backend', default='activebench', help='activebench or an installed module:factory adapter')
    parser.add_argument('--workspace', type=Path, required=True, help='drafts, small preview jobs and immutable exports')
    parser.add_argument('--project', type=Path, help='import a saved project into a NEW workspace '
                        '(default for the activebench backend: configs/campaign/default.yaml when present)')
    parser.add_argument('--starter-project', action='store_true',
                        help='start a NEW workspace from the discovered-scene starter instead of the default campaign')
    parser.add_argument('--configs-dir', type=Path, action='append')
    parser.add_argument('--campaign-root', type=Path, action='append')
    parser.add_argument('--dataset-root', type=Path, action='append')
    parser.add_argument('--habitat-python', default=str(Path.home()/'.venvs/habitat-ros312/bin/python'))
    parser.add_argument('--gs-python', help='separate Habitat-GS interpreter for Gaussian stages')
    parser.add_argument('--habitat-python-by-scene', type=json.loads, default={})
    parser.add_argument('--port', type=int, default=8770)
    parser.add_argument('--open', action='store_true')
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = _parser()
    if argv and argv[0] == 'campaign':
        try:
            load_backend('activebench')
            return importlib.import_module('campaign_editor.backends.activebench.campaign').main(argv[1:])
        except BackendUnavailable as exc:
            parser.error(str(exc))
    if argv and argv[0] == 'serve':
        argv.pop(0)
    args = parser.parse_args(argv)
    try:
        backend = load_backend(args.backend)
        catalog = backend.build_catalog(args.configs_dir, args.campaign_root, args.dataset_root)
        if args.project:
            if (args.workspace/'project.yaml').exists():
                parser.error('--project requires a new workspace; existing drafts are preserved')
            catalog['project'] = backend.load_project(args.project)
        elif (not args.starter_project and args.backend == 'activebench' and DEFAULT_PROJECT.is_file()
              and not (args.workspace/'project.yaml').exists()):
            catalog['project'] = backend.load_project(DEFAULT_PROJECT)
            print('New workspace starts from the default campaign: ' + str(DEFAULT_PROJECT), flush=True)
        from campaign_editor.server import EditorWorkspace, make_server
        workspace = EditorWorkspace(args.workspace, catalog, args.habitat_python,
                                    args.habitat_python_by_scene, args.gs_python, backend=backend)
        try:
            server = make_server(workspace, args.port)
        except BaseException:
            workspace.executor.shutdown(wait=True, cancel_futures=True)
            raise
        url = 'http://127.0.0.1:%d' % server.server_address[1]
        print('Campaign Editor: '+url, flush=True)
        print('Backend: '+backend.name, flush=True)
        print('Workspace: '+str(workspace.root), flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            workspace.executor.shutdown(wait=True, cancel_futures=True)
        return 0
    except (BackendUnavailable, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    raise SystemExit(main())
