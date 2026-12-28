"""Unified Spark browser launcher for recorded campaign output roots."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def exporter_path():
    package = Path(__file__).parent
    candidates = (package / '_release_resources/scripts/export_web_demo.py',
                  package.parents[1] / 'scripts/export_web_demo.py')
    for path in candidates:
        if path.is_file() and (path.parent.parent / 'webdemo/index.html').is_file():
            return path
    raise FileNotFoundError('Spark exporter/resources missing; install the complete ActiveBench release or use the source checkout')


def command(root, *, port=8765, viewer_python=None):
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError('port must be an integer in [1,65535]')
    root = Path(root).expanduser().absolute()
    if not root.is_dir(): raise ValueError('campaign root is not a directory')
    plan_path = root / 'campaign.json'
    if not plan_path.is_file(): raise ValueError('campaign.json missing from root')
    plan = json.loads(plan_path.read_text())
    if plan.get('schema') != 'activebench_realtime_campaign_v1':
        raise ValueError('expected a standard campaign catalog root')
    if plan.get('output_layout') is not None:
        from activebench.campaign_output import validate_manifest
        validate_manifest(root, plan)
    python = str(viewer_python) if viewer_python else sys.executable
    if not Path(python).is_absolute() or not Path(python).is_file():
        raise ValueError('viewer Python must be an existing absolute executable path')
    return [python, str(exporter_path()), '--live', '--runs-dir', str(root),
            '--cache-dir', str(root/'viewer'), '--no-rad', '--serve', str(port)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--viewer-python',type=Path,
                        help='Explicit absolute Python with Spark viewer dependencies (e.g. bencheval)')
    args = parser.parse_args(argv)
    try:
        argv = command(args.root,port=args.port,viewer_python=args.viewer_python)
    except (OSError,ValueError) as error:
        parser.error(str(error))
    # Only exporter-owned viewer cache is written; acquisitions/reports are read.
    return subprocess.call(argv)


if __name__ == '__main__':
    raise SystemExit(main())
