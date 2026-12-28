"""Versioned public campaign paths and small, payload-free output indexes."""
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import shlex
import sys

from activebench.configuration import digest, safe_name, write_json

SCHEMA = 'activebench_campaign_output_v1'
PATHS = dict(plan='campaign.json', status='status.json', cells='cells',
             offline='offline', report='report', results_json='report/results.json',
             results_csv='report/results.csv', viewer_cache='viewer')
TERMINAL = {'completed', 'failed', 'interrupted', 'blocked_not_started',
            'unsupported_not_started'}


def validate_cell_names(scene_cell, alias):
    """Cell components are identifiers, never filesystem paths."""
    parts = scene_cell.rsplit('__', 2)
    if len(parts) != 3:
        raise ValueError('scene cell must be <scene>__<condition>__s<seed>')
    safe_name(parts[0]); safe_name(parts[1]); safe_name(alias)
    if not parts[2].startswith('s') or not parts[2][1:].isdigit():
        raise ValueError('scene cell seed must be s<nonnegative integer>')


def manifest_for(plan):
    if plan.get('output_layout') != SCHEMA:
        raise ValueError('unsupported campaign output layout')
    cells = []
    for cell in plan['cells']:
        validate_cell_names(cell['scene_cell'], cell['alias'])
        if cell['key'] != cell['scene_cell'] + '__' + cell['alias']:
            raise ValueError('cell key differs from its components')
        base = 'cells/' + cell['key']
        cells.append(dict(key=cell['key'], directory=base, episode=base+'/episode',
                          status=base+'/status.json',
                          offline='offline/'+cell['scene_cell']+'/'+cell['alias']))
    if len(cells) != plan['denominator'] or len({c['key'] for c in cells}) != len(cells):
        raise ValueError('output roster differs from the frozen denominator')
    return dict(schema=SCHEMA, campaign_identity=plan['identity'], plan_identity=digest(plan),
                denominator=plan['denominator'], paths=dict(PATHS), cells=cells)


def validate_manifest(root, plan=None):
    """Validate exact v1 paths; unknown schemas and path redirection fail closed."""
    root = Path(root)
    if plan is None:
        plan = json.loads((root/'campaign.json').read_text())
    value = json.loads((root/'manifest.json').read_text())
    if value != manifest_for(plan):
        raise ValueError('campaign output manifest differs from the frozen layout')
    # Do not permit a layout directory to redirect writes outside the run.
    for name in ('cells', 'offline', 'report', 'viewer'):
        path = root/name
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError('campaign output directory escapes run: '+name)
    return value


def initialize_output(plan, root):
    """Called only after prepare_campaign owns the fresh/frozen roster."""
    if plan.get('output_layout') is None:  # Historical plan, no implicit migration.
        if (Path(root)/'manifest.json').exists():
            raise ValueError('legacy campaign conflicts with an existing output manifest')
        return
    root = Path(root)
    expected = manifest_for(plan)
    path = root/'manifest.json'
    if path.exists():
        validate_manifest(root, plan)
    else:
        with path.open('x') as stream:
            json.dump(expected, stream, indent=2, allow_nan=False)
            stream.write('\n')
        validate_manifest(root, plan)
    for name in ('offline', 'report', 'viewer'):
        (root/name).mkdir(exist_ok=True)
    if not (root/'status.json').exists():
        write_progress(plan, root)
    initialize_browser_entry(root, catalog_only=plan.get('catalog_only') is True)


def initialize_browser_entry(root, *, viewer_python=None, catalog_only=False):
    """Create reusable entry hints, preserving any existing user-written bytes."""
    root = Path(root)
    interpreter = str(viewer_python or sys.executable)
    readme = '''# Campaign results

Spark replays the recorded results of this root after the campaign has completed.
Live monitoring during acquisition is RViz (`python -m activebench view`), not Spark.

```sh
python -m activebench browse . --port 8765
# Or: sh viewer/open.sh
```

Open http://127.0.0.1:8765/view. Use --viewer-python /absolute/python if the
current environment lacks viewer dependencies. The viewer cache is generated
under viewer/; an empty cache before first use is normal.

Campaign metric tables and scene-equal method averages are available at
http://127.0.0.1:8765/metrics, including actual runtime action counts, per-scene
and per-run views, filters and CSV export. No extra organization step is needed.

cells/ retains recordings, trajectories, actor metadata, original RGB/depth/IMU
files and method exports. Spark displays available recording replay and models;
it does not provide an IMU plot. Native method models and independently trained
common models remain separately named. report/ contains failure-inclusive scores;
failed/unsupported cells are not silently dropped or given fabricated models.
Keep the full catalog unfiltered to inspect partial failed recordings.
'''
    if catalog_only:
        readme += '''
This imported catalog links retained historical cells and assets. Those links and
absolute receipts do not make it a portable archive. It is read-only and cannot be
resumed as an acquisition. Never delete linked source evidence.
'''
    script = ('#!/bin/sh\nset -eu\n'
              'ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)\n'
              'DEFAULT_PYTHON=' + shlex.quote(interpreter) + '\n'
              'PACKAGE_PARENT=' + shlex.quote(str(Path(__file__).resolve().parent.parent)) + '\n'
              'PYTHONPATH="$PACKAGE_PARENT${PYTHONPATH:+:$PYTHONPATH}"\nexport PYTHONPATH\n'
              'exec "${ACTIVEBENCH_VIEWER_PYTHON:-$DEFAULT_PYTHON}" -m activebench browse "$ROOT" "$@"\n')
    results = {}
    for path, text in ((root/'README.md',readme),(root/'viewer/open.sh',script)):
        if path.is_symlink():
            results[path.name] = 'preserved_existing_symlink'; continue
        if path.exists():
            results[path.name] = 'exact_reuse' if path.read_text() == text else 'preserved_existing'
            continue
        with path.open('x') as stream: stream.write(text)
        if path.name == 'open.sh': path.chmod(0o755)
        results[path.name] = 'created'
    return results


def write_progress(plan, root):
    """Operational progress only; terminal failures are never counted as success."""
    if plan.get('output_layout') is None:
        return
    root = Path(root)
    # Full plan/index validation happens at prepare/resume and reader entry.
    # Progress must not rehash the large frozen source inventory per cell.
    index = json.loads((root/'manifest.json').read_text())
    if (index.get('schema') != SCHEMA or index.get('campaign_identity') != plan['identity']
            or index.get('paths') != PATHS):
        raise ValueError('campaign progress index differs from the frozen layout')
    states = [json.loads((root/'cells'/c['key']/'status.json').read_text())
              for c in plan['cells']]
    acquisition = Counter(s['acquisition'] for s in states)
    offline = Counter(s.get('offline_reconstruction', 'not_requested') for s in states)
    finished = all(s['acquisition'] in TERMINAL for s in states)
    qualified = sum(s['acquisition'] == 'completed' and s.get('comparable') is True
                    for s in states)
    write_json(root/'status.json', dict(schema='activebench_campaign_progress_v1',
        campaign_identity=plan['identity'], denominator=plan['denominator'],
        acquisition_counts=dict(acquisition), offline_counts=dict(offline),
        acquisition_finished=finished, qualified_acquisitions=qualified,
        all_acquisitions_qualified=qualified == plan['denominator'],
        report_available=all((root/PATHS[key]).is_file()
                             for key in ('results_json', 'results_csv'))))


def load_resume(root):
    """Use frozen commands; moving a run permits reading, not executing old paths."""
    root = Path(root).absolute()
    plan = json.loads((root/'campaign.json').read_text())
    if plan.get('catalog_only') is True:
        raise ValueError('imported result catalog is read-only; prepare a new campaign to execute')
    if (plan.get('schema') != 'activebench_realtime_campaign_v1'
            or digest(plan['cells']) != plan['identity']):
        raise ValueError('frozen campaign identity is invalid')
    if plan['denominator'] != len(plan['cells']):
        raise ValueError('frozen denominator differs from the roster')
    if (root/'manifest.json').exists():
        validate_manifest(root, plan)
    for cell in plan['cells']:
        data = cell['identity_data']
        if (data.get('offline_recipe') != plan['offline_recipe']
                or data.get('track') != plan['track'] or data.get('config') != cell['config']
                or digest(data) != cell['identity']):
            raise ValueError('frozen cell and campaign recipe differ')
        command = cell['command']
        for flag, path in (('--out', root/'cells'/cell['key']/'episode'),
                           ('--config', root/'cells'/cell['key']/'episode.yaml')):
            if command.count(flag) != 1 or command[command.index(flag)+1] != str(path):
                raise ValueError('frozen commands belong to another output root')
    return plan


@contextmanager
def campaign_lock(root):
    """Serialize public owners without guessing whether a stale status is live."""
    import fcntl
    with (Path(root)/'.campaign.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('another process owns this campaign output') from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)
