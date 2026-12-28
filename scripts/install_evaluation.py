#!/usr/bin/env python3
"""Fetch, verify and install the evaluation package of the paper, and compare a campaign plan with the paper's.

The package (built by scripts/build_eval_package.py, published apart from the code) holds the two campaign exports
the paper's flights were scored against: frozen episodes, evaluation cameras and reference images of six scenes.

    python scripts/install_evaluation.py verify  --cache DOWNLOADS
    python scripts/install_evaluation.py install --cache DOWNLOADS --dest /work
    python scripts/install_evaluation.py status  --dest /work
    python scripts/install_evaluation.py check-inputs --dest /work
    python scripts/install_evaluation.py check-plan ROOT/campaign.json --dest /work
    python scripts/install_evaluation.py compare-references --dest /work --prepared /work/regenerate/export

Without --from the package comes from its published address (PACKAGE_URL below: a dataset repository on the
Hugging Face Hub at a pinned revision); the archives are downloaded into --cache. The repository asks for an
acceptance of its terms: open its page, log in and accept them once, create a token of type "Read", and set
HF_TOKEN (or log in with `hf auth login` where huggingface_hub is installed). The token is sent to
huggingface.co only, not to the storage host a download is redirected to, and is never printed. --from SOURCE
takes another base URL, or a local directory that holds manifest.json and the archives (then no --cache).

install writes <dest>/export and <dest>/export-ext. The episodes and reference catalogs name absolute paths of
the campaign's container (the exports at /work/export and /work/export-ext, the scene data at /data, the checkout
at /opt/activebench), so --dest is /work inside that container, or a directory mounted there. Every archive and
every extracted file is checked against the manifest; an existing file with other content is reported and kept.
A scene whose archive the source does not hold (withheld for its terms) is reported with the commands that render
its references again; the cube-set catalog of that export is then written for the installed scenes only, so that
campaign-ros accepts them, and the complete catalog is kept beside it.

check-inputs looks, in the place where campaigns will run, for every scene and actor file that the paper's
plans name: the absolute path must exist and hold the bytes with the recorded sha256 (the scene data installed
by scripts/install_scenes.py under /data, the actor tracks of the installed exports).

check-plan reads a frozen plan (campaign.json of a campaign-ros root) and compares, scene by scene, the
identities by which it binds to its export with those of the paper's campaign: the editor project, the sha256
set of the cube references and of the regional references, the scene identity, the frozen episodes, the
coverage reference and the scoring recipe. It then looks at the scene files that the episodes name by sha256 (the
collision proxies) in this checkout: identical to the paper's, or published with cleaned metadata (another sha256,
the same numeric content; scenes/cleaned_files.json, docs/REPRODUCE.md). Nothing here starts a simulator or uses
a GPU.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

# The published package: a dataset repository on the Hugging Face Hub, pinned to the revision that was verified
# file by file against the manifest (sizes and sha256 as the Hub lists them). The repository is gated: a download
# needs the token of an account that has accepted the terms on the dataset's page.
PACKAGE_URL = 'https://huggingface.co/datasets/StevenLKK/activebench-eval/resolve/35e34cb04de80af172214a570b07a68ed085c4d7/'
HUB_ORIGIN = 'https://huggingface.co'       # the only origin a token is ever sent to
TOKENS_PAGE = 'https://huggingface.co/settings/tokens'
SCHEMA = 'activebench_eval_package_v1'
MANIFEST = 'manifest.json'
TIMEOUT_S = 120         # per connection and per read of a download, not for a whole archive
INSTALLED_MANIFEST = 'activebench-eval-manifest.json'
RECEIPT = 'activebench-eval-install.json'
CUBE_CATALOG = 'evaluation/prepared/assets/assets.json'
FULL_CATALOG = 'evaluation/prepared/assets/assets.json.full'
PREPARED = 'evaluation/prepared/'


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def cube_scene(name):
    """Scene of a cube-set file named relative to the assets directory, or None for the catalog itself."""
    match = re.fullmatch(r'eval/(?P<scene>.+)__s\d+/.+', name) or re.fullmatch(r'surface/(?P<scene>.+)\.npz', name)
    return match.group('scene') if match else None


def cube_groups(files):
    """sha256 of the cube-set file map of each scene."""
    groups = {}
    for name, sha in files.items():
        scene = cube_scene(name)
        if scene is not None:
            groups.setdefault(scene, {})[name] = sha
    return {scene: canonical(members) for scene, members in groups.items()}


def origin(url):
    parts = urllib.parse.urlsplit(url)
    return '%s://%s' % (parts.scheme, parts.netloc)


def hub_token():
    """The user's own token for the Hub: HF_TOKEN, or the login that huggingface_hub stored when that library is
    importable. It is sent to the Hub's host only (HubRedirects) and never printed, logged or written."""
    token = (os.environ.get('HF_TOKEN') or '').strip()
    if token:
        return token
    try:
        from huggingface_hub import get_token
        return get_token() or None
    except Exception:       # no library in this Python, or no readable login: there is no token
        return None


class HubRedirects(urllib.request.HTTPRedirectHandler):
    """Follows redirects without passing the token on. The Hub answers a request for an archive with a redirect to
    its storage host, whose address is already signed: that request carries no Authorization header. Only a
    redirect that stays on the Hub's own origin gets the token again."""

    def __init__(self, token):
        self.token = token

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            for name in [name for name in new.headers if name.lower() == 'authorization']:
                del new.headers[name]
            if self.token and origin(new.full_url) == HUB_ORIGIN:
                new.add_unredirected_header('Authorization', 'Bearer ' + self.token)
        return new


def open_url(url, token):
    """Open a URL. The token goes into a header that the standard library does not copy to a redirected request,
    and only when the URL is on the Hub's origin."""
    request = urllib.request.Request(url)
    if token and origin(url) == HUB_ORIGIN:
        request.add_unredirected_header('Authorization', 'Bearer ' + token)
    return urllib.request.build_opener(HubRedirects(token)).open(request, timeout=TIMEOUT_S)


def access_message(location, code, has_token):
    """What to do when the Hub refuses a download of the gated package."""
    match = re.match(r'(%s/datasets/[^/]+/[^/]+)' % re.escape(HUB_ORIGIN), location)
    page = match.group(1) if match else location
    if not has_token:
        return ('the evaluation package is downloaded with a Hugging Face account that has accepted its terms, and '
                'no token was found (the server answered %d). Do this once:\n'
                '  1. open %s, log in and accept the terms (access is granted at once)\n'
                '  2. create an access token of type "Read" at %s\n'
                '  3. export HF_TOKEN=<the token>   (or run `hf auth login`, when huggingface_hub is installed in '
                'this Python)\n'
                '  4. run this command again\n'
                'A copy you already hold is taken with --from DIRECTORY.' % (code, page, TOKENS_PAGE))
    if code == 403:
        return ('the Hub knows the token, and its account has no access to the evaluation package (the server '
                'answered 403). Open %s with that account and accept the terms (access is granted at once), then '
                'run this command again. A fine-grained token also needs the permission "Read access to contents '
                'of all public gated repos you can access" (%s).' % (page, TOKENS_PAGE))
    return ('the Hub refused the token (the server answered %d): it is mistyped, expired or revoked. Create an '
            'access token of type "Read" at %s, set HF_TOKEN to it and run this command again.' % (code, TOKENS_PAGE))


class Source:
    """A package source: a local directory or a base URL (downloads go to a cache directory)."""

    def __init__(self, location, cache):
        if location is None:
            location = PACKAGE_URL
        self.remote = re.match(r'https?://', str(location)) is not None
        self.location = str(location).rstrip('/')
        self.cache = Path(cache) if cache else None
        self.token = False      # not looked up yet; None = no token
        if self.remote and self.cache is None:
            raise SystemExit('the package comes from %s: pass --cache DIRECTORY for the downloaded archives '
                             '(or --from DIRECTORY for a local copy)' % self.location)

    def path(self, name, expected=None):
        """Local path of a package file, or None when the source does not hold it."""
        if not self.remote:
            path = Path(self.location) / name
            return path if path.is_file() else None
        self.cache.mkdir(parents=True, exist_ok=True)
        target = self.cache / name
        # An archive in the cache is used when it has the manifest's sha256; the manifest itself is fetched anew.
        if target.is_file() and expected is not None and file_sha256(target) == expected:
            return target
        partial = target.with_name(target.name + '.part')
        on_hub = origin(self.location) == HUB_ORIGIN
        if self.token is False:     # a token is looked up only for the Hub, and once
            self.token = hub_token() if on_hub else None
        print('fetching %s' % name, flush=True)
        try:
            with open_url(self.location + '/' + name, self.token) as response, open(partial, 'wb') as stream:
                shutil.copyfileobj(response, stream, 1 << 20)
        except urllib.error.HTTPError as error:
            partial.unlink(missing_ok=True)
            if error.code == 404:
                return None
            if on_hub and error.code in (401, 403):
                raise SystemExit(access_message(self.location, error.code, bool(self.token)))
            hint = ' (the address needs a login: fetch a copy by other means and pass --from DIRECTORY)' \
                if error.code in (401, 403) else ''
            raise SystemExit('%s/%s: the server answered %d %s%s' % (self.location, name, error.code, error.reason, hint))
        except (urllib.error.URLError, TimeoutError) as error:
            partial.unlink(missing_ok=True)
            raise SystemExit('%s cannot be reached: %s' % (self.location, getattr(error, 'reason', error)))
        partial.replace(target)
        return target

    def manifest(self):
        path = self.path(MANIFEST)
        if path is None:
            raise SystemExit('no %s at %s' % (MANIFEST, self.location))
        return load_manifest(path)


def load_manifest(path):
    manifest = json.loads(Path(path).read_text())
    if manifest.get('schema') != SCHEMA:
        raise SystemExit('unsupported package manifest: %r' % manifest.get('schema'))
    return manifest


def verify_archives(source, manifest, wanted=None):
    """Check each archive's size and sha256. Returns ({name: path}, [missing rows], [damaged names]). An archive
    the manifest marks as not published (the preparation's receipts) is not missing when the source lacks it."""
    present, missing, damaged = {}, [], []
    for row in manifest['archives']:
        if wanted is not None and row['name'] not in wanted:
            continue
        path = source.path(row['name'], row['sha256'])
        if path is None:
            if row.get('published', True):
                missing.append(row)
        elif path.stat().st_size != row['bytes'] or file_sha256(path) != row['sha256']:
            damaged.append(row['name'])
        else:
            present[row['name']] = path
    return present, missing, damaged


def regenerate_commands(source, export_id, scene):
    return [
        'python scripts/install_evaluation.py install --from %s --dest /work/regenerate --exports %s --without-references'
        % (source, export_id),
        'python -m campaign_editor campaign --campaign /work/regenerate/%s/campaign.yaml --habitat-python PY '
        '--gs-python GS_PY --reference-python GS_PY --prepare-references' % export_id,
        'python scripts/install_evaluation.py compare-references --from %s --prepared /work/regenerate/%s'
        % (source, export_id),
        '# then, for %s: campaign-ros --assets-dir /work/regenerate/%s/evaluation/prepared/assets '
        '--regional-dir /work/regenerate/%s/evaluation/prepared/regional' % (scene, export_id, export_id)]


def report_missing(rows, source):
    for row in rows:
        if row['role'] != 'scene':
            print('not in the source: %s (%s)' % (row['name'], row['role']))
            continue
        terms = row.get('terms') or {}
        print('scene withheld: %s (%s is not in the source; terms of the scene: %s)' % (
            row['scene'], row['name'], terms.get('terms', 'unknown')))
        print('  its references can be rendered again from the cameras (simulator and GPU, in the container):')
        for line in regenerate_commands(source, row['export'], row['scene']):
            print('    ' + line)


def extract(archive_path, name, manifest, dest, skip=None):
    """Extract one archive. Members are regular files named in the manifest; each is hashed while written."""
    written = kept = 0
    conflicts = []
    files = manifest['files']
    with tarfile.open(archive_path) as archive:
        for member in archive:
            entry = files.get(member.name)
            if entry is None or entry['archive'] != name or not member.isfile():
                raise SystemExit('%s holds a member the manifest does not name: %s' % (name, member.name))
            if skip is not None and skip(member.name):
                continue
            target = (dest / member.name)
            if dest.resolve() not in target.resolve().parents:
                raise SystemExit('member escapes the destination: %s' % member.name)
            if target.exists():
                if file_sha256(target) == entry['sha256']:
                    kept += 1
                    continue
                if member.name.endswith('/' + CUBE_CATALOG):
                    pass        # a catalog this tool restricted earlier; rewritten below
                else:
                    conflicts.append(member.name)
                    continue
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + '.part')
            digest = hashlib.sha256()
            with archive.extractfile(member) as stream, open(partial, 'wb') as out:
                for block in iter(lambda: stream.read(1 << 20), b''):
                    digest.update(block)
                    out.write(block)
            if digest.hexdigest() != entry['sha256']:
                partial.unlink()
                raise SystemExit('%s: %s does not have the sha256 of the manifest' % (name, member.name))
            partial.replace(target)
            written += 1
    return written, kept, conflicts


def write_catalog(dest, export_id, scenes):
    """The cube-set catalog of an export for the installed scenes; the complete one is kept beside it."""
    root = dest / export_id
    catalog, full = root / CUBE_CATALOG, root / FULL_CATALOG
    record = json.loads((full if full.is_file() else catalog).read_text())
    all_scenes = set(record['coverage_references']) | {name.rsplit('__s', 1)[0] for name in record['groups']}
    if set(scenes) >= all_scenes:
        if full.is_file():
            full.replace(catalog)
        return None
    if not full.is_file():
        shutil.copyfile(catalog, full)
    restricted = dict(record)
    restricted['groups'] = {name: value for name, value in record['groups'].items()
                            if name.rsplit('__s', 1)[0] in scenes}
    restricted['files'] = {name: sha for name, sha in record['files'].items() if cube_scene(name) in scenes}
    restricted['coverage_references'] = {scene: value for scene, value in record['coverage_references'].items()
                                         if scene in scenes}
    catalog.write_text(json.dumps(restricted, indent=2) + '\n')
    return sorted(all_scenes - set(scenes))


def command_verify(args):
    source = Source(args.source, args.cache)
    manifest = source.manifest()
    present, missing, damaged = verify_archives(source, manifest)
    for row in manifest['archives']:
        state = 'ok' if row['name'] in present else 'DAMAGED' if row['name'] in damaged else \
            'not in the source' if row.get('published', True) else 'not part of the published set'
        print('%-48s %8.1f MB  %s' % (row['name'], row['bytes'] / 1e6, state))
    report_missing(missing, args.source or PACKAGE_URL)
    print('%d archives verified, %d not in the source, %d damaged' % (len(present), len(missing), len(damaged)))
    return 1 if damaged else 0


def command_install(args):
    source = Source(args.source, args.cache)
    manifest = source.manifest()
    exports = args.exports or sorted(manifest['exports'])
    unknown = set(exports) - set(manifest['exports'])
    if unknown:
        raise SystemExit('unknown export: %s (the package has %s)' % (sorted(unknown), sorted(manifest['exports'])))
    wanted = []
    for row in manifest['archives']:
        if row['role'] == 'documents':
            wanted.append(row['name'])
        elif row['role'] == 'receipts' and args.receipts and not args.without_references:
            wanted.append(row['name'])
        elif row['role'] == 'scene' and not args.without_references and row['export'] in exports \
                and (not args.scenes or row['scene'] in args.scenes):
            wanted.append(row['name'])
    present, missing, damaged = verify_archives(source, manifest, wanted)
    if damaged:
        raise SystemExit('damaged archives (size or sha256 differs from the manifest): %s' % damaged)
    if not any(row['role'] == 'documents' for row in manifest['archives'] if row['name'] in present):
        raise SystemExit('the documents archive is not in the source; nothing can be installed without it')
    for row in manifest['archives']:
        if row['name'] in wanted and row['name'] not in present and not row.get('published', True):
            print('%s is not part of the published set and not in the source; nothing needs it' % row['name'])
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    def skip(name):
        export_id, _, relative = name.partition('/')
        return export_id not in exports or (args.without_references and relative.startswith(PREPARED))
    totals, conflicts = [0, 0], []
    for name in sorted(present):
        written, kept, clash = extract(present[name], name, manifest, dest, skip)
        totals[0] += written
        totals[1] += kept
        conflicts.extend(clash)
        print('%-48s %5d files written, %d already there' % (name, written, kept))
    installed = {export_id: sorted(row['scene'] for row in manifest['archives']
                                   if row['role'] == 'scene' and row['export'] == export_id and row['name'] in present)
                 for export_id in exports}
    restricted = {}
    if not args.without_references:
        for export_id in exports:
            withheld = write_catalog(dest, export_id, installed[export_id])
            if withheld:
                restricted[export_id] = withheld
                print('%s: cube-set catalog written for %s only (complete catalog kept as %s)' % (
                    export_id, ', '.join(installed[export_id]) or 'no scene', FULL_CATALOG))
        shutil.copyfile(source.path(MANIFEST), dest / INSTALLED_MANIFEST)
        (dest / RECEIPT).write_text(json.dumps({
            'schema': 'activebench_eval_install_v1', 'manifest_sha256': file_sha256(dest / INSTALLED_MANIFEST),
            'archives': sorted(present), 'exports': exports, 'installed_scenes': installed,
            'restricted_cube_catalogs': restricted}, indent=1) + '\n')
    report_missing([row for row in missing if row['role'] == 'scene'], args.source or PACKAGE_URL)
    for name in conflicts:
        print('kept, content differs from the package: %s' % (dest / name))
    for export_id in exports:
        expected = manifest['exports'][export_id]['container_path']
        actual = str((dest / export_id).resolve())
        if actual != expected and not args.without_references:
            print('note: %s is installed at %s; its episodes and catalogs name %s (mount or install it there)'
                  % (export_id, actual, expected))
    print('installed %d files (%d already there) into %s; %d scenes withheld; %d conflicts' % (
        totals[0], totals[1], dest, sum(1 for row in missing if row['role'] == 'scene'), len(conflicts)))
    return 1 if conflicts else 0


def command_status(args):
    dest = Path(args.dest)
    manifest = load_manifest(dest / INSTALLED_MANIFEST)
    receipt = json.loads((dest / RECEIPT).read_text())
    counts = {'identical': 0, 'absent': 0, 'different': 0}
    absent_archives, not_installed, different = {}, {}, []
    for name, entry in manifest['files'].items():
        export_id, _, relative = name.partition('/')
        if export_id not in receipt['exports']:
            continue
        path = dest / name
        if entry['archive'] not in receipt['archives']:
            not_installed[entry['archive']] = not_installed.get(entry['archive'], 0) + 1
        elif not path.is_file():
            counts['absent'] += 1
            absent_archives[entry['archive']] = absent_archives.get(entry['archive'], 0) + 1
        elif file_sha256(path) == entry['sha256']:
            counts['identical'] += 1
        elif relative == CUBE_CATALOG and export_id in receipt['restricted_cube_catalogs'] \
                and file_sha256(dest / export_id / FULL_CATALOG) == entry['sha256']:
            counts['identical'] += 1        # restricted on purpose; the complete catalog is beside it
        else:
            counts['different'] += 1
            different.append(name)
    print('%d files identical to the package, %d absent, %d different' % (
        counts['identical'], counts['absent'], counts['different']))
    for archive, count in sorted(absent_archives.items()):
        print('  absent: %d files of %s' % (count, archive))
    for archive, count in sorted(not_installed.items()):
        print('  not installed: %s (%d files)' % (archive, count))
    for export_id, scenes in sorted(receipt['restricted_cube_catalogs'].items()):
        print('  %s: cube-set catalog restricted, without %s' % (export_id, ', '.join(scenes)))
    for name in different[:20]:
        print('  different: %s' % name)
    return 1 if different or counts['absent'] else 0


def command_check_inputs(args):
    dest = Path(args.dest)
    manifest = load_manifest(dest / INSTALLED_MANIFEST)
    receipt = json.loads((dest / RECEIPT).read_text())
    worst = 0
    for export_id in receipt['exports']:
        inputs = manifest['exports'][export_id].get('paper', {}).get('bound_inputs', {})
        absent = sorted(path for path in inputs if not Path(path).is_file())
        different = sorted(path for path, sha in inputs.items() if Path(path).is_file() and file_sha256(path) != sha)
        print('%s: %d scene and actor files named by the paper\'s plans; %d identical, %d absent, %d different' % (
            export_id, len(inputs), len(inputs) - len(absent) - len(different), len(absent), len(different)))
        for label, paths in (('absent', absent), ('different', different)):
            for path in paths[:12]:
                print('  %s: %s' % (label, path))
            if len(paths) > 12:
                print('  ... %d more %s' % (len(paths) - 12, label))
        worst = max(worst, len(absent) + len(different))
    return 1 if worst else 0


def plan_identities(plan):
    """The identities by which a frozen plan binds to its export, in the form the manifest records them."""
    recipe = plan['offline_recipe']
    assets = recipe['assets']
    return {
        'editor_project_sha256': assets['recipe']['editor_project_sha256'],
        'assets_dir': recipe['assets_dir'], 'regional_dir': recipe['regional_dir'],
        'cube_groups': cube_groups(assets['files']),
        'scene_identities': {name: group['scene_identity'] for name, group in assets['groups'].items()},
        'coverage_reference_policy': assets.get('coverage_reference_policy'),
        'coverage_references': {scene: canonical(value)
                                for scene, value in (assets.get('coverage_references') or {}).items()},
        'offline': {key: recipe[key] for key in ('backend', 'iterations', 'resolution', 'input_selection',
                                                 'regional_scoring', 'native_final_evaluation') if key in recipe},
        'benchmark_metrics': recipe.get('benchmark_metrics'),
        'regional': {name: {'protocol': group['protocol'], 'files_digest': canonical(group['files']),
                            'config_digests': group['config_digests'], 'recipe_digest': canonical(group['recipe'])}
                     for name, group in recipe['regional_assets'].items()},
        'episodes': {cell['scene_cell']: canonical(cell['config']) for cell in plan['cells']},
    }


def scene_files_named(plan):
    """The packaged scene files that the plan's cells name by sha256 (the collision proxies), compared with this
    checkout: identical bytes, or the published version with cleaned metadata (scenes/cleaned_files.json: another
    sha256, the same content digest, activebench.file_identity), or absent or different. Returns rows
    (path as named, paper sha256, sha256 here, status, content digest)."""
    try:
        from activebench.configuration import expand_text
        from activebench.file_identity import file_sha256, matches
    except ImportError:         # run from a checkout without the package on the path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
        from activebench.configuration import expand_text
        from activebench.file_identity import file_sha256, matches
    named = set()
    for cell in plan['cells']:
        collision = (cell['config'].get('episode') or {}).get('collision_config') or {}
        if collision.get('proxy_path') and collision.get('proxy_sha256'):
            named.add((collision['proxy_path'], collision['proxy_sha256']))
    rows = []
    for declared, pinned in sorted(named):
        path = Path(expand_text(declared))
        if not path.is_file():
            rows.append((declared, pinned, None, 'absent', None))
            continue
        actual = file_sha256(path)
        record = matches(path, pinned, actual)
        status = 'identical' if actual == pinned else 'cleaned metadata' if record else 'DIFFERENT'
        rows.append((declared, pinned, actual, status, record.get('content_digest') if record else None))
    return rows


def command_check_plan(args):
    if args.source:
        manifest = Source(args.source, args.cache).manifest()
    else:
        manifest = load_manifest(Path(args.dest) / INSTALLED_MANIFEST)
    plan = json.loads(Path(args.plan).read_text())
    mine = plan_identities(plan)
    export_id = next((key for key, value in manifest['exports'].items()
                      if value.get('paper', {}).get('editor_project_sha256') == mine['editor_project_sha256']), None)
    if export_id is None:
        print('the plan binds to editor project %s, which is none of the paper\'s exports (%s)' % (
            mine['editor_project_sha256'][:12], ', '.join('%s %s' % (key, value.get('paper', {}).get(
                'editor_project_sha256', '?')[:12]) for key, value in manifest['exports'].items())))
        return 1
    paper = manifest['exports'][export_id]['paper']
    rows = [('editor project', paper['editor_project_sha256'] == mine['editor_project_sha256']),
            ('directories of the references', (paper['assets_dir'], paper['regional_dir'])
             == (mine['assets_dir'], mine['regional_dir'])),
            ('scoring recipe', paper['offline'] == mine['offline'] and paper['benchmark_metrics'] == mine['benchmark_metrics']),
            ('coverage reference policy', paper['coverage_reference_policy'] == mine['coverage_reference_policy'])]
    scenes = sorted({cell.rsplit('__', 2)[0] for cell in mine['episodes']})
    for scene in scenes:
        groups = [name for name in mine['regional'] if name.rsplit('__s', 1)[0] == scene]
        rows.append(('%s: cube references' % scene, paper['cube_groups'].get(scene) == mine['cube_groups'].get(scene)))
        rows.append(('%s: coverage reference' % scene,
                     paper['coverage_references'].get(scene) == mine['coverage_references'].get(scene)))
        for group in groups:
            rows.append(('%s: scene identity' % scene,
                         paper['scene_identities'].get(group) == mine['scene_identities'].get(group)))
            published, local = paper['regional'].get(group, {}), mine['regional'][group]
            rows.append(('%s: regional references' % scene, published.get('files_digest') == local['files_digest']
                         and published.get('recipe_digest') == local['recipe_digest']
                         and published.get('protocol') == local['protocol']))
            rows.append(('%s: regional sets bound to the episodes' % scene,
                         published.get('config_digests') == local['config_digests']))
    for cell, value in sorted(mine['episodes'].items()):
        rows.append(('%s: frozen episode' % cell, paper['episodes'].get(cell) == value))
    for label, same in rows:
        print('%-64s %s' % (label, 'identical' if same else 'DIFFERENT'))
    different = [label for label, same in rows if not same]
    print('export %s (%s): %d identities compared, %d identical, %d different' % (
        export_id, manifest['exports'][export_id]['campaign_name'], len(rows), len(rows) - len(different), len(different)))
    # The scene files the episodes name by sha256, as this checkout holds them. A file published with cleaned
    # metadata has another sha256 than the paper's plan names and the same numeric content (its content digest,
    # recomputed here, is the one scenes/cleaned_files.json declares for the paper's file); the platform accepts
    # it in place of the paper's file for exactly that identity.
    files = scene_files_named(plan)
    for declared, pinned, actual, status, content in files:
        if status == 'cleaned metadata':
            print('scene file %s: sha256 differs from the paper\'s plan (paper %s, here %s); content digest %s '
                  'equals the paper file\'s: same content, cleaned metadata' % (declared, pinned[:12], actual[:12],
                                                                               content[:12]))
        else:
            print('scene file %s: %s (paper %s%s)' % (declared, status, pinned[:12],
                                                     ', here %s' % actual[:12] if actual else ''))
    bad_files = [row for row in files if row[3] not in ('identical', 'cleaned metadata')]
    print('scene files named by the plan: %d; %d identical, %d published with cleaned metadata (same content), '
          '%d absent or different' % (len(files), sum(row[3] == 'identical' for row in files),
                                       sum(row[3] == 'cleaned metadata' for row in files), len(bad_files)))
    if not different and not bad_files:
        print('the plan binds to the paper\'s episodes, references and scoring recipe for %s' % ', '.join(scenes))
    return 1 if different or bad_files else 0


def command_compare_references(args):
    if args.source:
        manifest = Source(args.source, args.cache).manifest()
    else:
        manifest = load_manifest(Path(args.dest) / INSTALLED_MANIFEST)
    prepared = Path(args.prepared)
    project = json.loads((prepared / CUBE_CATALOG).read_text())['recipe']['editor_project_sha256']
    export_id = next((key for key, value in manifest['exports'].items()
                      if value['editor_project_sha256'] == project), None)
    if export_id is None:
        raise SystemExit('%s was not prepared from one of the package\'s campaign documents' % prepared)
    by_scene = {}
    for name, entry in manifest['files'].items():
        if not name.startswith(export_id + '/'):
            continue
        row = next(row for row in manifest['archives'] if row['name'] == entry['archive'])
        if row['role'] != 'scene':
            continue
        counts = by_scene.setdefault(row['scene'], {'identical': 0, 'different': 0, 'absent': 0})
        path = prepared / name.partition('/')[2]
        counts['absent' if not path.is_file() else 'identical' if file_sha256(path) == entry['sha256']
               else 'different'] += 1
    worst = 0
    for scene, counts in sorted(by_scene.items()):
        print('%-22s %4d files identical to the paper\'s references, %d different, %d absent' % (
            scene, counts['identical'], counts['different'], counts['absent']))
        worst = max(worst, counts['different'] + counts['absent'])
    if worst:
        print('files that differ were rendered on another GPU, driver or simulator build than the paper\'s; scores '
              'against them are scores against the same cameras, not against the same reference bytes')
    return 1 if worst else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)

    def add(name, function, **options):
        sub = commands.add_parser(name)
        sub.set_defaults(function=function)
        if options.get('source'):
            sub.add_argument('--from', dest='source', help='package directory or base URL')
            sub.add_argument('--cache', help='directory for archives downloaded from a URL')
        return sub
    add('verify', command_verify, source=True)
    install = add('install', command_install, source=True)
    install.add_argument('--dest', required=True, help='/work in the campaign\'s container')
    install.add_argument('--exports', nargs='+', help='only these exports (export, export-ext)')
    install.add_argument('--scenes', nargs='+', help='only the references of these scenes')
    install.add_argument('--receipts', action='store_true', help='also the logs and receipts of the preparation')
    install.add_argument('--without-references', action='store_true',
                         help='documents without evaluation/prepared: an export whose references are rendered again')
    status = add('status', command_status)
    status.add_argument('--dest', required=True)
    inputs = add('check-inputs', command_check_inputs)
    inputs.add_argument('--dest', required=True)
    check = add('check-plan', command_check_plan, source=True)
    check.add_argument('plan', help='campaign.json of a campaign-ros root')
    check.add_argument('--dest', help='an installation (its saved manifest is used)')
    compare = add('compare-references', command_compare_references, source=True)
    compare.add_argument('--dest', help='an installation (its saved manifest is used)')
    compare.add_argument('--prepared', required=True, help='an export whose references were rendered again')
    args = parser.parse_args(argv)
    if args.command in ('check-plan', 'compare-references') and not (args.source or args.dest):
        parser.error('pass --from or --dest (where the package manifest is)')
    return args.function(args)


if __name__ == '__main__':
    sys.exit(main())
