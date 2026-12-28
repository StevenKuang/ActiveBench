#!/usr/bin/env python3
"""Build the evaluation package of the paper from the prepared campaign exports (maintainer tool).

    python scripts/build_eval_package.py --out NEW_DIR \\
        --export export=/path/to/export --export export-ext=/path/to/export-ext \\
        --plan ROOT/campaign.json [--plan ...] [--rate-mb-s 80]

An export is what `campaign-editor campaign --prepare-references` leaves behind: the campaign document, the
frozen episodes, the saved evaluation cameras and the rendered reference images. The paper's flights were scored
against two of them (the four scenes of configs/campaign/default.yaml, the two of extension.yaml). This tool packs
them, read-only, into archives that can be published apart from the code:

  activebench-eval-documents.tar        campaign documents, episodes, camera catalogs, actor tracks, reference
                                        catalogs with the sha256 of every reference file
  activebench-eval-scene-<scene>.tar    what is rendered from the scene: reference images, depth maps, surface
                                        samples, exposure masks; one archive per scene, so that a scene can be
                                        withheld without repacking the others
  activebench-eval-receipts.tar         logs and process receipts of the preparation; not needed to fly or score
                                        and not part of the published set (the manifest lists it, published: false)
  manifest.json                         every archive (bytes, sha256) and every file inside (bytes, sha256)
  README.md                             what the package is and how to use it; also the dataset card of the
                                        repository it is published in (PUBLISHED_AT)
  LICENSE                               the terms per scene

Archives are plain tar files written in a fixed order with fixed metadata, so the same inputs give the same
bytes. Symbolic links of an export are not packed; the manifest lists them. With --plan (frozen plans of the
paper's campaign, one or more) every reference file is compared with the sha256 the plan recorded, and the
identities by which a plan binds to an export are written into the manifest (scripts/install_evaluation.py
check-plan compares a new plan with them). Nothing is uploaded.
"""
import argparse
import hashlib
import io
import json
import os
import re
import sys
import tarfile
import time
from pathlib import Path

SCHEMA = 'activebench_eval_package_v1'
PREFIX = 'activebench-eval'
# Where the paper's campaign had each export: the frozen episodes and the reference catalogs name these paths.
CONTAINER_PATHS = {'export': '/work/export', 'export-ext': '/work/export-ext'}
SCENE_FILES = (
    re.compile(r'evaluation/prepared/assets/eval/(?P<scene>[^/]+)__s\d+/gt/.+'),
    re.compile(r'evaluation/prepared/assets/surface/(?P<scene>[^/]+)\.npz'),
    re.compile(r'evaluation/prepared/regional/(?P<scene>[^/]+)__s\d+/gt/.+'),
    re.compile(r'evaluation/prepared/regional/(?P<scene>[^/]+)__s\d+/masks_[^/]+\.npz'),
)
RECEIPT_FILES = re.compile(r'evaluation/prepared/(workers|reference-workers)/.+')
# Archives of these roles are built and listed in the manifest, and are not part of the published set.
UNPUBLISHED_ROLES = ('receipts',)
PAPER_URL = 'https://arxiv.org/abs/2612.04350'
PROJECT_PAGE = 'https://stevenlk.xyz/activebench'
PUBLISHED_AT = 'https://huggingface.co/datasets/StevenLKK/activebench-eval'
HABITAT_TEST_SCENES = 'https://huggingface.co/datasets/ai-habitat/habitat_test_scenes'
KINGS_HALL = 'https://sketchfab.com/3d-models/the-king-s-hall-d18155613363445b9b68c0c67196d98d'
MATTERPORT = 'https://niessner.github.io/Matterport/'
MATTERPORT_AGREEMENT = 'http://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf'
INTERIORGS = 'https://huggingface.co/datasets/spatialverse/InteriorGS'
INTERIORGS_TERMS = 'https://kloudsim-usa-cos.kujiale.com/InteriorGS/InteriorGS_Terms_of_Use.pdf'
CC_BY = 'https://creativecommons.org/licenses/by/4.0/'
CC_BY_NC = 'https://creativecommons.org/licenses/by-nc/4.0/'
_INTERIORGS = dict(
    terms='InteriorGS Terms of Use: non-commercial research and education only; the downloaded data shall not be '
          'redistributed, in whole or in part, through other media, but referred to on the dataset\'s website; the '
          'dataset is cited in each publication',
    attribution='InteriorGS (SpatialVerse, Manycore Tech Inc.), cited as its website asks',
    obtain='InteriorGS on the Hugging Face Hub (`spatialverse/InteriorGS`, gated); `scripts/install_scenes.py` '
           'fetches the scene from `RukawaY/gs_scenes`, the scenes of Habitat-GS',
    sources=[INTERIORGS, INTERIORGS_TERMS, 'https://huggingface.co/datasets/RukawaY/gs_scenes'])
# What each scene archive is rendered from, what ActiveBench changed in that scene, the terms of the scene as its
# sources state them (looked up on 2026-12-03), the attribution, and where the scene itself is obtained.
SCENE_TERMS = {
    'apartment_1': dict(
        rendered_from='`apartment_1.glb` of Habitat Test Scenes, a scan of the Replica dataset',
        changed='yes, the sealed stage: two wall patches added, textured from the scene\'s own atlas',
        terms='CC BY-NC 4.0, the license of Habitat Test Scenes',
        attribution='Habitat Test Scenes (ai-habitat), a scan of the Replica dataset (Straub et al.); sealed by '
                    'ActiveBench',
        obtain='Habitat Test Scenes on the Hugging Face Hub (`ai-habitat/habitat_test_scenes`); '
               '`scripts/install_scenes.py` fetches it and builds the sealed stage',
        sources=[HABITAT_TEST_SCENES, 'https://github.com/facebookresearch/Replica-Dataset/blob/main/LICENSE', CC_BY_NC]),
    'skokloster-castle': dict(
        rendered_from='`skokloster-castle.glb` of Habitat Test Scenes: the Sketchfab scan "The King\'s Hall" by '
                      'Skokloster Castle',
        changed='yes, the metric stage: scaled to meters (0.6278 m per source unit)',
        terms='CC BY 4.0 for the scan on Sketchfab; CC BY-NC 4.0 as redistributed in Habitat Test Scenes, which is '
              'the one followed here',
        attribution='"The King\'s Hall" by Skokloster Castle (Sketchfab, CC BY 4.0), from Habitat Test Scenes '
                    '(CC BY-NC 4.0); scaled to meters by ActiveBench',
        obtain='Habitat Test Scenes on the Hugging Face Hub (`ai-habitat/habitat_test_scenes`); '
               '`scripts/install_scenes.py` fetches it and adds the metric stage',
        sources=[KINGS_HALL, HABITAT_TEST_SCENES, CC_BY, CC_BY_NC]),
    'mp3d_17DRP5sb8fy': dict(
        rendered_from='Matterport3D scene `17DRP5sb8fy`, the example scene of habitat-sim (`mp3d_example_scene` v1.1)',
        changed='no',
        terms='Matterport End User License Agreement for Academic Use of Model Data (`MP_TOS.pdf`): non-commercial '
              'academic use; the agreement or a link to it accompanies published data and derived information; a '
              'substantial portion of the data is passed on only behind a click-through acceptance that records '
              'each recipient',
        attribution='Matterport3D (Chang et al., 3DV 2017), under its End User License Agreement for Academic Use of '
                    'Model Data',
        obtain='`python -m habitat_sim.utils.datasets_download --uids mp3d_example_scene` '
               '(`scripts/install_scenes.py` runs it); the dataset through its website',
        sources=[MATTERPORT, MATTERPORT_AGREEMENT]),
    'interior_0007': dict(_INTERIORGS, rendered_from='InteriorGS scene `interior_0007_840137`', changed='no'),
    'interior_0044': dict(_INTERIORGS, rendered_from='InteriorGS scene `interior_0044_839926`', changed='no'),
    'interior_0637': dict(
        _INTERIORGS, rendered_from='InteriorGS scene `interior_0637_841444`',
        changed='yes, the sealed stage: the entrance door closed with a leaf of opaque Gaussians, the floaters '
                'inside two open sliding-door panels removed'),
}


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def classify(relative):
    """('scene', name) | ('receipts', None) | ('documents', None) for a path relative to its export."""
    for pattern in SCENE_FILES:
        match = pattern.fullmatch(relative)
        if match:
            return 'scene', match.group('scene')
    if RECEIPT_FILES.fullmatch(relative):
        return 'receipts', None
    return 'documents', None


class Pacer:
    """Limit the read and write rate so that a build does not disturb a flight on the same disk."""

    def __init__(self, megabytes_per_second):
        self.limit = megabytes_per_second * 1e6 if megabytes_per_second else None
        self.start, self.done = time.monotonic(), 0

    def add(self, count):
        if self.limit is None:
            return
        self.done += count
        ahead = self.done / self.limit - (time.monotonic() - self.start)
        if ahead > 0.05:
            time.sleep(ahead)


class HashingWriter:
    """File object that hashes what tarfile writes: the archive's sha256 without reading it back."""

    def __init__(self, path, pacer):
        self.stream, self.sha, self.bytes, self.pacer = open(path, 'xb'), hashlib.sha256(), 0, pacer

    def write(self, data):
        self.stream.write(data)
        self.sha.update(data)
        self.bytes += len(data)
        self.pacer.add(len(data))
        return len(data)

    def tell(self):
        return self.bytes

    def close(self):
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.stream.close()


def scan(export_id, root):
    """Regular files and symbolic links of one export, sorted."""
    files, links = [], []
    for directory, folders, names in os.walk(root):
        folders.sort()
        for name in sorted(names + [f for f in folders if os.path.islink(os.path.join(directory, f))]):
            full = Path(directory) / name
            relative = full.relative_to(root).as_posix()
            if full.is_symlink():
                links.append({'path': export_id + '/' + relative, 'target': os.readlink(full)})
            elif full.is_file():
                files.append((relative, full))
        folders[:] = [f for f in folders if not os.path.islink(os.path.join(directory, f))]
    return files, links


def add_member(archive, name, source, pacer):
    info = tarfile.TarInfo(name)
    info.size, info.mtime, info.mode = source.stat().st_size, 0, 0o644
    info.uid = info.gid = 0
    info.uname = info.gname = ''
    digest = hashlib.sha256()

    class Reader(io.RawIOBase):
        def __init__(self):
            self.stream = open(source, 'rb')

        def read(self, count=-1):
            block = self.stream.read(count)
            digest.update(block)
            pacer.add(len(block))
            return block

    reader = Reader()
    try:
        archive.addfile(info, reader)
    finally:
        reader.stream.close()
    return info.size, digest.hexdigest()


def paper_identities(plans):
    """What the given frozen plans (campaign.json of campaign-ros roots) bind to, per export project, in the form
    scripts/install_evaluation.py check-plan compares a new plan with."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from install_evaluation import plan_identities
    exports = {}
    for path in plans:
        plan = json.loads(Path(path).read_text())
        recipe = plan['offline_recipe']
        mine = plan_identities(plan)
        entry = exports.setdefault(mine['editor_project_sha256'], dict(
            {key: mine[key] for key in ('editor_project_sha256', 'assets_dir', 'regional_dir', 'offline',
                                        'coverage_reference_policy', 'benchmark_metrics')},
            cube_groups={}, scene_identities={}, coverage_references={}, regional={}, episodes={}, bound_inputs={},
            plans=0, cube_files={}, regional_files={}))
        entry['plans'] += 1
        for key in ('assets_dir', 'regional_dir', 'offline', 'coverage_reference_policy', 'benchmark_metrics'):
            if entry[key] != mine[key]:
                raise SystemExit('plans of one export disagree on %s: %s' % (key, path))
        for key in ('cube_groups', 'scene_identities', 'coverage_references', 'regional', 'episodes'):
            for name, value in mine[key].items():
                if entry[key].setdefault(name, value) != value:
                    raise SystemExit('plans of one export disagree on %s of %s: %s' % (key, name, path))
        entry['cube_files'].update(recipe['assets']['files'])
        for group in recipe['assets']['groups'].values():
            entry['bound_inputs'].update(group.get('scene_files') or {})
        for name, group in recipe['regional_assets'].items():
            entry['regional_files'][name] = group['files']
            for level in group['input_files'].values():
                entry['bound_inputs'].update(level)
    return exports


# The README is also the dataset card of the repository the package is published in: the block between the
# first two `---` lines is the card's metadata.
README = '''---
license: other
license_name: activebench-eval-terms
license_link: LICENSE
pretty_name: ActiveBench evaluation package
viewer: false
language:
- en
size_categories:
- 1K<n<10K
task_categories:
- image-to-3d
- robotics
tags:
- active-reconstruction
- 3d-reconstruction
- gaussian-splatting
- benchmark
extra_gated_heading: "Accept the terms to download the ActiveBench evaluation package"
extra_gated_prompt: >-
  This package is for non-commercial research and education only.
  Each scene archive is under the terms of its scene:
  the [Matterport agreement](%(matterport_agreement)s) (`mp3d_17DRP5sb8fy`),
  the [InteriorGS Terms of Use](%(interiorgs_terms)s) (`interior_0007`, `interior_0044`, `interior_0637`),
  [CC BY-NC 4.0](%(cc_by_nc)s) (`apartment_1`, `skokloster-castle`).
  The scenes themselves are obtained from their sources.
extra_gated_fields:
  "I accept these terms and use the package for non-commercial research and education only": checkbox
extra_gated_button_content: "Accept the terms and get access"
---

# ActiveBench evaluation package

Paper: [ActiveBench: Benchmarking Indoor Active Reconstruction in a World That Does Not Wait](%(paper)s)
(arXiv:2612.04350). Project page: <%(page)s>.

This package holds what the flights of the paper were scored against: the frozen episodes, the evaluation cameras
and the reference images of the six scenes. It is published apart from the code because of its size and because
the reference images are rendered from third-party scenes with their own terms. With it, a campaign started from
the ActiveBench repository uses the paper's protocol; the tool `scripts/install_evaluation.py` of that repository
fetches, verifies and installs it and compares a frozen campaign plan with the paper's.

Everything in this package is for non-commercial research and education only (`LICENSE`, and "Terms" below).

## Contents

Two campaign exports, as the paper's campaign had them:

| Directory | Campaign document | Scenes | Episodes |
| --- | --- | --- | --- |
%(exports)s

| Archive | Size | Files | Content |
| --- | --- | --- | --- |
%(archives)s

In each export: `campaign.yaml` and `provenance/` (the campaign document and the editor project it was exported
from), `configs/` (one frozen episode per scene and level D0 to D3), `trajectories/` (compiled routes of the
people), `evaluation/<scene>/` (the saved camera sets: `uniform.json` for the cube set, `regional.json` for the
regional set) and `evaluation/prepared/` (the references: `assets/` is the cube set of every scene with
`assets.json` as its catalog, `regional/<scene>__s0/` the regional set with exposure masks per level).

`manifest.json` lists every archive and every file inside with its size and sha256. The files are the bytes the
paper's campaign used: the sha256 of every reference file is the one frozen in the campaign's plans
(%(plans)s).
Not packed: %(links)d symbolic links of the preparation's scratch directories; the manifest lists them.
%(unpublished)s
## Verify and install

The files are downloaded with a Hugging Face account that has accepted the terms on this page:

1. Log in on this page and accept the terms; access is granted at once.
2. Create an access token of type "Read" (<https://huggingface.co/settings/tokens>; a fine-grained token needs
   "Read access to contents of all public gated repos you can access").
3. From a checkout of ActiveBench:

       export HF_TOKEN=...        # or `hf auth login`, when huggingface_hub is installed in that Python
       python scripts/install_evaluation.py verify  --cache DOWNLOADS
       python scripts/install_evaluation.py install --cache DOWNLOADS --dest /work

The tool knows the address of this package, sends the token to huggingface.co only (not to the storage host the
files come from) and never prints it. `--from DIRECTORY` takes a copy you already hold, for example one made
with `hf download %(repo)s --repo-type dataset --local-dir DIRECTORY`.

`install` checks every archive and every extracted file against the manifest. The episodes and the reference
catalogs name absolute paths of the campaign's container: the exports at
`%(paths)s`,
the scene data at `/data` (`/data/habitat-sim`, `/data/habitat-gs`, `/data/data`) and the checkout at
`/opt/activebench`. Install to `/work` inside that container (or mount the installed directory there);
`docker/README.md` of the repository describes the other mounts. `check-inputs` tells whether the scene data is
where the episodes expect it, and `check-plan` compares a frozen campaign plan with the paper's. The scenes
themselves are not in this package: `scripts/install_scenes.py` of the repository fetches them from their sources.

## Terms

Everything in this package is for non-commercial research and education only.

The documents archive is ActiveBench's own material: campaign documents, frozen episodes, camera catalogs, routes
of the people and catalogs of sha256. Each scene archive holds what ActiveBench rendered from one third-party
scene at the saved evaluation cameras: reference images, depth maps, surface samples and exposure masks. It holds
no scene file. The terms of the scene apply to its archive, named here as the scene's sources state them
(looked up on %(created)s; the sources are what counts). `LICENSE` holds the same per archive.

| Scene archive | Rendered from | Changed by ActiveBench | Terms of the scene |
| --- | --- | --- | --- |
%(terms)s

Attribution, where each scene itself is obtained, and the sources of its terms:

%(attribution)s

## Cite

```bibtex
@article{kuang2026activebench,
  title   = {ActiveBench: Benchmarking Indoor Active Reconstruction in a World That Does Not Wait},
  author  = {Kuang, Liming and Velikova, Yordanka and Collorone, Luca and Moreau, Arthur and P{\\'e}rez-Pellitero, Eduardo and Busam, Benjamin},
  journal = {arXiv preprint arXiv:2612.04350},
  year    = {2026}
}
```
'''

LICENSE = '''Terms of the ActiveBench evaluation package
===========================================

Everything in this package is for non-commercial research and education only.

1. ActiveBench's own material

   The documents archive (%(prefix)s-documents.tar: campaign documents, frozen episodes, camera catalogs, routes
   of the people, catalogs of sha256), manifest.json and README.md are by the authors of ActiveBench
   (arXiv:2612.04350, %(page)s).

2. Scene archives

   Each scene archive holds reference images, depth maps, surface samples and exposure masks that ActiveBench
   rendered from one third-party scene at the saved evaluation cameras. It holds no scene file. The terms of the
   scene apply to its archive. They are named below as the scene's sources state them (looked up on %(created)s);
   the sources are what counts.

%(scenes)s
'''

LICENSE_SCENE = '''   %(archive)s
     Rendered from:          %(rendered_from)s
     Changed by ActiveBench: %(changed)s
     Terms of the scene:     %(terms)s
     Attribution:            %(attribution)s
     The scene itself:       %(obtain)s
     Sources:                %(sources)s
'''


def plain(text):
    """Markdown code marks removed, for the plain-text LICENSE."""
    return text.replace('`', '')


def wrapped(text, indent, width=112):
    """Continuation lines of a labelled field aligned under its first word."""
    lines, line = [], ''
    for word in text.split(' '):
        if line and len(line) + 1 + len(word) > width - indent:
            lines.append(line)
            line = word
        else:
            line = (line + ' ' + word).strip()
    lines.append(line)
    return ('\n' + ' ' * indent).join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--export', action='append', required=True, metavar='ID=DIR',
                        help='an export directory; ID is its directory name in the package (%s)' % ', '.join(CONTAINER_PATHS))
    parser.add_argument('--plan', action='append', default=[], type=Path,
                        help='a frozen plan of the paper\'s campaign (campaign.json); repeatable')
    parser.add_argument('--out', required=True, type=Path, help='new package directory')
    parser.add_argument('--rate-mb-s', type=float, default=80., help='I/O pace; 0 = unpaced')
    parser.add_argument('--created', default=time.strftime('%Y-%m-%d'), help='date written into the manifest')
    args = parser.parse_args(argv)
    exports = {}
    for item in args.export:
        export_id, _, directory = item.partition('=')
        if export_id not in CONTAINER_PATHS or not Path(directory, 'campaign.yaml').is_file():
            parser.error('--export %s: unknown ID or no campaign.yaml' % item)
        exports[export_id] = Path(directory).resolve()
    out = args.out.resolve()
    if out.exists():
        parser.error('%s exists' % out)
    needed = sum(path.stat().st_size for root in exports.values() for path in root.rglob('*')
                 if path.is_file() and not path.is_symlink())
    free = os.statvfs(out.parent).f_bavail * os.statvfs(out.parent).f_frsize
    if free < 2 * needed + (1 << 30):
        raise SystemExit('not enough free space below %s: %.1f GB free, %.1f GB to write' % (out.parent, free / 1e9, needed / 1e9))
    out.mkdir(parents=True)
    pacer = Pacer(args.rate_mb_s)
    members, links, info = {}, [], {}     # archive name -> [(member, source)], symlinks, per-export facts
    for export_id, root in exports.items():
        files, export_links = scan(export_id, root)
        links.extend(export_links)
        campaign = (root / 'campaign.yaml').read_text()
        preparation = json.loads((root / 'evaluation/prepared/preparation.json').read_text())
        scenes = sorted({classify(relative)[1] for relative, _ in files} - {None})
        info[export_id] = {
            'directory': export_id, 'container_path': CONTAINER_PATHS[export_id],
            'campaign_name': re.search(r'^name:\s*(\S+)', campaign, re.M).group(1),
            'campaign_sha256': hashlib.sha256(campaign.encode()).hexdigest(),
            'editor_project_sha256': preparation['binding']['project_sha256'],
            'scenes': scenes, 'episodes': sorted(path.stem for path in (root / 'configs').glob('*.yaml'))}
        for relative, full in files:
            kind, scene = classify(relative)
            name = '%s-%s.tar' % (PREFIX, 'scene-' + scene if kind == 'scene' else kind)
            members.setdefault(name, []).append((export_id + '/' + relative, full, kind, scene))
    manifest_files, archives = {}, []
    for name in sorted(members):
        writer = HashingWriter(out / name, pacer)
        with tarfile.open(fileobj=writer, mode='w', format=tarfile.PAX_FORMAT) as archive:
            for member, full, kind, scene in sorted(members[name]):
                size, digest = add_member(archive, member, full, pacer)
                manifest_files[member] = {'archive': name, 'bytes': size, 'sha256': digest}
        writer.close()
        kind, scene = members[name][0][2], members[name][0][3]
        row = {'name': name, 'role': kind, 'bytes': writer.bytes, 'sha256': writer.sha.hexdigest(),
               'files': len(members[name])}
        if kind == 'scene':
            row.update(scene=scene, export=members[name][0][0].split('/')[0], terms=SCENE_TERMS.get(scene))
        if kind in UNPUBLISHED_ROLES:
            row['published'] = False
        archives.append(row)
        print('%-44s %8.1f MB %5d files  %s' % (name, writer.bytes / 1e6, row['files'], row['sha256'][:16]))
    paper = paper_identities(args.plan) if args.plan else {}
    checked = {'plans': len(args.plan), 'reference_files': 0, 'identical': 0, 'different': [], 'missing': []}
    for project, entry in paper.items():
        export_id = next((key for key, value in info.items() if value['editor_project_sha256'] == project), None)
        if export_id is None:
            raise SystemExit('a plan binds to an export that is not packed (project %s)' % project[:12])
        info[export_id]['paper'] = {key: value for key, value in entry.items() if key not in ('cube_files', 'regional_files')}
        expected = {'%s/evaluation/prepared/assets/%s' % (export_id, name): sha for name, sha in entry['cube_files'].items()}
        for group, files in entry['regional_files'].items():
            expected.update({'%s/evaluation/prepared/regional/%s/%s' % (export_id, group, name): sha
                             for name, sha in files.items()})
        for member, sha in expected.items():
            checked['reference_files'] += 1
            if member not in manifest_files:
                checked['missing'].append(member)
            elif manifest_files[member]['sha256'] != sha:
                checked['different'].append(member)
            else:
                checked['identical'] += 1
    manifest = {'schema': SCHEMA, 'name': PREFIX, 'created': args.created, 'exports': info, 'archives': archives,
                'files': dict(sorted(manifest_files.items())), 'omitted_symlinks': links,
                'checked_against_plans': checked, 'scene_terms': SCENE_TERMS}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1, sort_keys=True) + '\n')
    published = [row for row in archives if row.get('published', True)]
    unpublished = [row for row in archives if not row.get('published', True)]
    scene_rows = [row for row in published if row['role'] == 'scene' and row.get('terms')]
    (out / 'README.md').write_text(README % {
        'paper': PAPER_URL, 'page': PROJECT_PAGE, 'repo': PUBLISHED_AT.split('/datasets/')[1],
        'matterport_agreement': MATTERPORT_AGREEMENT, 'interiorgs_terms': INTERIORGS_TERMS, 'cc_by_nc': CC_BY_NC,
        'exports': '\n'.join('| `%s` | `%s` | %s | %d |' % (key, value['campaign_name'], ', '.join(
            '`%s`' % scene for scene in value['scenes']), len(value['episodes'])) for key, value in sorted(info.items())),
        'archives': '\n'.join('| `%s` | %.0f MB | %d | %s |' % (
            row['name'], row['bytes'] / 1e6, row['files'],
            'documents of both exports' if row['role'] == 'documents' else 'references of `%s`' % row['scene'])
            for row in published),
        'plans': ('checked for %d files against %d plans' % (checked['reference_files'], checked['plans'])
                  if args.plan else 'not checked in this build'),
        'links': len(links), 'paths': '` and `'.join(value['container_path'] for value in info.values()),
        'created': args.created,
        'unpublished': ''.join(
            '\nNot part of the published set: `%s`, the logs and process receipts of the rendering\n(%d files). '
            'The manifest lists it with `published: false`, so that it describes the complete exports; nothing\n'
            'needs it.\n' % (row['name'], row['files']) for row in unpublished),
        'terms': '\n'.join('| `%s` | %s | %s | %s |' % (row['name'], row['terms']['rendered_from'],
                           row['terms']['changed'], row['terms']['terms']) for row in scene_rows),
        'attribution': '\n'.join('- `%s`: %s. The scene: %s. Sources: %s.' % (
            row['scene'], row['terms']['attribution'], row['terms']['obtain'],
            ', '.join('<%s>' % source for source in row['terms']['sources'])) for row in scene_rows)})
    (out / 'LICENSE').write_text(LICENSE % {
        'prefix': PREFIX, 'page': PROJECT_PAGE, 'created': args.created,
        'scenes': '\n'.join(LICENSE_SCENE % dict(
            archive=row['name'], sources=('\n' + ' ' * 29).join(row['terms']['sources']),
            **{key: wrapped(plain(row['terms'][key]), 29)
               for key in ('rendered_from', 'changed', 'terms', 'attribution', 'obtain')})
            for row in scene_rows).rstrip('\n')})
    total = sum(row['bytes'] for row in archives)
    print('package: %d archives, %.2f GB, %d files, %d symlinks not packed -> %s' % (
        len(archives), total / 1e9, len(manifest_files), len(links), out))
    if args.plan:
        print('against %d plans: %d reference files, %d identical, %d different, %d missing' % (
            checked['plans'], checked['reference_files'], checked['identical'], len(checked['different']),
            len(checked['missing'])))
    return 1 if checked['different'] or checked['missing'] else 0


if __name__ == '__main__':
    sys.exit(main())
