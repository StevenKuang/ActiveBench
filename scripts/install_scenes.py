#!/usr/bin/env python3
"""Verify, install and export the packaged ActiveBench scenes: the four scenes of the default campaign
(configs/campaign/default.yaml) and the two of the extension campaign (configs/campaign/extension.yaml:
interior_0637, skokloster-castle).

The repository packages everything small that the campaigns need under
``scenes/<scene_id>/`` (scene manifest, collision proxies and receipts, editor actor
geometry, the apartment_1 seal patch and its builder, and the exported D0-D3 episodes).
Third-party meshes, Gaussian scenes, ReplicaCAD objects and Habitat humanoids are not
committed; this tool locates them through the path variables, checks every file's
sha256, and optionally fetches what is missing from its upstream distribution.

Path variables (``source env.sh`` exports them; the container images set them):
  ACTIVEBENCH_ROOT  repository root (default: this checkout)
  ACTIVEBENCH_DATA  large external data root (required; no default)
  HABITAT_SIM_ROOT  directory holding the Habitat data/ tree (default ~/Projects/habitat-sim)
  HABITAT_GS_ROOT   directory holding the Gaussian scenes' data/ tree (default ~/Projects/habitat-gs)

Commands:
  verify            check assets, packaged files and every exported episode (default)
  install           verify, then build/copy derived assets; --fetch downloads missing ones

``install --fetch`` needs only what the package itself needs (numpy, PyYAML): it downloads exactly the files the
scene manifests declare, from pinned revisions of their sources, and checks the size and sha256 of each. It needs
no simulator, no large-file extension of the version control tool and no account. The terms of each source apply
to what it fetches; they are printed first.
  build-apartment-v5  rebuild the sealed apartment_1 stage from the original and check sha256
  export-episodes   recompile scenes/*/episodes from each scene's campaign document (editor backend)
  write-manifests   maintainer: regenerate scenes/*/scene.yaml from the campaign and local files

Each scene belongs to one campaign document (campaign_of). The extension scenes have their own document so that
the default document, whose digest is part of every compiled episode of its four scenes, stays unchanged.

No command starts a simulator or uses a GPU.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

import yaml  # noqa: E402
from activebench.configuration import file_digest as sha256, verification_pass

DEFAULT_SCENES = ('apartment_1', 'mp3d_17DRP5sb8fy', 'interior_0007', 'interior_0044')
EXTENSION_SCENES = ('interior_0637', 'skokloster-castle')
SCENES = DEFAULT_SCENES + EXTENSION_SCENES
CAMPAIGN = ROOT / 'configs/campaign/default.yaml'
EXTENSION_CAMPAIGN = ROOT / 'configs/campaign/extension.yaml'
# configs/working.yaml:3 launches this episode; it is the exported apartment_1 D0 plus a header.
LAUNCHER_DEFAULT = ROOT / 'configs/activebench/apartment_dynamic.yaml'
LAUNCHER_HEADER = '''\
# Launcher default episode (configs/working.yaml:3): the default campaign's apartment_1 D0 episode,
# identical below this header to scenes/apartment_1/episodes/apartment_1__d0__s0.yaml. Written by
# `python scripts/install_scenes.py export-episodes`; edit configs/campaign/default.yaml instead.
# Sealed apartment_1 v5 stage and v5 collision proxy, 300 s realtime_wall_v1, constant-rate executor (0.5 m/s,
# 60 deg/s yaw / pitch, no motion.dynamics), pitch range -90..+25 deg with pitch_enforcement saturate_v1
# (commanded pitch beyond the range executes to the bound, for every method),
# swept3d_v1 + reject_whole_action_v1 (docs/BENCHMARK.md),
# async sensor writer (32 jobs / 16 IO workers), cleanup grace 60 s, 300 s source age / action TTL with
# no_upper_bound_v1 and max_rgb_queue 3602.
# Paths use ${HABITAT_SIM_ROOT} and ${ACTIVEBENCH_ROOT} (env.sh; docs/DEPLOYMENT.md).
# Until 2026-11-06 this file held the 2026-09-28 dynamic apartment episode (original asset, 120 s,
# 0.35 m/s, 30 deg/s, no collision, recorded humans, cups/plates); it remains in version history.
'''
DIFFICULTIES = ('d0', 'd1', 'd2', 'd3')
VARIABLES = ('ACTIVEBENCH_ROOT', 'ACTIVEBENCH_DATA', 'HABITAT_SIM_ROOT', 'HABITAT_GS_ROOT')

# Upstream distributions of the third-party files (never committed here).
SOURCES = {
    'habitat_test_scenes': dict(
        fetch='habitat_datasets_download', uid='habitat_test_scenes',
        url='https://huggingface.co/datasets/ai-habitat/habitat_test_scenes',
        revision='910c783fb954da8497ea5f811b843a76590ddddc',
        license='CC BY-NC 4.0 (dataset card); apartment_1 is a decimated Replica scan'),
    'mp3d_example_scene': dict(
        fetch='habitat_datasets_download', uid='mp3d_example_scene',
        url='https://aihabitat.org/datasets/mp3d (habitat-sim example scene 17DRP5sb8fy, v1.1)',
        license='Matterport3D Terms of Use (MP_TOS.pdf ships with the download); not redistributable here'),
    'replica_cad_dataset': dict(
        fetch='habitat_datasets_download', uid='replica_cad_dataset',
        url='https://huggingface.co/datasets/ai-habitat/ReplicaCAD_dataset',
        revision='6be07e532c83c5799a6e96152f926d07838c2084',
        license='dataset card CC BY 4.0, installed LICENSE.txt CC BY-NC 4.0 (both retained; see THIRD_PARTY.md)'),
    'habitat_humanoids': dict(
        fetch='habitat_humanoids', url='https://huggingface.co/datasets/ai-habitat/habitat_humanoids',
        revision='79cd237f3cd009f1119ebedf0e7f0eff5f6581d7',
        license='see the upstream README (avatar/texture and motion terms differ); installed by scripts/setup_humans.py'),
    'interiorgs_gs_scenes': dict(
        fetch='huggingface_snapshot', repo='RukawaY/gs_scenes', repo_type='dataset',
        url='https://huggingface.co/datasets/RukawaY/gs_scenes',
        license='InteriorGS (SpatialVerse/Manycore) terms; check upstream before redistribution or publication use'),
}

# How `install --fetch` gets the files of each source (not written into the scene manifests). `root` is where
# the source's files live below the path roots. `link` is the directory link that the upstream download tool
# creates and that the episodes name: a collision proxy is bound to the resolved paths of its scene files, which
# lie below `root`, so the link is part of the layout. It is created as a relative link, so that a data directory
# keeps working when it is mounted somewhere else (the container images mount it at /data).
FETCH = {
    'habitat_test_scenes': dict(
        kind='hub', repo='ai-habitat/habitat_test_scenes', revision=SOURCES['habitat_test_scenes']['revision'],
        root='${HABITAT_SIM_ROOT}/data/versioned_data/habitat_test_scenes',
        link='${HABITAT_SIM_ROOT}/data/scene_datasets/habitat-test-scenes', notices=('README.md',),
        read='https://creativecommons.org/licenses/by-nc/4.0/'),
    'replica_cad_dataset': dict(
        kind='hub', repo='ai-habitat/ReplicaCAD_dataset', revision=SOURCES['replica_cad_dataset']['revision'],
        root='${HABITAT_SIM_ROOT}/data/versioned_data/replica_cad_dataset', notices=('LICENSE.txt', 'README.md'),
        read='LICENSE.txt, fetched with the files'),
    'mp3d_example_scene': dict(
        kind='zip', url='https://dl.fbaipublicfiles.com/habitat/mp3d/mp3d_example_v1.1.zip', bytes=67765004,
        root='${HABITAT_SIM_ROOT}/data/versioned_data/mp3d_example_scene_1.1',
        link='${HABITAT_SIM_ROOT}/data/scene_datasets/mp3d_example',
        read='http://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf (the same file is in the download)'),
    'interiorgs_gs_scenes': dict(
        kind='hub', repo='RukawaY/gs_scenes', revision='ea6453855938dd3d4395c4c449fedefb7e6603b7',
        root='${HABITAT_GS_ROOT}/data/scene_datasets/gs_scenes', notices=('README.md',),
        read='https://kloudsim-usa-cos.kujiale.com/InteriorGS/InteriorGS_Terms_of_Use.pdf'),
    'habitat_humanoids': dict(kind='humanoids', root='${ACTIVEBENCH_DATA}/assets/habitat_humanoids',
                              read='README.md, fetched with the files'),
}
HUB = 'https://huggingface.co'
USER_AGENT = 'activebench-install-scenes'


# Per-scene facts that are not derivable from the campaign document (write-manifests input).
NOTES = {
    'apartment_1': dict(
        label='apartment_1: Habitat test scene, void-sealed v5 (canonical since 2026-11-05)',
        simulator='habitat-sim mesh stage (.glb); habitat or habitat-gs interpreter',
        stage_source='habitat_test_scenes',
        derived=dict(
            asset='apartment_1_sealed_v5', builder='seal/build_sealed_v5.py',
            from_sha256='c0b1314d1b948170e4110d1cf1a001c54ef02788092d49586ad73591b871785e',
            from_bytes=50006356, from_source='habitat_test_scenes',
            original_backups=['${ACTIVEBENCH_DATA}/scene_originals/habitat_test_scenes/apartment_1.glb',
                              '${ACTIVEBENCH_DATA}/apartment_void_seal_20261105/original_asset/apartment_1.glb'],
            install='replace the canonical apartment_1.glb in place (same name, as on the reference machine); '
                    'the original is kept at the first original_backups path',
            patch=['seal/patch_mesh_v5.npz', 'seal/tile_1.png', 'seal/tile_11.png', 'seal/wall_tile.json'],
            provenance='void entry faces -> extruded seal mesh (patch_mesh_v5.npz) -> wall tiles from the scene '
                       'atlas -> build recipe scene_tiles_v1 extrude_v1; build receipt '
                       'seal/apartment_1_sealed_v5.receipt.json',
            reproduction='seal/build_sealed_v5.py reproduces sha256 c5a7fa43... byte for byte from the original '
                         '(checked 2026-11-06 with numpy 1.26.4, 2.2.6 and 2.3.5)',
            license='tile_1.png / tile_11.png are crops of apartment_1\'s own texture atlas (Habitat Test Scenes, '
                    'CC BY-NC 4.0) and keep those terms; the seal geometry was made for ActiveBench',
            navmesh='unchanged original apartment_1.navmesh'),
        notes=['Every apartment_1 result before 2026-11-05 used the original asset; it is a different scene.',
               'd3 apartment_1_object_3 keeps the 2026-10-29 GUI route (two airborne waypoints, y 0.584 / 0.008 '
               'against a support height of about -1.69; ~3 cm far-wall graze); kept as authored.']),
    'mp3d_17DRP5sb8fy': dict(
        label='mp3d_17DRP5sb8fy: Matterport3D example scene (habitat-sim example, v1.1)',
        simulator='habitat-sim mesh stage (.glb) with the mp3d scene dataset config',
        stage_source='mp3d_example_scene',
        stage_extra_files=['${HABITAT_SIM_ROOT}/data/scene_datasets/mp3d_example/17DRP5sb8fy/17DRP5sb8fy.house',
                           '${HABITAT_SIM_ROOT}/data/scene_datasets/mp3d_example/17DRP5sb8fy/17DRP5sb8fy_semantic.ply'],
        proxy_limitation=('mp3d-fine015: 1.5 cm voxels, 5 mm surface half-band, 640x480 clean-depth rayfusion; an '
                          'approximate mesh-depth voxel proxy, not an exact solid-mesh oracle. The stationary '
                          '30-second runtime-start/contact gate passed; the full conservative human NavMesh route '
                          'qualification did NOT pass. Exact animated-mesh collision freedom is not certified.'),
        notes=['The coarse campaign_v8 proxy (8a9f5093...) fails the author start sphere; the default uses '
               'mp3d-fine015 (95bc6adc...).']),
    'interior_0007': dict(
        label='interior_0007: InteriorGS interior_0007_840137 (KTV), Gaussian stage',
        simulator='habitat-gs Gaussian stage (.gs.ply); requires the habitat-gs interpreter (CUDA)',
        stage_source='interiorgs_gs_scenes', dataset_config_source='interiorgs_gs_scenes',
        dataset_config_packaged='dataset/train_activebench_noncollide.scene_dataset_config.json',
        notes=['Collision proxy is the GS ellipsoid-union surrogate (report group gs_surrogate), not mesh GT.',
               'The non-collidable dataset config is made by scripts/gs_make_noncollide_config.py from the upstream '
               'train config); its exact bytes are packaged and installed when missing.']),
    'interior_0044': dict(
        label='interior_0044: InteriorGS interior_0044_839926 (supermarket), Gaussian stage',
        simulator='habitat-gs Gaussian stage (.gs.ply); requires the habitat-gs interpreter (CUDA)',
        stage_source='interiorgs_gs_scenes', dataset_config_source='interiorgs_gs_scenes',
        dataset_config_packaged='dataset/train_activebench_noncollide.scene_dataset_config.json',
        notes=['Collision proxy is the GS ellipsoid-union surrogate (report group gs_surrogate), not mesh GT.',
               'The non-collidable dataset config is made by scripts/gs_make_noncollide_config.py from the upstream '
               'train config); its exact bytes are packaged and installed when missing.']),
    'interior_0637': dict(
        label='interior_0637: InteriorGS interior_0637_841444 (multi-room flat), Gaussian stage, derived sealed_v2',
        simulator='habitat-gs Gaussian stage (.gs.ply); requires the habitat-gs interpreter (CUDA)',
        stage_source='interiorgs_gs_scenes', dataset_config_source='interiorgs_gs_scenes',
        dataset_config_packaged='dataset/val_activebench_noncollide.scene_dataset_config.json',
        navmesh_upstream='${HABITAT_GS_ROOT}/data/scene_datasets/gs_scenes/val/interior_0637_841444/'
                         'interior_0637_841444.navmesh',
        derived=dict(
            kind='gs_edit_v1', asset='interior_0637_841444_sealed_v2', builder='stage/build_interior_0637_sealed.py',
            from_path='${HABITAT_GS_ROOT}/data/scene_datasets/gs_scenes/val/interior_0637_841444/'
                      'interior_0637_841444.gs.ply',
            from_sha256='3b2cf90890d6384cab01ccca4611f3fef30cc3a43fe171fa188429c4399cd9ae',
            from_bytes=222297323, from_source='interiorgs_gs_scenes',
            upstream_revision='RukawaY/gs_scenes val split, revision ea6453855938dd3d4395c4c449fedefb7e6603b7',
            install='built next to the upstream scene (its own directory); the upstream files stay unchanged',
            provenance='entrance door of the living room closed with a leaf of opaque Gaussians (16,614 splats, '
                       '1 cm spacing), 307 floater splats removed inside two open sliding-door panels (kitchen, '
                       'balcony); chosen from rendered views',
            reproduction='stage/build_interior_0637_sealed.py reproduces sha256 44b11c30... byte for byte from the '
                         'upstream file (checked 2026-11-11, numpy 2.x); it refuses any other input',
            license='an edit of the InteriorGS scene; the InteriorGS terms apply to the derived file',
            navmesh='copied locally from the pinned upstream navigation mesh. The kitchen has no NavMesh.'),
        notes=['Collision proxy is the GS ellipsoid-union surrogate (report group gs_surrogate), not mesh GT; built '
               'on the derived stage with the declared workspace box and its closure, no hand-declared boxes.',
               'The non-collidable dataset config is made by scripts/gs_make_noncollide_config.py from the upstream '
               'val config); its exact bytes are packaged and installed when missing.',
               'Extension scene (configs/campaign/extension.yaml), added 2026-11-11.']),
    'skokloster-castle': dict(
        label='skokloster-castle: Habitat test scene (photogrammetry hall) at metric scale, mesh stage',
        simulator='habitat-sim mesh stage (stage config + glTF wrapper of the upstream .glb); habitat or '
                  'habitat-gs interpreter',
        stage_source='habitat_test_scenes',
        stage_config=dict(packaged='stage/skokloster-castle-metric.stage_config.json',
                          render_packaged='stage/skokloster-castle-metric.gltf',
                          nav_packaged='stage/skokloster-castle-metric.navmesh'),
        stage_extra_files=['${HABITAT_SIM_ROOT}/data/versioned_data/habitat_test_scenes/skokloster-castle.glb'],
        notes=['Metric stage: the upstream GLB is unscaled; the wrapper applies 0.6277667473740235 m per source unit '
               '(the publisher\'s AR / VR scale). The stage config, the glTF '
               'wrapper (buffer URI ../../versioned_data/habitat_test_scenes/skokloster-castle.glb) and the metric '
               'NavMesh were made for ActiveBench; their exact bytes are packaged and installed when missing.',
               'The metric NavMesh has a second, larger island on the roof; actors, start and evaluation centres '
               'are on the floor level.',
               'An early version of RAUM flew the unscaled scene once on 2026-10-22; no method flew the '
               'metric stage before 2026-11-11.',
               'Extension scene (configs/campaign/extension.yaml), added 2026-11-11.']),
}


# ---------------------------------------------------------------------------------------------
# Environment and small helpers


def resolve_environment(require_data=True):
    """Fill the documented defaults (never override an exported value) and return the mapping."""
    defaults = dict(ACTIVEBENCH_ROOT=str(ROOT), HABITAT_SIM_ROOT=str(Path.home() / 'Projects/habitat-sim'),
                    HABITAT_GS_ROOT=str(Path.home() / 'Projects/habitat-gs'))
    for key, value in defaults.items():
        os.environ.setdefault(key, value)
    if Path(os.environ['ACTIVEBENCH_ROOT']).resolve() != ROOT:
        print('note: ACTIVEBENCH_ROOT=%s is not this checkout (%s); episodes resolve there'
              % (os.environ['ACTIVEBENCH_ROOT'], ROOT), file=sys.stderr)
    if require_data and not os.environ.get('ACTIVEBENCH_DATA'):
        raise SystemExit('ACTIVEBENCH_DATA is not set: `source env.sh` or export the external data root')
    return {key: os.environ.get(key) for key in VARIABLES}


def expand(value):
    from activebench.configuration import expand_values
    return expand_values(value)


def portable(path):
    """Inverse of expand for the four variables (longest root first)."""
    text = str(path)
    roots = sorted(((os.environ[v], v) for v in VARIABLES if os.environ.get(v)), key=lambda item: -len(item[0]))
    for root, variable in roots:
        root = root.rstrip('/')
        if text == root or text.startswith(root + '/'):
            return '${%s}%s' % (variable, text[len(root):])
    raise ValueError('path is outside every declared root: ' + text)


def load_manifest(scene_id):
    return yaml.safe_load((ROOT / 'scenes' / scene_id / 'scene.yaml').read_text())


def campaign_of(scene_id, override=None):
    """The tracked campaign document a scene belongs to (an explicit --campaign overrides it)."""
    if override is not None:
        return Path(override)
    return EXTENSION_CAMPAIGN if scene_id in EXTENSION_SCENES else CAMPAIGN


def campaign_project(path=CAMPAIGN):
    from campaign_editor.backends.activebench.document import load_project
    return load_project(path)


# ---------------------------------------------------------------------------------------------
# Verification


def check_file(record):
    """Return (status, detail) for one declared file: ok, missing or mismatch."""
    path = Path(expand(record['path']))
    if not path.is_file():
        return 'missing', str(path)
    if 'bytes' in record and path.stat().st_size != record['bytes']:
        return 'mismatch', '%s has %d bytes, expected %d' % (path, path.stat().st_size, record['bytes'])
    actual = sha256(path)
    if actual != record['sha256']:
        return 'mismatch', '%s has sha256 %s, expected %s' % (path, actual, record['sha256'])
    return 'ok', str(path)


def check_episode(path):
    """The runtime's own loader, input hashes, proxy binding and human grounding (CPU only)."""
    from activebench.configuration import input_file_hashes, load_yaml
    from activebench.episode import EpisodeSpec
    from activebench.collision import FrozenVoxelCollider
    from activebench.humans import validate_grounding_assets
    problems = []
    payload = load_yaml(path)
    spec = EpisodeSpec.from_dict(payload)
    hashes = input_file_hashes(payload)
    if spec.collision == 'swept3d_v1':
        config = spec.collision_config
        collider = FrozenVoxelCollider.load(config['proxy_path'], config['proxy_sha256'],
                                            body_radius=config['body_radius_m'], margin=config['contact_margin_m'])
        source, recipe = collider.metadata['source'], collider.metadata['proxyrecipe']
        if (recipe.get('qualified_for_runtime') is not True or recipe.get('unknown_blocked') is not True
                or source.get('clean_static_gt') is not True or source.get('dynamic_actors_removed') is not True):
            problems.append('proxy is not qualified clean static geometry with blocked unknowns')
        if (recipe.get('body_radius_m') != config['body_radius_m']
                or recipe.get('contact_margin_m') != config['contact_margin_m']):
            problems.append('proxy clearance recipe differs from the episode body')
        static_files = input_file_hashes({'habitat': asdict(spec.scene.habitat)})
        try:  # the runtime's own binding rule when this platform version has one
            from activebench.realtime_runner import proxy_scene_binding
        except ImportError:
            proxy_scene_binding = None
        if proxy_scene_binding is not None:
            try:
                proxy_scene_binding(source, static_files, spec.scene.habitat.scene_path)
            except ValueError as exc:
                problems.append('proxy scene binding: %s (proxy %s, current %s)' % (
                    exc, json.dumps(source.get('scene_files')), json.dumps(static_files)))
        else:
            if source.get('scene_files') != static_files:
                problems.append('proxy scene_files %s differ from current scene %s' % (
                    json.dumps(source.get('scene_files')), json.dumps(static_files)))
            if source.get('scene_path') != str(Path(spec.scene.habitat.scene_path).resolve()):
                problems.append('proxy scene_path %s differs from %s' % (
                    source.get('scene_path'), Path(spec.scene.habitat.scene_path).resolve()))
    else:
        problems.append('episode has no swept3d_v1 collision')
    for human in spec.scene.humans:
        try:
            validate_grounding_assets(human)
        except (ValueError, OSError) as exc:
            problems.append('human %s grounding: %s' % (human.name, exc))
    return dict(path=str(path), input_files=len(hashes), problems=problems)


@verification_pass()
def verify(scenes, *, episodes=True, quiet=False):
    report, failed = {}, False
    for scene_id in scenes:
        manifest = load_manifest(scene_id)
        result = dict(external={}, packaged={}, episodes=[])
        for record in manifest['external_assets']:
            status, detail = check_file(record)
            result['external'][record['path']] = status
            if status != 'ok':
                failed = True
                if not quiet:
                    print('  %-8s %s' % (status, detail))
        for relative, record in manifest['packaged'].items():
            status, detail = check_file(dict(record, path=str(ROOT / 'scenes' / scene_id / relative)))
            result['packaged'][relative] = status
            if status != 'ok':
                failed = True
                if not quiet:
                    print('  %-8s %s' % (status, detail))
        if episodes and all(v == 'ok' for v in result['external'].values()):
            for item in manifest['episodes']:
                path = ROOT / 'scenes' / scene_id / item['path']
                try:
                    checked = check_episode(path)
                except (ValueError, OSError, KeyError, TypeError) as exc:
                    checked = dict(path=str(path), problems=['%s: %s' % (type(exc).__name__, exc)])
                result['episodes'].append(checked)
                if checked['problems']:
                    failed = True
                    if not quiet:
                        for problem in checked['problems']:
                            print('  episode  %s: %s' % (item['path'], problem))
        counts = {kind: sum(1 for v in result[kind].values() if v == 'ok') for kind in ('external', 'packaged')}
        bad_episodes = sum(1 for e in result['episodes'] if e['problems'])
        print('%-18s external %d/%d  packaged %d/%d  episodes %s' % (
            scene_id, counts['external'], len(result['external']), counts['packaged'], len(result['packaged']),
            '%d/%d valid' % (len(result['episodes']) - bad_episodes, len(result['episodes']))
            if result['episodes'] else 'not checked'), flush=True)
        report[scene_id] = result
    return report, failed


# ---------------------------------------------------------------------------------------------
# Installation


def _apartment_stage(manifest):
    return next(r for r in manifest['external_assets'] if r.get('derived'))


def install_apartment_v5(manifest, *, original_backup=None, dry_run=False):
    """Make the canonical apartment_1.glb the sealed v5 stage, keeping the original."""
    from importlib import util
    record = _apartment_stage(manifest)
    derived = record['derived']
    target = Path(expand(record['path']))
    status, _ = check_file(record)
    if status == 'ok':
        return 'present'
    builder_path = ROOT / 'scenes/apartment_1' / derived['builder']
    spec = util.spec_from_file_location('build_sealed_v5', builder_path)
    builder = util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    candidates = [target] + [Path(expand(p)) for p in derived['original_backups']]
    original = next((p for p in candidates if p.is_file() and sha256(p) == derived['from_sha256']), None)
    if original is None:
        raise SystemExit('apartment_1: no original asset (sha256 %s) at %s; fetch habitat_test_scenes first'
                         % (derived['from_sha256'], ', '.join(map(str, candidates))))
    backup = Path(expand(original_backup or derived['original_backups'][0]))
    print('apartment_1: building sealed v5 from %s' % original)
    if dry_run:
        return 'would-build'
    glb = builder.build(original)  # verifies the output sha256 before returning
    if original == target:
        if not (backup.is_file() and sha256(backup) == derived['from_sha256']):
            backup.parent.mkdir(parents=True, exist_ok=True)
            if backup.exists():
                raise SystemExit('apartment_1: backup path holds a different file: %s' % backup)
            shutil.copy2(original, backup)
            print('apartment_1: original kept at %s' % backup)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.apartment_1.', suffix='.glb.tmp', dir=target.parent)
    with os.fdopen(descriptor, 'wb') as handle:
        handle.write(glb)
        handle.flush()
        os.fsync(handle.fileno())
    os.chmod(temporary, original.stat().st_mode & 0o777 if original.exists() else 0o644)
    os.replace(temporary, target)
    if check_file(record)[0] != 'ok':
        raise SystemExit('apartment_1: installed stage failed verification')
    return 'built'


def install_gs_edit(scene_id, record, dry_run=False):
    """Build a derived Gaussian stage (kind gs_edit_v1) next to its upstream scene with the packaged builder."""
    derived = record['derived']
    if check_file(record)[0] == 'ok':
        return 'present'
    target, upstream = Path(expand(record['path'])), Path(expand(derived['from_path']))
    if target.exists():
        raise SystemExit('%s exists with different content; refusing to replace it' % target)
    status, detail = check_file(dict(path=derived['from_path'], sha256=derived['from_sha256'],
                                     bytes=derived['from_bytes']))
    if status != 'ok':
        raise SystemExit('%s: upstream file %s: %s; fetch %s first' % (scene_id, status, detail, derived['from_source']))
    print('%s: building %s from %s' % (scene_id, derived['asset'], upstream))
    if dry_run:
        return 'would-build'
    target.parent.mkdir(parents=True, exist_ok=True)
    builder = ROOT / 'scenes' / scene_id / derived['builder']   # deterministic; refuses any other input
    subprocess.run([sys.executable, str(builder), str(upstream), str(target)], check=True, stdout=subprocess.DEVNULL)
    if check_file(record)[0] != 'ok':
        target.unlink()
        raise SystemExit('%s: built stage failed verification (removed)' % scene_id)
    return 'built'


def install_copies(manifest, scene_id, dry_run=False):
    """Install small files from the repository or a verified local copy of an upstream asset."""
    done = []
    for record in manifest['external_assets']:
        if 'packaged_copy' in record:
            source = ROOT / 'scenes' / scene_id / record['packaged_copy']
        elif 'upstream_copy' in record:
            source = Path(expand(record['upstream_copy']))
        else:
            continue
        if check_file(record)[0] == 'ok':
            continue
        target = Path(expand(record['path']))
        status, detail = check_file(dict(record, path=str(source)))
        if status != 'ok':
            raise SystemExit('invalid copy source: ' + detail)
        if target.exists() or target.is_symlink():
            raise SystemExit('%s exists with different content; refusing to replace it' % target)
        if not dry_run:
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open('rb') as src, target.open('xb') as dst:
                shutil.copyfileobj(src, dst)
        done.append(str(target))
    return done


def missing_upstream_files(scenes):
    """Per source, the declared upstream files that are not installed yet: {source: [dict(path, sha256, bytes)]}.

    A file that is present with other content is refused, never replaced.
    """
    missing = {}

    def need(source, path, digest, size):
        rows = missing.setdefault(source, [])
        if all(row['path'] != path for row in rows):
            rows.append(dict(path=path, sha256=digest, bytes=size))

    for scene_id in scenes:
        manifest = load_manifest(scene_id)
        for record in manifest['external_assets']:
            if 'packaged_copy' in record:
                continue
            derived = record.get('derived') or {}
            if derived.get('kind') == 'gs_edit_v1':
                if check_file(record)[0] != 'ok':
                    status, detail = check_file(dict(path=derived['from_path'], sha256=derived['from_sha256'],
                                                     bytes=derived['from_bytes']))
                    if status == 'mismatch':
                        raise SystemExit('refusing to build from a changed upstream file: ' + detail)
                    if status == 'missing':
                        need(derived['from_source'], derived['from_path'], derived['from_sha256'],
                             derived['from_bytes'])
                continue
            if derived:
                # The sealed stage replaces the upstream file in place: the original is fetched to the stage's path.
                backups = [Path(expand(p)) for p in derived['original_backups']]
                if not Path(expand(record['path'])).exists() and not any(p.is_file() for p in backups):
                    need(derived['from_source'], record['path'], derived['from_sha256'], derived['from_bytes'])
                continue
            status, detail = check_file(record)
            if status == 'mismatch':
                raise SystemExit('refusing to replace a changed file: ' + detail)
            if status == 'missing':
                upstream = record.get('upstream_copy', record['path'])
                if upstream != record['path']:
                    status, detail = check_file(dict(record, path=upstream))
                    if status == 'mismatch':
                        raise SystemExit('refusing to copy a changed upstream file: ' + detail)
                    if status == 'ok':
                        continue
                need(record['source'], upstream, record['sha256'], record['bytes'])
    return missing


def _download(url, target, *, size, digest=None, attempts=3):
    """Fetch one file through a temporary file next to its target; the size (and sha256) must be the declared."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + '.download')
    for attempt in range(1, attempts + 1):
        hasher, received = hashlib.sha256(), 0
        try:
            request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
            with urllib.request.urlopen(request, timeout=60) as response, temporary.open('wb') as handle:
                for chunk in iter(lambda: response.read(1 << 20), b''):
                    handle.write(chunk)
                    hasher.update(chunk)
                    received += len(chunk)
        except urllib.error.HTTPError as exc:
            temporary.unlink(missing_ok=True)
            if exc.code in (401, 403, 404):
                raise SystemExit('%s: the source answered %d %s. If the source asks for a login or for its terms '
                                 'to be accepted, do that on its page; otherwise the pinned file is gone and the '
                                 'scene data must come from a copy.' % (url, exc.code, exc.reason))
            problem = 'HTTP %d %s' % (exc.code, exc.reason)
        except (OSError, EOFError, http.client.HTTPException) as exc:   # unreachable, timeout, reset, short read
            temporary.unlink(missing_ok=True)
            problem = '%s: %s' % (type(exc).__name__, exc)
        else:
            if received != size or (digest is not None and hasher.hexdigest() != digest):
                temporary.unlink(missing_ok=True)
                raise SystemExit('%s: fetched %d bytes with sha256 %s, declared are %d bytes%s. Nothing was '
                                 'installed from it.' % (url, received, hasher.hexdigest(), size,
                                                         '' if digest is None else ' with sha256 ' + digest))
            os.replace(temporary, target)
            return
        if attempt == attempts:
            raise SystemExit('%s: %s (after %d attempts). Run the command again: files already fetched are '
                             'kept.' % (url, problem, attempts))
        print('  %s; trying again' % problem, flush=True)
        time.sleep(2 * attempt)


def _dataset_link(config):
    """Create the source's directory and, when the layout has one, the relative link the episodes name."""
    root = Path(expand(config['root']))
    root.mkdir(parents=True, exist_ok=True)
    if 'link' in config:
        link = Path(expand(config['link']))
        if not os.path.lexists(link):
            link.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(os.path.relpath(root, link.parent), link, target_is_directory=True)
        elif link.resolve() != root.resolve():
            print('note: %s exists and does not lead to %s; the collision proxies are bound to paths below the '
                  'latter (docs/DEPLOYMENT.md)' % (link, root), flush=True)
    return root


def _relative(config, declared):
    """A declared path (with its ${VAR} root) as a path inside the source."""
    for prefix in (config.get('link'), config['root']):
        if prefix and declared.startswith(prefix + '/'):
            return declared[len(prefix) + 1:]
    raise SystemExit('%s is not below %s' % (declared, config['root']))


def _fetch_hub(name, config, rows):
    root = _dataset_link(config)
    base = '%s/datasets/%s/resolve/%s/' % (HUB, config['repo'], config['revision'])
    for row in rows:
        relative = _relative(config, row['path'])
        print('  %s (%.1f MB)' % (relative, row['bytes'] / 1e6), flush=True)
        _download(base + urllib.parse.quote(relative), Path(expand(row['path'])), size=row['bytes'],
                  digest=row['sha256'])
    for notice in config.get('notices', ()):   # the source's own terms stay next to its files
        if not (root / notice).exists():
            try:
                with urllib.request.urlopen(urllib.request.Request(
                        base + notice, headers={'User-Agent': USER_AGENT}), timeout=60) as response:
                    (root / notice).write_bytes(response.read())
            except OSError as exc:
                print('  note: %s of %s not fetched (%s)' % (notice, name, exc), flush=True)


def _fetch_zip(name, config, rows):
    """One archive holds the source (the example scene with its terms of use): fetch it and unpack every member."""
    root = _dataset_link(config)
    archive = root.parent / ('.%s.download.zip' % name)
    print('  %s (%.1f MB)' % (config['url'], config['bytes'] / 1e6), flush=True)
    _download(config['url'], archive, size=config['bytes'])
    try:
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                target = root / member.filename
                if member.is_dir() or target.exists():
                    continue
                if not target.resolve().is_relative_to(root.resolve()):
                    raise SystemExit('%s: member %s leaves the archive' % (config['url'], member.filename))
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name(target.name + '.download')
                with bundle.open(member) as source, temporary.open('wb') as handle:
                    shutil.copyfileobj(source, handle, 1 << 20)
                os.replace(temporary, target)
    finally:
        archive.unlink(missing_ok=True)
    for row in rows:
        status, detail = check_file(row)
        if status != 'ok':
            raise SystemExit('%s: after unpacking, %s: %s' % (name, status, detail))


def _fetch_humanoids(name, config, rows):
    root = Path(expand(config['root']))
    types = sorted({Path(expand(row['path'])).relative_to(root).parts[0] for row in rows})
    subprocess.run([sys.executable, str(ROOT / 'scripts/setup_humans.py'), '--out-dir', str(root),
                    '--types', *types], check=True)


FETCHERS = {'hub': _fetch_hub, 'zip': _fetch_zip, 'humanoids': _fetch_humanoids}


def describe_missing(missing, fetch):
    for name in sorted(missing):
        rows, config, source = missing[name], FETCH[name], SOURCES[name]
        size = config['bytes'] if config['kind'] == 'zip' else sum(row['bytes'] for row in rows)
        print('%s %s: %d files, %.1f MB to download' % ('fetching' if fetch else 'missing', name, len(rows),
                                                         size / 1e6))
        print('  source: %s' % source['url'])
        print('  terms:  %s' % source['license'])
        print('  read:   %s' % config['read'])
        print('  into:   %s' % expand(config['root']), flush=True)
        if fetch:
            yield name, config, rows


@verification_pass()
def install(args):
    roots = resolve_environment()
    print('data roots: ' + ', '.join('%s=%s' % (key, roots[key]) for key in VARIABLES[1:]), flush=True)
    if args.habitat_python:
        print('note: --habitat-python is no longer needed and is ignored', flush=True)
    missing = missing_upstream_files(args.scenes)
    for name, config, rows in describe_missing(missing, args.fetch and not args.dry_run):
        FETCHERS[config['kind']](name, config, rows)
    if missing and not args.fetch:
        raise SystemExit('third-party files are missing: run `install --fetch` to download them from the sources '
                         'above (their terms apply), or copy them to the paths `verify` lists')
    if missing and args.dry_run:
        print('dry run: nothing was fetched; after the fetch, the packaged copies are installed, the derived '
              'stages are built and everything is verified')
        return 0
    for scene_id in args.scenes:
        manifest = load_manifest(scene_id)
        for path in install_copies(manifest, scene_id, dry_run=args.dry_run):
            print('%s: %s %s' % (scene_id, 'would copy to' if args.dry_run else 'installed', path))
        for record in manifest['external_assets']:
            if record.get('derived', {}).get('kind') == 'gs_edit_v1':
                print('%s: derived Gaussian stage %s' % (scene_id, install_gs_edit(
                    scene_id, record, dry_run=args.dry_run)))
            elif record.get('derived'):
                print('%s: sealed stage %s' % (scene_id, install_apartment_v5(
                    manifest, original_backup=args.original_backup, dry_run=args.dry_run)))
    if args.dry_run:
        return 0
    _, failed = verify(args.scenes, episodes=not args.skip_episodes)
    return 1 if failed else 0


# ---------------------------------------------------------------------------------------------
# Episode export and manifests (maintainer commands; need the campaign_editor backend)


def _portable_config(value):
    """Rewrite absolute paths (values and absolute mapping keys) into ${VAR} form."""
    if isinstance(value, dict):
        return {(portable(k) if isinstance(k, str) and k.startswith('/') else k): _portable_config(v)
                for k, v in value.items()}
    if isinstance(value, list):
        return [_portable_config(v) for v in value]
    if isinstance(value, str) and value.startswith('/'):
        return portable(value)
    return value


def _expand_keys(value):
    if isinstance(value, dict):
        return {os.path.expandvars(k) if isinstance(k, str) else k: _expand_keys(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_keys(v) for v in value]
    return expand(value)


def export_episodes(args):
    """compile_scene each condition of the tracked campaign into scenes/<id>/episodes/."""
    resolve_environment()
    from activebench.configuration import digest
    from campaign_editor.backends.activebench.document import compile_scene, validate_project
    documents = {}

    def document(path):
        if path not in documents:
            tracked = campaign_project(path)
            # The editor backend reads files through plain paths: compile the expanded document. Regional
            # measurement receipts are fingerprinted on the portable text and are not compiled inputs.
            plain = _expand_keys(tracked)
            for scene in plain['scenes']:
                scene['evaluation']['regional'].pop('measurement', None)
            documents[path] = (tracked, digest(tracked), validate_project(plain))
        return documents[path]

    for scene_id in args.scenes:
        campaign = campaign_of(scene_id, args.campaign)
        project, portable_digest, expanded = document(campaign)
        folder = ROOT / 'scenes' / scene_id / 'episodes'
        staging = Path(tempfile.mkdtemp(prefix='.episodes-', dir=folder.parent))
        try:
            for difficulty in DIFFICULTIES:
                name = '%s__%s__s%d.yaml' % (scene_id, difficulty, project['seed'])
                tracks = staging / 'trajectories' / difficulty
                config = compile_scene(expanded, scene_id, difficulty, tracks)
                final_tracks = folder / 'trajectories' / difficulty
                text = json.dumps(config)
                text = text.replace(json.dumps(str(tracks))[1:-1], json.dumps(str(final_tracks))[1:-1])
                config = _portable_config(json.loads(text))
                # Identify the tracked (portable) document rather than this machine's expansion.
                config['editor']['project_sha256'] = portable_digest
                (staging / name).write_text(yaml.safe_dump(config, sort_keys=False))
            if folder.exists():
                if not args.replace:
                    raise SystemExit('%s exists; pass --replace to regenerate it' % folder)
                shutil.rmtree(folder)
            staging.rename(folder)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        print('%s: %d episodes -> %s' % (scene_id, len(DIFFICULTIES), folder.relative_to(ROOT)))
        if scene_id == 'apartment_1':
            d0 = (folder / ('apartment_1__d0__s%d.yaml' % project['seed'])).read_text()
            LAUNCHER_DEFAULT.write_text(LAUNCHER_HEADER + d0)
            print('launcher default episode -> %s' % LAUNCHER_DEFAULT.relative_to(ROOT))
    return 0


def _asset_record(path, source, **extra):
    resolved = Path(expand(path))
    return dict(path=path, sha256=sha256(resolved), bytes=resolved.stat().st_size, source=source, **extra)


def write_manifests(args):
    """Regenerate scenes/<id>/scene.yaml from the campaign, the episodes and this machine's files."""
    resolve_environment()
    projects = {}
    for scene_id in args.scenes:
        campaign = campaign_of(scene_id, args.campaign)
        if campaign not in projects:
            projects[campaign] = campaign_project(campaign)
        project = projects[campaign]
        scene = next(s for s in project['scenes'] if s['id'] == scene_id)
        notes = NOTES[scene_id]
        package = ROOT / 'scenes' / scene_id
        habitat = scene['config']['habitat']
        assets = []
        stage_source = notes['stage_source']

        def packaged_record(path, relative, source=stage_source, package=package, scene_id=scene_id):
            """An external file made for ActiveBench whose exact bytes are packaged (copied in from this machine when new)."""
            copy_in = package / relative
            if not copy_in.exists():
                copy_in.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(expand(path), copy_in)
            if sha256(copy_in) != sha256(expand(path)):
                raise SystemExit('%s: packaged %s differs from %s' % (scene_id, relative, path))
            return _asset_record(path, source, packaged_copy=relative)

        stage_path = Path(expand(habitat['scene_path']))
        if 'stage_config' in notes:
            # A stage config made for ActiveBench that wraps an upstream asset: config, render wrapper and NavMesh are packaged.
            config = json.loads(stage_path.read_text())
            assets.append(packaged_record(habitat['scene_path'], notes['stage_config']['packaged']))
            assets.append(packaged_record(portable((stage_path.parent / config['render_asset']).resolve()),
                                          notes['stage_config']['render_packaged']))
            assets.append(packaged_record(portable((stage_path.parent / config['nav_asset']).resolve()),
                                          notes['stage_config']['nav_packaged']))
        else:
            stage = dict(_asset_record(habitat['scene_path'], stage_source))
            if 'derived' in notes:
                stage['derived'] = notes['derived']
            assets.append(stage)
            navmesh = (stage_path.with_name(stage_path.name.removesuffix('.gs.ply') + '.navmesh')
                       if stage_path.name.endswith('.gs.ply') else stage_path.with_suffix('.navmesh'))
            if notes.get('navmesh_upstream'):
                assets.append(_asset_record(portable(navmesh), stage_source, upstream_copy=notes['navmesh_upstream']))
            else:
                assets.append(_asset_record(portable(navmesh), stage_source))
        if habitat.get('scene_dataset_config_file', 'default') != 'default':
            config_source = notes.get('dataset_config_source', stage_source)
            if notes.get('dataset_config_packaged'):
                assets.append(packaged_record(habitat['scene_dataset_config_file'], notes['dataset_config_packaged'],
                                              source=config_source))
            else:
                assets.append(_asset_record(habitat['scene_dataset_config_file'], config_source))
        for extra in notes.get('stage_extra_files', []):
            assets.append(_asset_record(extra, stage_source))
        objects, humans = set(), set()
        for profile in scene['difficulty_profiles'].values():
            for actor in profile['distractors']:
                objects.add(actor['object_template'])
            for actor in profile['humans']:
                humans.add(actor['asset'])
                humans.add(actor['motion'])
        for template in sorted(objects):
            assets.append(_asset_record(template, 'replica_cad_dataset'))
            spec = json.loads(Path(expand(template)).read_text())
            for key in ('render_asset', 'collision_asset'):
                if spec.get(key):
                    resolved = (Path(expand(template)).parent / spec[key]).resolve()
                    assets.append(_asset_record(portable(resolved), 'replica_cad_dataset'))
        human_files = set()
        for value in humans:
            path = Path(expand(value))
            human_files.add(value)
            if path.suffix == '.urdf':
                config = path.with_suffix('.ao_config.json')
                human_files.add(portable(config))
                human_files.add(portable(config.parent / json.loads(config.read_text())['render_asset']))
        for value in sorted(human_files):
            assets.append(_asset_record(value, 'habitat_humanoids'))
        unique = {}
        for record in assets:
            unique.setdefault(record['path'], record)
        packaged = {}
        for path in sorted(package.rglob('*')):
            relative = str(path.relative_to(package))
            if (path.is_file() and relative not in ('scene.yaml', 'episodes/manifest.json')
                    and '__pycache__' not in relative):
                packaged[relative] = dict(sha256=sha256(path), bytes=path.stat().st_size)
        # The scene file owns both the episode list and the asset digests.
        episodes = []
        for difficulty in DIFFICULTIES:
            name = f"episodes/{scene_id}__{difficulty}__s{project['seed']}.yaml"
            episode = yaml.safe_load((package / name).read_text())
            if (episode['campaign']['scene'], episode['campaign']['difficulty']) != (scene_id, difficulty):
                raise ValueError(f"{name} describes another scene or difficulty")
            episodes.append(dict(difficulty=difficulty, path=name, humans=len(episode.get("humans", [])),
                                 objects=len(episode.get("distractors", []))))
        collision = scene['config']['episode']['collision_config']
        manifest = dict(
            schema='activebench_scene_package_v1', id=scene_id, label=notes['label'],
            simulator=notes['simulator'], campaign=portable(Path(campaign).resolve()),
            conditions={d: dict(humans=len(p['humans']), objects=len(p['distractors']))
                        for d, p in scene['difficulty_profiles'].items()},
            collision=dict(proxy=collision['proxy_path'], sha256=collision['proxy_sha256'],
                           receipt=collision['proxy_path'].removesuffix('.npz') + '.receipt.json',
                           body_radius_m=collision['body_radius_m'], contact_margin_m=collision['contact_margin_m'],
                           binding='proxy source.scene_files/scene_path must equal the resolved stage files '
                                   '(activebench.realtime_runner._prepare_collision)',
                           **({'limitation': notes['proxy_limitation']} if 'proxy_limitation' in notes else {})),
            sources={name: SOURCES[name] for name in sorted({r['source'] for r in unique.values()})},
            external_assets=list(unique.values()), packaged=packaged,
            episodes=episodes, notes=notes.get('notes', []))
        (package / 'scene.yaml').write_text(
            '# Generated by scripts/install_scenes.py write-manifests; verify with '
            '`python scripts/install_scenes.py verify`.\n' + yaml.safe_dump(manifest, sort_keys=False, width=110))
        print('%s: %d external assets, %d packaged files' % (scene_id, len(unique), len(packaged)))
    return 0


def build_apartment(args):
    from importlib import util
    spec = util.spec_from_file_location('build_sealed_v5', ROOT / 'scenes/apartment_1/seal/build_sealed_v5.py')
    builder = util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    argv = ['--original', str(args.original)] + (['--out', str(args.out)] if args.out else [])
    return builder.main(argv) or 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command')
    for name in ('verify', 'install', 'export-episodes', 'write-manifests'):
        command = sub.add_parser(name)
        command.add_argument('--scenes', nargs='+', choices=SCENES, default=list(SCENES))
        if name == 'verify':
            command.add_argument('--skip-episodes', action='store_true')
            command.add_argument('--json', type=Path, help='also write the full report here')
        if name == 'install':
            command.add_argument('--fetch', action='store_true',
                                 help='download the missing third-party files from their sources (pinned; each '
                                      'file checked by size and sha256)')
            command.add_argument('--dry-run', action='store_true',
                                 help='say what is missing and what would be fetched; change nothing')
            command.add_argument('--skip-episodes', action='store_true')
            command.add_argument('--habitat-python', default=None,
                                 help='accepted and ignored: the fetch needs no interpreter with habitat_sim')
            command.add_argument('--original-backup', help='where to keep the original apartment_1.glb')
        if name in ('export-episodes', 'write-manifests'):
            command.add_argument('--campaign', type=Path,
                                 help="default: each scene's own document (default.yaml or extension.yaml)")
        if name == 'export-episodes':
            command.add_argument('--replace', action='store_true')
    build = sub.add_parser('build-apartment-v5')
    build.add_argument('--original', type=Path, required=True)
    build.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    if args.command in (None, 'verify'):
        resolve_environment()
        scenes = getattr(args, 'scenes', list(SCENES))
        report, failed = verify(scenes, episodes=not getattr(args, 'skip_episodes', False))
        if getattr(args, 'json', None):
            args.json.write_text(json.dumps(report, indent=1) + '\n')
        print('FAILED' if failed else 'OK: all declared scene assets%s verified'
              % ('' if getattr(args, 'skip_episodes', False) else ' and episodes'))
        return 1 if failed else 0
    if args.command == 'install':
        return install(args)
    if args.command == 'export-episodes':
        return export_episodes(args)
    if args.command == 'write-manifests':
        return write_manifests(args)
    return build_apartment(args)


if __name__ == '__main__':
    raise SystemExit(main())
