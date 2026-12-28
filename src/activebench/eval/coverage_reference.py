"""Coverage reference policy: which surface reference a campaign scores coverage against.

docs/BENCHMARK.md, "Coverage". Since 2026-11-09 the reference of every scene is
the flyable reference v2 (``build_flyable_reference``: flyable viewpoints from the runtime collision proxy of the
episode, evaluator-consistent points). A scene that declares a coverage shell (reviewed scene metadata,
``evaluation.coverage_shell_aabb`` of the campaign document, next to ``habitat.workspace_aabb``) keeps only the v2
points inside that shell plus ``SHELL_MARGIN_M`` (rule ``scene_shell_clip_v1``): glossy GS floors and walls render
virtual geometry behind them, and coverage counts only surfaces inside the scene. The resulting reference_version is
``flyable_consistent_v2_shell``; a scene without a declared shell is not clipped and keeps ``flyable_consistent_v2``
(the mesh scenes, which have no reflection geometry).

A scene of the declared default reference set (``DEFAULT_REFERENCES``, set ``DEFAULT_SET``) must reproduce the file
of that set: its build inputs (scene asset bytes, runtime proxy, start, shell) must equal the inputs the default was
built from, and the built points and normals must equal those of the default (``arrays_digest``). The version label
alone does not identify a reference: two v2 builds on different proxies are both ``flyable_consistent_v2``.
Superseded defaults stay reachable only as explicit historical references (``HISTORICAL_REFERENCES``,
``historical_reference``); the policy never compares a build with them.

The flyable build needs torch with CUDA beside Habitat in its interpreter (``flyable_builder_requirements``); the
mesh-scene Habitat venv has no torch, so the campaign editor builds the reference under its own declared interpreter.

Earlier references stay usable only as explicitly requested historical recipes, never by default:
- ``surface_grid_v1``: the scene-AABB grid sampler ``build_surface_samples`` (its files carry no reference_version);
- ``flyable_consistent_v2``: v2 without the shell clip, also for a scene that declares a shell.
Scores against different reference versions never share a table or a ranking.
"""
import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

POLICY = 'coverage_reference_v2_shell_policy_v1'
SURFACE_GRID_V1 = 'surface_grid_v1'
FLYABLE_V2 = 'flyable_consistent_v2'
FLYABLE_V2_SHELL = 'flyable_consistent_v2_shell'
SHELL_RULE = 'scene_shell_clip_v1'
SHELL_DECLARATION = 'scene_declared_coverage_shell_v1'
SHELL_MARGIN_M = 0.1
CURRENT = 'current'
HISTORICAL_RECIPES = (SURFACE_GRID_V1, FLYABLE_V2)
RECIPES = (CURRENT,) + HISTORICAL_RECIPES
FLYABLE_RECIPES = (CURRENT, FLYABLE_V2)       # built by build_flyable_reference (torch with CUDA)

INTERPRETER_REQUIREMENT = ('the flyable coverage reference (build_flyable_reference) needs torch with CUDA beside '
                           'Habitat in the interpreter that builds it; the mesh Habitat venv (habitat-ros312) has no '
                           'torch. Build it under a torch+CUDA Habitat interpreter such as the Habitat-GS environment '
                           '(campaign-editor campaign --reference-python)')

# The declared default reference set "2026-11-09b" (byte copies, receipts and README in
# ACTIVEBENCH_DATA/coverage_reference_default_20261109b; docs/BENCHMARK.md). ``inputs`` are the inputs each
# file was built from (its build receipt; scene_sha256 is the scene asset bytes). ``arrays_sha256`` is
# ``arrays_digest`` of the file.
# - interior_0007, interior_0044, mp3d_17DRP5sb8fy: unchanged from set coverage_reference_default_20261109.
#   The GS files were clipped from
#   coverage_reference_v2_declared_20261109 (rule scene_shell_clip_v1).
# - apartment_1: new. Built on 2026-11-09 by the campaign editor's reference worker (prepare_coverage_reference,
#   build_flyable_reference) under the Habitat-GS interpreter, on the packaged episode: the sealed apartment_1.glb
#   (since 2026-11-05) with the packaged proxy apartment_1-v5-open-v2. It replaces f63a09e1 of the previous set,
#   which was built on the pre-seal scene and cannot be reproduced (HISTORICAL_REFERENCES).
DEFAULT_SET = 'coverage_reference_default_20261109b'
DEFAULT_REFERENCES = {
    'interior_0007': dict(
        reference_version=FLYABLE_V2_SHELL, shell_aabb=[[-3.35, 0.0, 0.0], [13.35, 6.4, 16.95]], points=2847299,
        file_sha256='d8d17bda87cced51f314d52b3af04c616d88b8487755ad5ded9cd62ef3315556',
        arrays_sha256='650daa3053936ff6287a874e7f4e7e48085ad198673738f8eed0449fb29df38f',
        inputs=dict(scene_sha256='2624221fadb0cdf84041680853dc0549076c57ab20b12cab4bc2e85019a01baa',
                    proxy_sha256='8239de7f7658cffaa26a48d805d7f3b597a2a49a2b61e5e3d25879fcb31f9858',
                    start=[5.175000000000001, 0.6176618239998726, 14.673980611896793])),
    'interior_0044': dict(
        reference_version=FLYABLE_V2_SHELL, shell_aabb=[[0.32, 0.0, -24.45], [21.57, 7.6, -1.4]], points=4478768,
        file_sha256='5809abbfb64eb72aa93009867ff2ea1b78745306a1d40a4b0398f0feb63cc70a',
        arrays_sha256='83426568c9f9d5bdfef29a995f95313aa66de53d6b6c579813283d5cb1d35644',
        inputs=dict(scene_sha256='986dd9f8ca23acd4a6ac042ab19371c87aaa6d20f8827959d5348eec757587a9',
                    proxy_sha256='0f120bc8a6fc45bfa2dc011635255cf9bd373e88d7b611c69fd3868ea437d8e5',
                    start=[17.56363718910319, 0.2550433111153157, -5.1776903103573595])),
    'apartment_1': dict(
        reference_version=FLYABLE_V2, shell_aabb=None, points=230638,
        file_sha256='c65fb164794d077ab43075246c81dcb6d077baa2932677b23f085b507f14bad5',
        arrays_sha256='7072ff780e78bb533fc9b7fc2cb6df5491b58fca609d73e1185220e8d9b45bc1',
        inputs=dict(scene_sha256='c5a7fa4302dd116e8319b4cb0dcb318b4fb36103f3d038027fe6ca07ad5b92fb',
                    proxy_sha256='a2ce05cb1e5635231c6791608964de886e94f536ce4912edc8256f53dd66725c',
                    start=[-0.22141977930476003, -1.3209385622580827, 1.5926143382268516])),
    'mp3d_17DRP5sb8fy': dict(
        reference_version=FLYABLE_V2, shell_aabb=None, points=320990,
        file_sha256='9f6c52b54955c2d3d3ecee8f97ad676035b73ce6b3adba8976c4a4228ccfc186',
        arrays_sha256='352c6a9f60ea8ff86e6e1bbf1397c2fedec0f2a9659820568b957db88d9c497d',
        inputs=dict(scene_sha256='334456925e056c83a9a7a5c768b3d37cdd23425d8ca20743bfce015be3f56b04',
                    proxy_sha256='95bc6adc74b93b9672bf0263ffc78a593d9cd300186c99abfa763213528618cb',
                    start=[-1.5914372987697496, 1.1051933982666953, -0.17351867917526076])),
}

# Superseded defaults, keyed by the set that declared them: explicit historical references only. They are never the
# default and the policy never compares a build with them; scores against them never share a table with scores
# against the current set. The other three files of set coverage_reference_default_20261109 are the files of the
# current set (same sha256).
HISTORICAL_REFERENCES = {
    'coverage_reference_default_20261109': {
        'apartment_1': dict(
            reference_version=FLYABLE_V2, shell_aabb=None, points=210476,
            file_sha256='f63a09e12d4d3551c13a04b345edac6839066f47540ee2f6928792ae499e9969',
            arrays_sha256='ad3124170b868b03a78c4db33dee223323d32c7c3a3038f2a05bc523b630dfd1',
            inputs=dict(scene_sha256='c0b1314d1b948170e4110d1cf1a001c54ef02788092d49586ad73591b871785e',
                        proxy_sha256='f7b6b9f5149e65484308b7606f0efc90ee25db9bd175d15f1be88c0e170e7e14',
                        start=[-0.22141977930476003, -1.3209385622580827, 1.5926143382268516]),
            superseded_by=DEFAULT_SET,
            note='built on 2026-11-03 on the pre-seal apartment_1.glb with proxy apartment_1-open-v2, before the '
                 '2026-11-05 seal; the sealed scene cannot reproduce it'),
    },
}


def historical_reference(reference_set, scene):
    """An explicitly requested superseded default reference (a copy). The policy checks never use it."""
    entry = HISTORICAL_REFERENCES.get(reference_set, {}).get(scene)
    if entry is None:
        raise KeyError('no historical coverage reference %s/%s; declared: %s' % (reference_set, scene, ', '.join(
            '%s/%s' % (name, item) for name, entries in sorted(HISTORICAL_REFERENCES.items()) for item in sorted(entries))))
    return copy.deepcopy(entry)


def declared_shell(value, workspace=None):
    """Validate a scene's declared coverage shell; returns it as a (2, 3) float array, or None when undeclared.

    The shell is ``[[x, y, z], [x, y, z]]``, Habitat Y-up, finite with min < max, like ``habitat.workspace_aabb``
    (activebench.gs_workspace.declared_workspace). It is the scene's physical shell, so it must contain the declared
    flight workspace box when the scene declares one.
    """
    if value is None:
        return None
    message = 'evaluation.coverage_shell_aabb must be [[x, y, z], [x, y, z]] with finite min < max'
    try:
        box = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if box.shape != (2, 3) or not np.isfinite(box).all() or not np.all(box[1] > box[0]):
        raise ValueError(message)
    if workspace is not None:
        from activebench.gs_workspace import declared_workspace
        flight, _ = declared_workspace(workspace)
        if not (np.all(box[0] <= flight[0]) and np.all(box[1] >= flight[1])):
            raise ValueError('evaluation.coverage_shell_aabb must contain the declared habitat.workspace_aabb')
    return box


def expected_version(shell, recipe=CURRENT):
    """The reference_version the policy requires for a scene with this declared shell (None: undeclared)."""
    if recipe not in RECIPES:
        raise ValueError('unknown coverage reference recipe %r; historical recipes are %s'
                         % (recipe, ', '.join(HISTORICAL_RECIPES)))
    if recipe != CURRENT:
        return recipe
    return FLYABLE_V2_SHELL if shell is not None else FLYABLE_V2


def version_of(config):
    """The reference_version a surface reference declares; v1 grid files declare none."""
    if not isinstance(config, dict):
        raise ValueError('surface reference config must be a dictionary')
    return config.get('reference_version', SURFACE_GRID_V1)


def require_version(config, expected, what='coverage reference'):
    actual = version_of(config)
    if actual != expected:
        raise ValueError('%s has reference_version %s; the coverage reference policy (%s) requires %s'
                         % (what, actual, POLICY, expected))
    return actual


def content_digest(samples):
    """sha256 over the reference content (points, normals, canonical config); independent of the file's zip headers.

    ``np.savez_compressed`` stamps the write time into its zip headers, so equal references written at different
    times differ in file sha256 but not in this digest.
    """
    digest = hashlib.sha256()
    for array in (samples.points, samples.normals):
        array = np.ascontiguousarray(array)
        digest.update(str(array.dtype).encode() + str(array.shape).encode())
        digest.update(array.tobytes())
    digest.update(json.dumps(samples.config, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())
    return digest.hexdigest()


def clip_to_shell(samples, shell, *, source, source_sha256):
    """Rule scene_shell_clip_v1: keep the v2 points (and their normals) inside the shell plus SHELL_MARGIN_M.

    ``source`` names the unclipped v2 reference (a file path, or an in-memory build) and ``source_sha256`` its file
    sha256 (or, for an in-memory build, its ``content_digest``). Nothing else changes: viewpoints, the consistency
    test, CoverageParams and the evaluator are untouched. Returns the clipped samples and a receipt. The config and
    the arrays reproduce the clip that built the GS files of the default reference set exactly.
    """
    from activebench.eval.surface_samples import SurfaceSamples
    require_version(samples.config, FLYABLE_V2, 'shell clip source')
    box = declared_shell(shell)
    if box is None:
        raise ValueError('the shell clip needs a declared shell')
    points, normals = np.asarray(samples.points), np.asarray(samples.normals)
    lo, hi = box[0] - SHELL_MARGIN_M, box[1] + SHELL_MARGIN_M
    keep = np.all((points >= lo) & (points <= hi), axis=1)
    if not keep.any():
        raise ValueError('the declared coverage shell keeps no reference point')
    removed = dict(below_floor=int((points[:, 1] < lo[1]).sum()), above_ceiling=int((points[:, 1] > hi[1]).sum()),
                   beyond_x=int(((points[:, 0] < lo[0]) | (points[:, 0] > hi[0])).sum()),
                   beyond_z=int(((points[:, 2] < lo[2]) | (points[:, 2] > hi[2])).sum()))
    config = dict(samples.config, reference_version=FLYABLE_V2_SHELL, shell_rule=SHELL_RULE, shell_aabb=box.tolist(),
                  shell_margin_m=SHELL_MARGIN_M, source_reference=str(source), source_reference_sha256=source_sha256,
                  source_points=int(len(points)), kept_points=int(keep.sum()))
    clipped = SurfaceSamples(points=points[keep], normals=normals[keep], config=config)
    receipt = dict(reference_version=FLYABLE_V2_SHELL, rule=SHELL_RULE, shell_aabb=box.tolist(),
                   margin_m=SHELL_MARGIN_M, source=str(source), source_sha256=source_sha256,
                   source_points=int(len(points)), kept_points=int(keep.sum()),
                   kept_fraction=round(float(keep.mean()), 4), removed_by_side=removed)
    return clipped, receipt


def arrays_digest(samples):
    """sha256 over the points and normals only (dtype, shape, bytes): what a coverage score depends on.

    The configs of equal references can differ in provenance fields (an editor build names its clip source as an
    in-memory build, a delivered file names the file it was clipped from), so the declared default set is compared by
    this digest, not by ``content_digest``.
    """
    digest = hashlib.sha256()
    for array in (samples.points, samples.normals):
        array = np.ascontiguousarray(array)
        digest.update(str(array.dtype).encode() + str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


# --- The interpreter that builds a flyable reference ----------------------------------------------------------------

def flyable_builder_requirements(device='cuda'):
    """Import the real flyable builder path in this interpreter and report what it lacks; never raises, never renders.

    ``build_flyable_reference`` needs Habitat (``activebench.eval.surface_samples`` imports the simulator), the frozen
    proxy loader, scipy (viewpoints) and torch on ``device`` (the multi-view consistency pass). Returns
    ``{ok, problems, python, version, device, torch, cuda}``.
    """
    found = dict(python=sys.executable, version=sys.version.split()[0], device=device, torch=None, cuda=None)
    problems = []
    for module in ('activebench.eval.surface_samples', 'activebench.collision', 'activebench.episode', 'scipy.ndimage'):
        try:
            __import__(module)
        except BaseException as exc:          # a native extension can fail with more than ImportError
            problems.append('%s does not import (%s: %s)' % (module, type(exc).__name__, exc))
    try:
        import torch
    except BaseException as exc:
        problems.append('torch is not importable (%s: %s)' % (type(exc).__name__, exc))
    else:
        found['torch'] = str(torch.__version__)
        if str(device).startswith('cuda'):
            found['cuda'] = bool(torch.cuda.is_available())
            if not found['cuda']:
                problems.append('torch %s sees no CUDA device' % torch.__version__)
    found.update(ok=not problems, problems=problems)
    return found


# --- The declared default reference set -----------------------------------------------------------------------------

def _short(value):
    return value[:8] + '...' if isinstance(value, str) and len(value) == 64 else value


def reference_inputs(config):
    """The inputs that fix a flyable reference build of an (expanded) episode config: scene asset bytes, runtime
    proxy and start. ``scene_sha256`` is None when the scene path is not a file (a dataset handle)."""
    from activebench.configuration import file_digest
    scene = Path(str(config['habitat']['scene_path'])).expanduser()
    collision = (config.get('episode') or {}).get('collision_config') or {}
    return dict(scene_sha256=file_digest(scene) if scene.is_file() else None,
                proxy_sha256=collision.get('proxy_sha256'),
                start=[float(v) for v in config['start_pose'][:3]])


def declared_default(scene):
    """The entry of ``scene`` in the declared default reference set (a copy), or None when the set declares none."""
    entry = DEFAULT_REFERENCES.get(scene)
    return copy.deepcopy(entry) if entry is not None else None


def check_default_inputs(scene, inputs, shell):
    """Refuse a policy build that cannot reproduce the declared default reference of ``scene``, before rendering.

    ``inputs`` come from ``reference_inputs``; ``shell`` is the declared coverage shell of the scene (or None). A scene
    the set does not declare returns None. A scene it declares must have the inputs and shell of its default, else
    the build would be a different reference under the same reference_version label.
    """
    default = DEFAULT_REFERENCES.get(scene)
    if default is None:
        return None
    differences = ['%s %s (default %s)' % (key, _short(inputs.get(key)), _short(value))
                   for key, value in default['inputs'].items() if inputs.get(key) != value]
    box, expected = declared_shell(shell), default['shell_aabb']
    if (box is None) != (expected is None) or (box is not None and not np.array_equal(box, np.asarray(expected))):
        differences.append('shell %s (default %s)' % (None if box is None else box.tolist(), expected))
    if differences:
        raise ValueError(
            '%s: the coverage reference policy cannot reproduce the declared default reference of %s (%s, file %s, '
            'arrays %s): its build inputs differ: %s. A reference built from these inputs is not that default; '
            'adopting one as the default requires declaring a new default set. No reference was built'
            % (scene, DEFAULT_SET, default['reference_version'], _short(default['file_sha256']),
               _short(default['arrays_sha256']), '; '.join(differences)))
    return copy.deepcopy(default)


def check_default_arrays(scene, samples):
    """Refuse a built reference whose points and normals differ from the declared default of ``scene``; returns the
    record of the match (None when the set declares no default for the scene)."""
    default = DEFAULT_REFERENCES.get(scene)
    if default is None:
        return None
    digest, version = arrays_digest(samples), version_of(samples.config)
    if digest != default['arrays_sha256'] or version != default['reference_version']:
        raise ValueError(
            '%s: the built coverage reference (%s, %d points, arrays %s) does not reproduce the declared default '
            'reference of %s (%s, %d points, arrays %s, file %s)'
            % (scene, version, len(samples.points), _short(digest), DEFAULT_SET, default['reference_version'],
               default['points'], _short(default['arrays_sha256']), _short(default['file_sha256'])))
    return dict(set=DEFAULT_SET, file_sha256=default['file_sha256'], arrays_sha256=digest,
                points=int(len(samples.points)), inputs=copy.deepcopy(default['inputs']))


def check_assets(record, scenes, *, allow_historical=False):
    """Refuse prepared assets whose coverage references differ from the policy (or predate it).

    ``record`` is a prepared ``assets.json``; ``scenes`` maps each selected scene id to its declared shell (or None).
    A record without ``coverage_references`` predates the policy (editor preparations before 2026-11-09 built
    surface_grid_v1) and is refused unless ``allow_historical``. A recorded historical recipe is likewise refused
    unless ``allow_historical``. Every entry must describe the file the manifest pins (``file_sha256``), and a current
    reference of a scene in the declared default set must be that default (``arrays_sha256``), not only carry its
    reference_version. Returns the per-scene versions.
    """
    entries = record.get('coverage_references')
    if entries is None:
        if allow_historical:
            return {scene: SURFACE_GRID_V1 for scene in scenes}
        raise ValueError('prepared assets record no coverage reference_version (prepared before the %s policy, '
                         'surface_grid_v1); prepare new references' % POLICY)
    if record.get('coverage_reference_policy') != POLICY:
        raise ValueError('prepared assets were built under coverage reference policy %r, not %s'
                         % (record.get('coverage_reference_policy'), POLICY))
    versions, files = {}, record.get('files') or {}
    for scene, shell in scenes.items():
        entry = entries.get(scene)
        if not isinstance(entry, dict):
            raise ValueError('prepared assets record no coverage reference for ' + scene)
        recipe = entry.get('recipe', CURRENT)
        if recipe != CURRENT and not allow_historical:
            raise ValueError('prepared coverage reference of %s is the historical recipe %s' % (scene, recipe))
        box = declared_shell(shell)
        recorded = entry.get('shell_aabb')
        if recipe == CURRENT:
            same = (recorded is None and box is None) or (
                recorded is not None and box is not None and np.array_equal(np.asarray(recorded, float), box))
            if not same:
                raise ValueError('prepared coverage reference of %s used a different shell than the scene declares'
                                 % scene)
        expected = expected_version(box, recipe)
        if entry.get('reference_version') != expected:
            raise ValueError('prepared coverage reference of %s is %s; the policy requires %s'
                             % (scene, entry.get('reference_version'), expected))
        pinned = 'surface/%s.npz' % scene
        if not entry.get('file_sha256') or entry.get('file_sha256') != files.get(pinned):
            raise ValueError('prepared coverage reference record of %s does not describe the pinned file %s'
                             % (scene, pinned))
        if recipe == CURRENT:
            default, claimed = DEFAULT_REFERENCES.get(scene), entry.get('declared_default')
            if default is None and claimed is not None:
                raise ValueError('prepared coverage reference of %s claims a default that %s does not declare'
                                 % (scene, DEFAULT_SET))
            if default is not None and (
                    not isinstance(claimed, dict) or claimed.get('set') != DEFAULT_SET
                    or claimed.get('arrays_sha256') != default['arrays_sha256']
                    or entry.get('arrays_sha256') != default['arrays_sha256']):
                raise ValueError('prepared coverage reference of %s is not the declared default reference of %s '
                                 '(arrays %s, file %s)' % (scene, DEFAULT_SET, _short(default['arrays_sha256']),
                                                           _short(default['file_sha256'])))
        versions[scene] = expected
    return versions
