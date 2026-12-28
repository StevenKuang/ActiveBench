"""Coverage reference policy contracts (activebench.eval.coverage_reference; docs/BENCHMARK.md, "Coverage").

Synthetic references only: these establish the rule and the refusals, not any scene's reference quality."""
import io
import json
import os
from pathlib import Path
import zipfile

import numpy as np
import pytest

from activebench.configuration import root_defaults
from activebench.eval import coverage_reference as policy
from activebench.eval.surface_samples import SurfaceSamples

SHELL = [[-3.35, 0.0, 0.0], [13.35, 6.4, 16.95]]          # interior_0007
WORKSPACE = [[-3.35, 0.0, 0.0], [13.35, 4.96, 16.95]]


def v2(points, **config):
    points = np.asarray(points, dtype=np.float32)
    normals = np.tile(np.asarray([[0, 0, 1]], dtype=np.float32), (len(points), 1))
    return SurfaceSamples(points, normals, config=dict(dict(reference_version='flyable_consistent_v2', seed=0), **config))


def test_declared_shell_is_validated_like_the_workspace_box():
    assert policy.declared_shell(None) is None
    assert policy.declared_shell(SHELL, WORKSPACE).tolist() == SHELL
    for bad in ([[0, 0, 0]], [[0, 0, 0], [1, float('nan'), 1]], [[0, 0, 0], [1, 0, 1]], 'box'):
        with pytest.raises(ValueError, match='coverage_shell_aabb'):
            policy.declared_shell(bad)
    with pytest.raises(ValueError, match='contain the declared'):
        policy.declared_shell([[-3.35, 0.0, 0.0], [13.35, 4.0, 16.95]], WORKSPACE)   # ceiling below the flight top
    with pytest.raises(ValueError, match='workspace_aabb'):
        policy.declared_shell(SHELL, [[0, 0, 0], [0, 1, 1]])                       # invalid declared flight box


def test_expected_version_and_explicit_historical_recipes():
    assert policy.expected_version(None) == 'flyable_consistent_v2'
    assert policy.expected_version(np.asarray(SHELL)) == 'flyable_consistent_v2_shell'
    assert policy.expected_version(np.asarray(SHELL), 'flyable_consistent_v2') == 'flyable_consistent_v2'
    assert policy.expected_version(None, 'surface_grid_v1') == 'surface_grid_v1'
    with pytest.raises(ValueError, match='unknown coverage reference recipe'):
        policy.expected_version(None, 'flyable_consistent_v2_shell')
    assert policy.version_of({}) == 'surface_grid_v1'                              # v1 grid files declare none
    with pytest.raises(ValueError, match='requires flyable_consistent_v2_shell'):
        policy.require_version({'reference_version': 'flyable_consistent_v2'}, 'flyable_consistent_v2_shell')


def test_shell_clip_keeps_points_inside_the_margin_and_records_the_rule():
    points = [[0, 0, 0], [0, -0.09, 5], [0, -0.11, 5], [13.44, 6.49, 17.04], [13.46, 1, 1], [5, 1, -0.2], [5, 9, 5]]
    clipped, receipt = policy.clip_to_shell(v2(points), SHELL, source='/refs/x.npz', source_sha256='ab' * 32)
    assert clipped.points.tolist() == np.asarray(points, np.float32)[[0, 1, 3]].tolist()
    assert clipped.points.dtype == np.float32 and clipped.normals.shape == clipped.points.shape
    assert list(clipped.config) == ['reference_version', 'seed', 'shell_rule', 'shell_aabb', 'shell_margin_m',
                                    'source_reference', 'source_reference_sha256', 'source_points', 'kept_points']
    assert clipped.config['reference_version'] == 'flyable_consistent_v2_shell'
    assert clipped.config['shell_rule'] == 'scene_shell_clip_v1' and clipped.config['shell_margin_m'] == 0.1
    assert (clipped.config['source_points'], clipped.config['kept_points']) == (7, 3)
    assert receipt['removed_by_side'] == dict(below_floor=1, above_ceiling=1, beyond_x=1, beyond_z=1)
    with pytest.raises(ValueError, match='requires flyable_consistent_v2'):
        policy.clip_to_shell(clipped, SHELL, source='x', source_sha256='y')        # never clips twice / v1 sources
    with pytest.raises(ValueError, match='keeps no reference point'):
        policy.clip_to_shell(v2([[50, 50, 50]]), SHELL, source='x', source_sha256='y')


def test_content_digest_ignores_zip_write_time():
    samples = v2([[0, 1, 2], [3, 4, 5]])
    buffers = []
    for stamp in ((1980, 1, 1, 0, 0, 0), (2026, 11, 9, 12, 0, 0)):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w') as archive:
            for name, array in (('points', samples.points), ('normals', samples.normals),
                                ('config', np.asarray(json.dumps(samples.config)))):
                member = io.BytesIO()
                np.lib.format.write_array(member, array)
                archive.writestr(zipfile.ZipInfo(name + '.npy', date_time=stamp), member.getvalue())
        buffers.append(buffer)
    assert buffers[0].getvalue() != buffers[1].getvalue()
    loaded = [SurfaceSamples.load(io.BytesIO(b.getvalue())) for b in buffers]
    assert policy.content_digest(loaded[0]) == policy.content_digest(loaded[1]) == policy.content_digest(samples)
    assert policy.content_digest(v2([[0, 1, 2], [3, 4, 6]])) != policy.content_digest(samples)


PINNED = 'e' * 64        # the sha256 the prepared manifest pins for surface/interior_0007.npz


def _record(version='flyable_consistent_v2_shell', shell=SHELL, recipe='current'):
    """A prepared assets.json of interior_0007 that holds its declared default reference."""
    default = policy.DEFAULT_REFERENCES['interior_0007']
    entry = dict(reference_version=version, recipe=recipe, shell_aabb=shell, file_sha256=PINNED,
                 arrays_sha256=default['arrays_sha256'],
                 declared_default=dict(set=policy.DEFAULT_SET, arrays_sha256=default['arrays_sha256']))
    references, files = dict(), dict()
    references['interior_0007'] = entry
    files['surface/interior_0007.npz'] = PINNED
    return dict(coverage_reference_policy=policy.POLICY, coverage_references=references, files=files)


def test_prepared_assets_with_another_version_or_none_are_refused():
    shells = {'interior_0007': SHELL}
    assert policy.check_assets(_record(), shells) == {'interior_0007': 'flyable_consistent_v2_shell'}
    with pytest.raises(ValueError, match='before the coverage_reference_v2_shell_policy_v1 policy'):
        policy.check_assets(dict(schema_version=1, groups={}), shells)            # an editor root from before the fix
    assert policy.check_assets(dict(groups={}), shells, allow_historical=True) == {'interior_0007': 'surface_grid_v1'}
    with pytest.raises(ValueError, match='policy requires flyable_consistent_v2_shell'):
        policy.check_assets(_record(version='flyable_consistent_v2'), shells)
    with pytest.raises(ValueError, match='different shell'):
        policy.check_assets(_record(shell=[[-3.35, 0, 0], [13.35, 6.0, 16.95]]), shells)
    with pytest.raises(ValueError, match='different shell'):
        policy.check_assets(_record(shell=None, version='flyable_consistent_v2'), shells)
    with pytest.raises(ValueError, match='no coverage reference for mp3d'):
        policy.check_assets(_record(), dict(shells, mp3d_17DRP5sb8fy=None))
    with pytest.raises(ValueError, match='policy'):
        policy.check_assets(dict(_record(), coverage_reference_policy='other'), shells)
    historical = _record(version='flyable_consistent_v2', recipe='flyable_consistent_v2', shell=None)
    with pytest.raises(ValueError, match='historical recipe'):
        policy.check_assets(historical, shells)
    assert policy.check_assets(historical, shells, allow_historical=True) == {'interior_0007': 'flyable_consistent_v2'}


def test_default_campaign_declares_the_reviewed_shells_and_only_for_gs_scenes():
    """The campaign defaults: GS scenes v2-shell with these shells, mesh scenes v2 (no shell)."""
    from pathlib import Path
    import yaml
    document = yaml.safe_load((Path(__file__).resolve().parents[2] / 'configs/campaign/default.yaml').read_text())
    shells = {scene['id']: scene['evaluation'].get('coverage_shell_aabb') for scene in document['scenes']}
    assert shells == {'apartment_1': None, 'mp3d_17DRP5sb8fy': None, 'interior_0007': SHELL,
                      'interior_0044': [[0.32, 0.0, -24.45], [21.57, 7.6, -1.4]]}
    for scene in document['scenes']:
        box = policy.declared_shell(shells[scene['id']], scene['config']['habitat'].get('workspace_aabb'))
        assert policy.expected_version(box) == ('flyable_consistent_v2_shell' if scene['id'].startswith('interior_')
                                                else 'flyable_consistent_v2')


# --- The declared default reference set "2026-11-09b" ---------------------------------------------------------

DEFAULT_SET_FILES = dict(   # scene: (reference_version, file sha256) of coverage_reference_default_20261109b/README.md
    interior_0007=('flyable_consistent_v2_shell', 'd8d17bda87cced51f314d52b3af04c616d88b8487755ad5ded9cd62ef3315556'),
    interior_0044=('flyable_consistent_v2_shell', '5809abbfb64eb72aa93009867ff2ea1b78745306a1d40a4b0398f0feb63cc70a'),
    apartment_1=('flyable_consistent_v2', 'c65fb164794d077ab43075246c81dcb6d077baa2932677b23f085b507f14bad5'),
    mp3d_17DRP5sb8fy=('flyable_consistent_v2', '9f6c52b54955c2d3d3ecee8f97ad676035b73ce6b3adba8976c4a4228ccfc186'))
# The superseded apartment_1 default of set coverage_reference_default_20261109 (pre-seal scene, old proxy).
PRE_SEAL_APARTMENT_1 = 'f63a09e12d4d3551c13a04b345edac6839066f47540ee2f6928792ae499e9969'
DATA = Path(os.environ.get('ACTIVEBENCH_DATA', root_defaults()['ACTIVEBENCH_DATA']))   # env.sh / docs/DEPLOYMENT.md
DEFAULT_DIR = DATA / 'coverage_reference_default_20261109b/surface'
PREVIOUS_DIR = DATA / 'coverage_reference_default_20261109/surface'


def test_declared_default_set_is_the_2026_11_09b_set():
    import yaml
    assert policy.DEFAULT_SET == 'coverage_reference_default_20261109b'
    assert set(policy.DEFAULT_REFERENCES) == set(DEFAULT_SET_FILES)
    document = yaml.safe_load((Path(__file__).resolve().parents[2] / 'configs/campaign/default.yaml').read_text())
    for scene in document['scenes']:
        default = policy.DEFAULT_REFERENCES[scene['id']]
        assert (default['reference_version'], default['file_sha256']) == DEFAULT_SET_FILES[scene['id']]
        assert default['shell_aabb'] == scene['evaluation'].get('coverage_shell_aabb')
        assert policy.expected_version(policy.declared_shell(default['shell_aabb'])) == default['reference_version']


def test_the_superseded_apartment_1_default_is_an_explicit_historical_reference_only():
    """f63a09e1 (pre-seal scene, old proxy) stays reachable by name, never as the default or in a policy check."""
    old = policy.historical_reference('coverage_reference_default_20261109', 'apartment_1')
    assert old['file_sha256'] == PRE_SEAL_APARTMENT_1 and old['superseded_by'] == policy.DEFAULT_SET
    assert old['inputs']['scene_sha256'].startswith('c0b1314d') and old['inputs']['proxy_sha256'].startswith('f7b6b9f5')
    new = policy.DEFAULT_REFERENCES['apartment_1']
    assert new['inputs']['scene_sha256'].startswith('c5a7fa43') and new['inputs']['proxy_sha256'].startswith('a2ce05cb')
    assert new['inputs']['start'] == old['inputs']['start'] and new['arrays_sha256'] != old['arrays_sha256']
    assert all(entry['file_sha256'] != PRE_SEAL_APARTMENT_1 for entry in policy.DEFAULT_REFERENCES.values())
    old['inputs']['start'] = None                                     # a copy: the declaration is unchanged
    assert policy.historical_reference('coverage_reference_default_20261109', 'apartment_1')['inputs']['start']
    for name, scene in (('coverage_reference_default_20261109', 'mp3d_17DRP5sb8fy'), (policy.DEFAULT_SET, 'apartment_1')):
        with pytest.raises(KeyError, match='no historical coverage reference'):
            policy.historical_reference(name, scene)
    with pytest.raises(ValueError, match='does not reproduce'):     # the policy compares builds with the default only
        policy.check_default_arrays('apartment_1', v2([[0, 1, 2]]))


@pytest.mark.skipif(not DEFAULT_DIR.is_dir(), reason='default reference set not on this machine')
def test_declared_default_digests_match_the_delivered_files():
    """File sha256 of all four; arrays digest of the two small mesh files (the GS digests: STATUS, CPU). The three
    unchanged files are byte-identical to the previous set; its apartment_1 is the historical entry."""
    from activebench.configuration import file_digest
    for scene, default in policy.DEFAULT_REFERENCES.items():
        assert file_digest(DEFAULT_DIR / (scene + '.npz')) == default['file_sha256']
    for scene in ('apartment_1', 'mp3d_17DRP5sb8fy'):
        samples = SurfaceSamples.load(DEFAULT_DIR / (scene + '.npz'))
        default = policy.DEFAULT_REFERENCES[scene]
        assert policy.arrays_digest(samples) == default['arrays_sha256'] and len(samples.points) == default['points']
        assert policy.check_default_arrays(scene, samples)['file_sha256'] == default['file_sha256']
    if PREVIOUS_DIR.is_dir():
        for scene in ('interior_0007', 'interior_0044', 'mp3d_17DRP5sb8fy'):
            assert file_digest(PREVIOUS_DIR / (scene + '.npz')) == policy.DEFAULT_REFERENCES[scene]['file_sha256']
        old = policy.historical_reference('coverage_reference_default_20261109', 'apartment_1')
        samples = SurfaceSamples.load(PREVIOUS_DIR / 'apartment_1.npz')
        assert file_digest(PREVIOUS_DIR / 'apartment_1.npz') == old['file_sha256']
        assert policy.arrays_digest(samples) == old['arrays_sha256'] and len(samples.points) == old['points']


def test_default_inputs_and_arrays_must_both_match(monkeypatch):
    samples = v2([[0, 1, 2], [3, 4, 5]])
    inputs = dict(scene_sha256='a' * 64, proxy_sha256='b' * 64, start=[0.0, 1.0, 2.0])
    monkeypatch.setitem(policy.DEFAULT_REFERENCES, 'x', dict(
        reference_version='flyable_consistent_v2', shell_aabb=None, points=2, file_sha256='f' * 64,
        arrays_sha256=policy.arrays_digest(samples), inputs=inputs))
    assert policy.check_default_inputs('not_declared', {}, None) is None
    assert policy.check_default_arrays('not_declared', samples) is None
    assert policy.check_default_inputs('x', dict(inputs), None)['inputs'] == inputs
    with pytest.raises(ValueError, match=r'proxy_sha256 cccccccc\.\.\. \(default bbbbbbbb\.\.\.\)'):
        policy.check_default_inputs('x', dict(inputs, proxy_sha256='c' * 64), None)
    with pytest.raises(ValueError, match='start'):
        policy.check_default_inputs('x', dict(inputs, start=[0.0, 1.0, 2.0000001]), None)
    with pytest.raises(ValueError, match='shell'):
        policy.check_default_inputs('x', dict(inputs), SHELL)
    match = policy.check_default_arrays('x', samples)
    assert match == dict(set=policy.DEFAULT_SET, file_sha256='f' * 64, arrays_sha256=policy.arrays_digest(samples),
                         points=2, inputs=inputs)
    with pytest.raises(ValueError, match='does not reproduce'):
        policy.check_default_arrays('x', v2([[0, 1, 2], [3, 4, 6]]))
    # The arrays digest ignores provenance fields of the config; the content digest does not.
    relabelled = v2([[0, 1, 2], [3, 4, 5]], source_reference='in_memory:build_flyable_reference')
    assert policy.arrays_digest(relabelled) == policy.arrays_digest(samples)
    assert policy.content_digest(relabelled) != policy.content_digest(samples)


def test_prepared_reference_must_be_the_declared_default_and_the_pinned_file():
    shells = dict(interior_0007=SHELL)
    assert policy.check_assets(_record(), shells) == dict(interior_0007='flyable_consistent_v2_shell')
    for key, value in (('arrays_sha256', '0' * 64), ('declared_default', None),
                       ('declared_default', dict(set='another_set', arrays_sha256='0' * 64))):
        record = _record()
        record['coverage_references']['interior_0007'][key] = value
        with pytest.raises(ValueError, match='not the declared default reference of coverage_reference_default_20261109b'):
            policy.check_assets(record, shells)
    record = _record()
    record['files']['surface/interior_0007.npz'] = '0' * 64
    with pytest.raises(ValueError, match='does not describe the pinned file surface/interior_0007.npz'):
        policy.check_assets(record, shells)
    # A scene the set does not declare must not claim a default; the historical recipes are not compared with it.
    other = dict(coverage_reference_policy=policy.POLICY, files=dict(), coverage_references=dict())
    other['files']['surface/room.npz'] = PINNED
    other['coverage_references']['room'] = dict(reference_version='flyable_consistent_v2', recipe='current',
                                               shell_aabb=None, file_sha256=PINNED, declared_default=None)
    assert policy.check_assets(other, dict(room=None)) == dict(room='flyable_consistent_v2')
    other['coverage_references']['room']['declared_default'] = dict(set=policy.DEFAULT_SET)
    with pytest.raises(ValueError, match='claims a default'):
        policy.check_assets(other, dict(room=None))
    historical = _record(version='flyable_consistent_v2', recipe='flyable_consistent_v2', shell=None)
    historical['coverage_references']['interior_0007']['declared_default'] = None
    assert policy.check_assets(historical, shells, allow_historical=True) == dict(interior_0007='flyable_consistent_v2')


def test_flyable_builder_requirements_name_a_missing_torch(monkeypatch):
    import sys
    found = policy.flyable_builder_requirements()
    assert found['ok'] is (not found['problems']) and found['python'] == sys.executable
    monkeypatch.setitem(sys.modules, 'torch', None)          # import torch now raises ImportError
    found = policy.flyable_builder_requirements()
    assert found['ok'] is False and found['torch'] is None
    assert any(problem.startswith('torch is not importable') for problem in found['problems'])


SCENES = Path(__file__).resolve().parents[2] / 'scenes'


@pytest.mark.parametrize('scene', sorted(DEFAULT_SET_FILES))
def test_packaged_clean_episodes_against_the_declared_default_inputs(scene, monkeypatch):
    """CPU, real packaged d0 episodes: every scene has the inputs its default file was built from. apartment_1 flies
    the sealed scene with its v5 proxy (since 2026-11-05), so the superseded f63a09e1 would be refused before
    rendering."""
    import yaml
    from activebench.configuration import load_yaml
    config = load_yaml(SCENES / scene / 'episodes' / (scene + '__d0__s0.yaml'))
    if not Path(config['habitat']['scene_path']).is_file():
        pytest.skip('scene asset not on this machine')
    document = yaml.safe_load((SCENES.parent / 'configs/campaign/default.yaml').read_text())
    declared = dict()
    for entry in document['scenes']:
        declared[entry['id']] = entry['evaluation'].get('coverage_shell_aabb')
    inputs = policy.reference_inputs(config)
    assert policy.check_default_inputs(scene, inputs, declared[scene])['inputs'] == inputs
    if scene == 'apartment_1':
        monkeypatch.setitem(policy.DEFAULT_REFERENCES, scene,
                            policy.historical_reference('coverage_reference_default_20261109', scene))
        with pytest.raises(ValueError, match='scene_sha256 c5a7fa43.*default c0b1314d.*proxy_sha256 a2ce05cb.*default f7b6b9f5'):
            policy.check_default_inputs(scene, inputs, declared[scene])
