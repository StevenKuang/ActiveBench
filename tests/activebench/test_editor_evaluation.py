"""CPU catalog contracts; synthetic rendering never establishes scene quality."""
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from activebench.common.camera import CameraIntrinsics
from activebench.configuration import file_digest
from activebench.editor import evaluation as editor
from activebench.eval.surface_samples import SurfaceSamples

REAL_DEFAULT_BUILDERS = editor._default_builders      # the simulator-backed builders, before any fixture patches them


class FakeSim:
    def __init__(self, payload):
        self.payload = payload
        self.intrinsics = CameraIntrinsics.from_hfov(**{
            'width': payload['habitat']['width'], 'height': payload['habitat']['height'],
            'hfov_deg': payload['habitat']['hfov']})
        self.closed = False
        self.index = 0
        self.env = SimpleNamespace(sim=SimpleNamespace(pathfinder=SimpleNamespace(
            is_loaded=True, seed=lambda value: None, get_random_navigable_point=self.nav_point)))
        self.rendered = []

    def nav_point(self):
        self.index += 1
        return np.asarray([(-1 if self.index % 2 else 1) * (1 + self.index / 100), 0, 0.0])

    def sample_navigable_points(self, count, seed):
        return np.asarray([self.nav_point() for _ in range(min(count, 20))])

    def render_clean(self, pose):
        self.rendered.append(pose.copy())
        h, w = self.intrinsics.height, self.intrinsics.width
        return {'rgb': np.full((h, w, 3), 70, np.uint8), 'depth': np.ones((h, w), np.float32)}

    def observe(self, pose, time):
        result = self.render_clean(pose)
        if self.payload['campaign']['difficulty'] != 'd0' and pose.position[0] < 0:
            result['depth'][:3] = 0.5
        return result

    def close(self):
        self.closed = True


@pytest.fixture
def configured(tmp_path, monkeypatch):
    asset = tmp_path / 'scene.glb'
    asset.write_bytes(b'CPU synthetic scene asset')
    base = dict(habitat=dict(scene_path=str(asset), width=4, height=4, hfov=75),
        seed=0, start_pose=[0, 1, 0, 0, 0], distractors=[], humans=[],
        episode=dict(clock_mode='realtime_wall_v1', max_sim_time=2, capture_cost=0),
        campaign=dict(scene='room', protocol='editor-test', difficulty='d0'))
    configs = {d: dict(copy.deepcopy(base), campaign=dict(base['campaign'], difficulty=d))
               for d in ('d0', 'd1', 'd2', 'd3')}
    scene = dict(id='room', enabled=True, evaluation=dict(
        uniform=dict(count=2, seed=12, points=[[0, 1, 0], [1, 1, 0]], resolution=4, min_valid_fraction=.5),
        regional=dict(severe_count=1, clean_count=1, candidate_count=12, nav_samples=20,
            seed=34, reference_interval_s=1, clearance_dt_s=.1, severe_threshold=.4, clean_margin_m=.25,
            views=[dict(position=[-1, 1, 0], yaw=.1, pitch=.2), dict(position=[1, 1, 0], yaw=.3, pitch=-.2)])))
    monkeypatch.setattr(editor, '_surface', lambda sim, scene: SurfaceSamples(
        np.asarray([[0, 0, 0], [0, 1, 0]], dtype=np.float32), np.asarray([[0, 1, 0], [1, 0, 0]], dtype=np.float32)))
    monkeypatch.setattr(editor, '_default_builders', lambda sim_factory: dict(simulator=sim_factory, flyable=fake_flyable))
    return configs, scene


FLYABLE_POINTS = np.asarray([[0, 0.5, 0], [0, 1, 0], [0, -2, 0], [0, 7, 0], [9, 1, 0], [0.4, 1, 0.4]], dtype=np.float32)


def fake_flyable(clean):
    """Synthetic stand-in for build_flyable_reference (no rendering): a v2-labelled reference and its receipt."""
    normals = np.tile(np.asarray([[0, 1, 0]], dtype=np.float32), (len(FLYABLE_POINTS), 1))
    samples = SurfaceSamples(FLYABLE_POINTS.copy(), normals, config=dict(reference_version='flyable_consistent_v2'))
    return samples, dict(reference_version='flyable_consistent_v2', viewpoints=1, views=16, points=len(FLYABLE_POINTS),
                         scene_path=clean['habitat']['scene_path'])


def test_public_and_legacy_samplers_are_identical_helpers():
    from activebench.eval import catalog_sampling
    root = Path(__file__).resolve().parents[2]
    for name, helpers in (
        ('build_uniform_eval_set', ('standing_points', 'cube_poses', 'mid_height_correction', 'farthest_points')),
        ('build_shared_eval_set', ('Candidate', 'build_candidates', 'occlusion_counts', 'clean_certifications'))):
        spec = importlib.util.spec_from_file_location(name, root / 'scripts' / (name + '.py'))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for helper in helpers:
            assert getattr(module, helper) is getattr(catalog_sampling, helper)


def test_cube_camera_independent_and_sampler_returns_actual_centers(configured):
    configs, scene = configured
    original = copy.deepcopy(configs['d0'])
    with pytest.raises(ValueError, match='90-degree'):
        editor.sample_uniform(FakeSim(original), scene)
    sim = FakeSim(editor.cube_payload(original, scene))
    sampled = editor.sample_uniform(sim, scene)
    assert configs['d0'] == original
    assert sampled['selected'] == 2 and sampled['shortfalls'] == []
    assert len(sampled['valid_depth_fractions'][0]) == 6
    assert np.asarray(sampled['points'])[:, 1].tolist() == [1.4, 1.4]
    assert sim.intrinsics.width == sim.intrinsics.height == 4


def test_regional_real_selection_is_deterministic_and_closes_every_sim(configured):
    configs, scene = configured
    sims = []
    def factory(config):
        sims.append(FakeSim(config))
        return sims[-1]
    first = editor.sample_regional(factory, configs, scene)
    second = editor.sample_regional(factory, configs, scene)
    assert first == second
    assert first['shortfalls'] == []
    assert all(v['severe'] and v['clean'] for v in first['counts'].values())
    assert all(sim.closed for sim in sims)


def test_new_clean_labels_require_both_clearance_and_zero_exposure(configured, monkeypatch):
    configs, scene = configured
    scene['evaluation']['regional']['views'][0]['position'][0] = -.1
    class FractionSim(FakeSim):
        def observe(self, pose, time):
            result = self.render_clean(pose)
            if pose.position[0] < 0:
                result['depth'][0, 0] = .5
            return result
    sim = FractionSim(configs['d0'])
    candidates = [editor._candidate(sim, view) for view in scene['evaluation']['regional']['views']]
    for candidate in candidates:
        candidate._intrinsics = sim.intrinsics
    _, certified, fractions, labels, _ = editor._measure(FractionSim, configs, scene, candidates)
    assert all(certified[d][0] for d in certified)
    assert all(0 < fractions[d][0] < .4 for d in fractions)
    assert all(labels[0][d] == 'mixed' and labels[1][d] == 'clean' for d in fractions)
    # Historical policy is untouched; only the explicit editor protocol fixes it.
    from activebench.eval.shared_eval import select_two_pole
    result = select_two_pole(np.asarray([[-1, 1, 0], [1, 1, 0]]),
        {'d1': np.asarray([.1, 0]), 'd2': np.asarray([.9, 0])},
        {'d1': np.asarray([True, True]), 'd2': np.asarray([True, True])}, 1, 1)
    assert result.labels[0]['d1'] == 'clean'


def test_fixed_references_roundtrip_both_public_validators_and_edited_poses(configured, tmp_path):
    from activebench.campaign import validate_assets, validate_regional_assets
    configs, scene = configured
    sims = []
    def factory(config):
        sims.append(FakeSim(config))
        return sims[-1]
    project = dict(scenes=[scene])
    result = editor.prepare_fixed_references(project, {'room': configs}, tmp_path / 'references', factory)
    selected = [('room__%s__s0' % d, Path('config.yaml'), payload) for d, payload in configs.items()]
    assets = validate_assets(Path(result['assets_dir']), selected)
    regional = validate_regional_assets(Path(result['regional_dir']), selected)
    assert len(assets['groups']) == 1
    assert regional['room__s0']['protocol'] == editor.REGIONAL_PROTOCOL
    cube_root = Path(result['assets_dir']) / 'eval' / 'room__s0'
    cube = json.loads((cube_root / 'transforms_eval_shared.json').read_text())
    assert len(cube['frames']) == 12
    assert [frame['stratum'] for frame in cube['frames'][:6]] == ['front','right','back','left','up','down']
    for index, position in enumerate(scene['evaluation']['uniform']['points']):
        assert np.allclose(np.asarray(cube['frames'][index * 6]['transform_matrix'])[:3, 3], position)
    reference = json.loads((Path(result['regional_dir']) / 'room__s0' / 'transforms_eval_shared.json').read_text())
    assert len(reference['frames']) == 2
    assert np.allclose(np.asarray(reference['frames'][0]['transform_matrix'])[:3,3], [-1,1,0])
    assert reference['frames'][0]['occlusion']['d1']['class'] == 'severe'
    assert reference['frames'][1]['occlusion']['d1']['class'] == 'clean'
    assert all(sim.closed for sim in sims)
    for difficulty in ('d1','d2','d3'):
        payload = np.load(Path(result['regional_dir']) / 'room__s0' / ('masks_%s.npz' % difficulty))
        assert payload['occ_count'].dtype == np.uint16
    before = file_digest(cube_root / 'transforms_eval_shared.json')
    with pytest.raises(ValueError, match='immutable'):
        editor.prepare_fixed_references(project, {'room': configs}, tmp_path / 'references', factory)
    assert file_digest(cube_root / 'transforms_eval_shared.json') == before
    changed = copy.deepcopy(configs)
    changed['d1']['episode']['max_sim_time'] = 3
    with pytest.raises(ValueError, match='do not match'):
        validate_regional_assets(Path(result['regional_dir']), [('room__d1__s0', Path('x'), changed['d1'])])


def test_regional_preparation_preserves_honest_failure(configured, tmp_path):
    configs, scene = configured
    scene['evaluation']['regional']['views'] = [dict(position=[1,1,0])]
    with pytest.raises(ValueError, match='severe and clean'):
        editor.prepare_fixed_references(dict(scenes=[scene]), {'room': configs}, tmp_path / 'failed', FakeSim)
    receipt = json.loads((tmp_path / 'failed' / 'preparation.json').read_text())
    assert receipt['complete'] is False
    assert 'severe and clean' in receipt['failure']


def test_fixed_cube_rejects_whole_panorama_and_does_not_resample(configured, tmp_path):
    configs, scene = configured
    class EscapeSim(FakeSim):
        def render_clean(self, pose):
            result = super().render_clean(pose)
            if pose.pitch > 1:
                result['depth'][:] = 0
            return result
    sim = EscapeSim(editor.cube_payload(configs['d0'], scene))
    with pytest.raises(ValueError, match='six-face'):
        editor._fixed_cube(sim, scene, tmp_path/'cube')
    assert len(sim.rendered) == 6
    assert not (tmp_path/'cube'/'transforms_eval_shared.json').exists()
    assert not list((tmp_path/'cube'/'gt').glob('*'))


@pytest.mark.parametrize('centers', [[], [[1, 2, 3]], [[1, 2, 3], [1, 2, float('nan')]]])
def test_fixed_cube_requires_exact_finite_edited_centers(configured, tmp_path, centers):
    configs, scene = configured
    scene['evaluation']['uniform']['points'] = centers
    with pytest.raises(ValueError, match='exactly the requested'):
        editor._fixed_cube(FakeSim(editor.cube_payload(configs['d0'], scene)), scene, tmp_path/'cube')


@pytest.mark.parametrize('change', ['missing_difficulty', 'changed_camera', 'changed_start', 'actors_in_static'])
def test_cross_difficulty_reference_mismatch_rejected_before_writing(configured, tmp_path, change):
    configs, scene = configured
    if change == 'missing_difficulty':
        del configs['d3']
    elif change == 'changed_camera':
        configs['d1']['habitat']['hfov'] += 1
    elif change == 'changed_start':
        configs['d2']['start_pose'][0] = .1
    else:
        configs['d0']['distractors'] = [dict(object_template='box')]
    with pytest.raises(ValueError):
        editor.prepare_fixed_references(dict(scenes=[scene]), {'room': configs}, tmp_path / 'invalid', FakeSim)
    assert not (tmp_path / 'invalid').exists()


def test_fixed_references_with_variable_paths_validate_against_expanded_configs(configured, tmp_path, monkeypatch):
    """Tracked campaigns write ${VAR} paths; campaign-ros loads them expanded (load_yaml)."""
    from activebench.campaign import validate_assets, validate_regional_assets
    from activebench.configuration import expand_values
    configs, scene = configured
    monkeypatch.setenv('AB_TEST_ROOT', str(tmp_path))
    portable = copy.deepcopy(configs)
    for payload in portable.values():
        payload['habitat']['scene_path'] = '${AB_TEST_ROOT}/scene.glb'
    result = editor.prepare_fixed_references(dict(scenes=[scene]), {'room': portable},
                                             tmp_path / 'references', FakeSim)
    record = json.loads((Path(result['assets_dir']) / 'assets.json').read_text())
    assert list(record['groups']['room__s0']['scene_files']) == [str(tmp_path / 'scene.glb')]
    selected = [('room__%s__s0' % d, Path('config.yaml'), expand_values(payload)) for d, payload in portable.items()]
    assert validate_assets(Path(result['assets_dir']), selected)['groups']
    assert validate_regional_assets(Path(result['regional_dir']), selected)['room__s0']


def test_editor_selected_payloads_are_expanded(monkeypatch, tmp_path):
    from campaign_editor.backends.activebench.campaign import _selected
    monkeypatch.setenv('AB_TEST_ROOT', str(tmp_path))
    export = dict(project=dict(seed=0), configs={'room': {'d0': dict(habitat=dict(scene_path='${AB_TEST_ROOT}/a.glb'))}})
    [(key, _, payload)] = _selected(export)
    assert key == 'room__d0__s0' and payload['habitat']['scene_path'] == str(tmp_path / 'a.glb')
    assert export['configs']['room']['d0']['habitat']['scene_path'] == '${AB_TEST_ROOT}/a.glb'   # export untouched


# --- Coverage reference policy ----------------------------------------------------------------------------------------

def _prepare(configs, scene, destination, **kwargs):
    sims = []
    def factory(config):
        sims.append(FakeSim(config))
        return sims[-1]
    result = editor.prepare_fixed_references(dict(scenes=[scene]), {'room': configs}, destination, factory, **kwargs)
    assert all(sim.closed for sim in sims)
    record = json.loads((Path(result['assets_dir']) / 'assets.json').read_text())
    return result, record, SurfaceSamples.load(Path(result['assets_dir']) / 'surface' / 'room.npz')


def test_reference_without_declared_shell_is_flyable_v2_and_recorded(configured, tmp_path):
    from activebench.eval import coverage_reference as policy
    configs, scene = configured
    result, record, samples = _prepare(configs, scene, tmp_path / 'references')
    entry = record['coverage_references']['room']
    assert record['coverage_reference_policy'] == policy.POLICY
    assert entry['reference_version'] == samples.config['reference_version'] == 'flyable_consistent_v2'
    assert entry['recipe'] == 'current' and entry['shell_aabb'] is None
    assert entry['build']['builder'] == 'build_flyable_reference'
    assert len(samples.points) == len(FLYABLE_POINTS) == entry['points']
    assert entry['content_sha256'] == policy.content_digest(samples)


def test_declared_shell_clips_the_reference_and_records_the_shell(configured, tmp_path):
    from activebench.campaign import validate_assets
    from activebench.eval import coverage_reference as policy
    configs, scene = configured
    scene['evaluation']['coverage_shell_aabb'] = [[-1, 0, -1], [1, 5, 1]]
    result, record, samples = _prepare(configs, scene, tmp_path / 'references')
    entry = record['coverage_references']['room']
    assert entry['reference_version'] == samples.config['reference_version'] == 'flyable_consistent_v2_shell'
    assert entry['shell_aabb'] == [[-1, 0, -1], [1, 5, 1]] and entry['shell_rule'] == 'scene_shell_clip_v1'
    # 0.1 m margin: y 0.5, 1 and the (0.4, 1, 0.4) point stay; y -2 (below the floor), y 7 (above) and x 9 go.
    assert samples.points.tolist() == FLYABLE_POINTS[[0, 1, 5]].tolist()
    assert entry['clip']['removed_by_side'] == dict(below_floor=1, above_ceiling=1, beyond_x=1, beyond_z=0)
    assert samples.config['source_reference'] == 'in_memory:build_flyable_reference'
    selected = [('room__%s__s0' % d, Path('config.yaml'), payload) for d, payload in configs.items()]
    assert policy.check_assets(validate_assets(Path(result['assets_dir']), selected),
                               {'room': scene['evaluation']['coverage_shell_aabb']}) == {
        'room': 'flyable_consistent_v2_shell'}
    with pytest.raises(ValueError, match='different shell'):
        policy.check_assets(record, {'room': None})


def test_historical_grid_v1_only_when_requested_explicitly(configured, tmp_path):
    from activebench.eval import coverage_reference as policy
    configs, scene = configured
    _, record, samples = _prepare(configs, scene, tmp_path / 'v1', coverage_reference_recipe='surface_grid_v1')
    entry = record['coverage_references']['room']
    assert entry['reference_version'] == 'surface_grid_v1' and entry['recipe'] == 'surface_grid_v1'
    assert 'reference_version' not in samples.config and len(samples.points) == 2   # the v1 sampler's own output
    with pytest.raises(ValueError, match='historical recipe'):
        policy.check_assets(record, {'room': None})
    assert policy.check_assets(record, {'room': None}, allow_historical=True) == {'room': 'surface_grid_v1'}
    with pytest.raises(ValueError, match='unknown coverage reference recipe'):
        editor.prepare_fixed_references(dict(scenes=[scene]), {'room': configs}, tmp_path / 'x', FakeSim,
                                        coverage_reference_recipe='v3')
    assert not (tmp_path / 'x').exists()


def test_reference_with_another_version_is_refused(configured, tmp_path, monkeypatch):
    configs, scene = configured
    def v1_labelled(clean):
        samples, receipt = fake_flyable(clean)
        return SurfaceSamples(samples.points, samples.normals, config={}), receipt
    monkeypatch.setattr(editor, '_default_builders', lambda sim_factory: dict(simulator=sim_factory, flyable=v1_labelled))
    with pytest.raises(ValueError, match='requires flyable_consistent_v2'):
        editor.prepare_fixed_references(dict(scenes=[scene]), {'room': configs}, tmp_path / 'refused', FakeSim)
    receipt = json.loads((tmp_path / 'refused' / 'preparation.json').read_text())
    assert receipt['complete'] is False and not (tmp_path / 'refused' / 'assets' / 'surface' / 'room.npz').exists()


def test_invalid_declared_shell_is_refused_before_writing(configured, tmp_path):
    configs, scene = configured
    scene['config'] = dict(habitat=dict(workspace_aabb=[[-1, 0, -1], [1, 4, 1]]))
    scene['evaluation']['coverage_shell_aabb'] = [[-1, 0, -1], [1, 3, 1]]   # below the flight box top
    with pytest.raises(ValueError, match='contain the declared'):
        editor.prepare_fixed_references(dict(scenes=[scene]), {'room': configs}, tmp_path / 'invalid', FakeSim)
    assert not (tmp_path / 'invalid').exists()


def test_runtime_proxy_is_required_by_the_real_builder(configured):
    configs, _ = configured
    with pytest.raises(ValueError, match='runtime collision proxy'):
        editor._flyable_from_runtime_proxy(configs['d0'])


# --- Evaluation cameras inside the declared workspace box -------------------------------------------------------------

class SpreadSim(FakeSim):
    """Navmesh samples on a line x = 0..19 at z = 0, so a box on x selects a known subset."""
    def sample_navigable_points(self, count, seed):
        return np.asarray([[float(i), 0, 0] for i in range(20)])


def test_uniform_sampler_rejects_centers_outside_the_box_and_keeps_the_rest(configured):
    configs, scene = configured
    scene['evaluation']['uniform']['count'] = 4
    free = editor.sample_uniform(SpreadSim(editor.cube_payload(configs['d0'], scene)), scene)
    boxed_scene = copy.deepcopy(scene)
    boxed_scene['config'] = dict(habitat=dict(workspace_aabb=[[-0.5, -1, -1], [14.5, 3, 1]]))
    boxed = editor.sample_uniform(SpreadSim(editor.cube_payload(configs['d0'], scene)), boxed_scene)
    inside = [p for p in free['points'] if p[0] <= 14.5]
    assert len(inside) < 4 and boxed['selected'] == 4
    assert boxed['points'][:len(inside)] == inside              # same ranking: the in-box picks are kept, in order
    assert all(p[0] <= 14.5 for p in boxed['points'])
    assert any(r.get('outside_workspace_box') for r in boxed['rejected'])
    assert boxed['workspace_box'] == [[-0.5, -1, -1], [14.5, 3, 1]] and 'workspace_box' not in free


# --- Rule regional_quota_topup_v1 (every regional class gets its quota) -------------------------------------------

def _topup_scene(scene, **regional):
    scene = copy.deepcopy(scene)
    scene['evaluation']['regional'].update(dict(severe_count=5, clean_count=5, candidate_count=4, views=[]), **regional)
    return scene


def _classes_follow_the_unchanged_definitions(result, threshold=.4):
    for label in result['labels']:
        for item in label.values():
            expected = ('severe' if item['frac'] >= threshold else 'clean'
                        if item['certified_clean'] and item['frac'] == 0 else 'mixed')
            assert item['class'] == expected


def test_regional_topup_draws_seeded_rounds_until_every_quota_class_is_full(configured, monkeypatch):
    configs, scene = configured
    scene = _topup_scene(scene)
    assert editor.REGIONAL_TOPUP_RULE == 'regional_quota_topup_v1' and editor.REGIONAL_TOPUP_CAP == 2000
    first = editor.sample_regional(FakeSim, configs, scene)
    assert first == editor.sample_regional(FakeSim, configs, scene)                  # deterministic
    assert first['shortfalls'] == []
    assert all(c['severe'] >= 5 and c['clean'] >= 5 for c in first['counts'].values())
    _classes_follow_the_unchanged_definitions(first)
    topup = first['topup']
    assert topup['rule'] == 'regional_quota_topup_v1' and topup['batch'] == 4 and len(topup['rounds']) >= 2
    assert topup['drawn'] == 4 * len(topup['rounds']) and topup['cap_reached_with_shortfalls'] is False
    seeds = [r['seed'] for r in topup['rounds']]
    assert seeds[0] == first['candidate_seed'] and len(set(seeds)) == len(seeds)
    assert seeds[1:] == [editor.topup_seed(first['candidate_seed'], 'room__s0', k) for k in range(1, len(seeds))]
    assert topup['rounds'][-1]['shortfalls'] == [] and all(r['shortfalls'] for r in topup['rounds'][:-1])
    # Round 0 alone is the historical sampler; the top-up keeps its selection and only adds views.
    monkeypatch.setattr(editor, 'REGIONAL_TOPUP_CAP', 4)
    single = editor.sample_regional(FakeSim, configs, scene)
    assert len(single['topup']['rounds']) == 1 and single['shortfalls']
    assert single['topup']['cap_reached_with_shortfalls'] is True                   # reported, never relaxed
    assert all(view in first['views'] for view in single['views'])
    assert len(first['views']) > len(single['views'])


def test_regional_topup_stops_at_the_cap_with_honest_shortfalls(configured, monkeypatch):
    configs, scene = configured
    monkeypatch.setattr(editor, 'REGIONAL_TOPUP_CAP', 10)
    result = editor.sample_regional(FakeSim, configs, _topup_scene(scene, severe_count=50, clean_count=50))
    assert result['topup']['drawn'] == 10 and [r['requested'] for r in result['topup']['rounds']] == [4, 4, 2]
    assert result['topup']['cap_reached_with_shortfalls'] is True
    assert any(item.endswith('/50 views') for item in result['shortfalls'])
    _classes_follow_the_unchanged_definitions(result)


def test_regional_topup_keeps_saved_views_that_still_qualify(configured):
    configs, scene = configured
    saved = [dict(position=[-1.5, 1.2, 0.0], yaw=.1, pitch=.2, stratum='level'),     # severe in d1-d3 (x < 0)
             dict(position=[1.5, 1.2, 0.0], yaw=.3, pitch=-.2, stratum='level')]     # clean in every condition
    scene = _topup_scene(scene, severe_count=1, clean_count=1, views=copy.deepcopy(saved))
    result = editor.sample_regional(FakeSim, configs, scene)
    assert result['views'] == saved and result['shortfalls'] == []                   # quotas met: nothing drawn
    assert result['topup']['drawn'] == 0 and result['topup']['kept_saved_views'] == 2
    assert result['topup']['selected_origins'] == ['saved', 'saved']
    # A saved view in no quota pool is dropped; the short classes are topped up from new rounds.
    class Mixed(FakeSim):
        def observe(self, pose, time):
            result = self.render_clean(pose)
            if self.payload['campaign']['difficulty'] != 'd0':
                result['depth'][0, 0] = 0.5 if pose.position[0] > 1.4 and pose.position[0] < 1.6 else 1
                if pose.position[0] < 0:
                    result['depth'][:3] = 0.5
            return result
    scene = _topup_scene(scene, severe_count=2, clean_count=2, views=copy.deepcopy(saved))
    topped = editor.sample_regional(Mixed, configs, scene)
    assert saved[0] in topped['views'] and saved[1] not in topped['views']
    assert topped['topup']['dropped_saved_views'] == [dict(index=1, reason='no longer in a quota pool')]
    assert topped['shortfalls'] == [] and topped['topup']['drawn'] > 0
    _classes_follow_the_unchanged_definitions(topped)


def test_regional_topup_record_survives_the_measurement_receipt(configured):
    from campaign_editor.backends.activebench.measurements import validate_measurement
    configs, scene = configured
    project = dict(seed=0, trajectory_seed=0, budget_seconds=2, scenes=[])
    scene = _topup_scene(scene)
    scene.update(config=dict(habitat=dict(scene_path='scene.glb')), start_pose=[0, 1, 0, 0, 0], constraints={},
                 difficulty_profiles={d: dict(humans=[], distractors=[]) for d in ('d0', 'd1', 'd2', 'd3')})
    result = editor.sample_regional(FakeSim, configs, scene, project=project)
    receipt = validate_measurement(result['measurement'])
    assert receipt['topup']['rule'] == 'regional_quota_topup_v1'
    broken = copy.deepcopy(receipt)
    broken['topup']['selected_origins'] = broken['topup']['selected_origins'][:-1]
    with pytest.raises(ValueError, match='top-up'):
        validate_measurement(broken)


def test_regional_candidates_are_restricted_to_the_box():
    from activebench.eval import catalog_sampling
    payload = dict(habitat=dict(width=4, height=4, hfov=75), campaign=dict(difficulty='d0'))
    args = SimpleNamespace(candidates=12, nav_samples=20)
    free = catalog_sampling.build_candidates(FakeSim(payload), np.random.default_rng(3), args)
    boxed = catalog_sampling.build_candidates(FakeSim(payload), np.random.default_rng(3), args,
                                              workspace_box=[[0, -1, -1], [5, 3, 1]])
    assert any(c.pose.position[0] < 0 for c in free)
    assert boxed and all(0 <= c.pose.position[0] <= 5 for c in boxed)


# --- The interpreter of the flyable build and the declared default set (platform-integration review) -------------

def test_real_flyable_builder_without_torch_cuda_is_refused_before_writing(configured, tmp_path, monkeypatch):
    """The real builder needs torch with CUDA; a Habitat venv without it is refused before any file exists."""
    from activebench.eval import coverage_reference as policy
    configs, scene = configured
    monkeypatch.setattr(editor, '_default_builders', REAL_DEFAULT_BUILDERS)
    monkeypatch.setattr(policy, 'flyable_builder_requirements', lambda device='cuda': dict(
        ok=False, python='/venv/bin/python', problems=['torch is not importable (ModuleNotFoundError)']))
    project = dict(scenes=[scene])
    with pytest.raises(ValueError, match='needs torch with CUDA.*torch is not importable'):
        editor.prepare_fixed_references(project, dict(room=configs), tmp_path / 'fixed', FakeSim)
    with pytest.raises(ValueError, match='needs torch with CUDA.*torch is not importable'):
        editor.prepare_coverage_reference(project, dict(room=configs), tmp_path / 'coverage')
    assert not (tmp_path / 'fixed').exists() and not (tmp_path / 'coverage').exists()
    # The historical grid recipe renders with the simulator only and needs no torch.
    assert editor.prepare_fixed_references(project, dict(room=configs), tmp_path / 'v1', FakeSim,
                                           coverage_reference_recipe='surface_grid_v1')['complete'] is True


def test_prebuilt_coverage_reference_moves_in_unchanged(configured, tmp_path):
    from activebench.campaign import validate_assets
    from activebench.eval import coverage_reference as policy
    configs, scene = configured
    scene['evaluation']['coverage_shell_aabb'] = [[-1, 0, -1], [1, 5, 1]]
    project = dict(scenes=[scene])
    built = editor.prepare_coverage_reference(project, dict(room=configs), tmp_path / 'coverage')
    assert built['complete'] is True and built['requirements'] is None      # synthetic builders: no torch probe
    entry = built['coverage_references']['room']
    assert entry['reference_version'] == 'flyable_consistent_v2_shell' and entry['declared_default'] is None
    result = editor.prepare_fixed_references(project, dict(room=configs), tmp_path / 'references', FakeSim,
                                             coverage_references=tmp_path / 'coverage')
    assets = Path(result['assets_dir'])
    record = json.loads((assets / 'assets.json').read_text())
    assert record['coverage_references']['room'] == entry
    assert file_digest(assets / 'surface' / 'room.npz') == entry['file_sha256'] == record['files']['surface/room.npz']
    assert not (tmp_path / 'coverage' / 'surface' / 'room.npz').exists()
    selected = [('room__%s__s0' % d, Path('config.yaml'), payload) for d, payload in configs.items()]
    shells = dict(room=scene['evaluation']['coverage_shell_aabb'])
    assert policy.check_assets(validate_assets(assets, selected), shells) == dict(room='flyable_consistent_v2_shell')


def test_prebuilt_coverage_reference_that_changed_or_differs_is_refused(configured, tmp_path):
    configs, scene = configured
    project = dict(scenes=[scene])
    editor.prepare_coverage_reference(project, dict(room=configs), tmp_path / 'coverage')
    surface = tmp_path / 'coverage' / 'surface' / 'room.npz'
    original = surface.read_bytes()
    surface.write_bytes(original + b'changed')
    with pytest.raises(ValueError, match='missing or changed'):
        editor.prepare_fixed_references(project, dict(room=configs), tmp_path / 'a', FakeSim,
                                        coverage_references=tmp_path / 'coverage')
    surface.write_bytes(original)
    boxed = copy.deepcopy(scene)
    boxed['evaluation']['coverage_shell_aabb'] = [[-1, 0, -1], [1, 5, 1]]
    with pytest.raises(ValueError, match='the policy requires flyable_consistent_v2_shell'):
        editor.prepare_fixed_references(dict(scenes=[boxed]), dict(room=configs), tmp_path / 'b', FakeSim,
                                        coverage_references=tmp_path / 'coverage')
    with pytest.raises(ValueError, match='another policy or recipe'):
        editor.prepare_fixed_references(project, dict(room=configs), tmp_path / 'c', FakeSim,
                                        coverage_reference_recipe='flyable_consistent_v2',
                                        coverage_references=tmp_path / 'coverage')
    with pytest.raises(ValueError, match='surface_grid_v1'):
        editor.prepare_coverage_reference(project, dict(room=configs), tmp_path / 'd',
                                          coverage_reference_recipe='surface_grid_v1')
    assert not (tmp_path / 'c').exists() and not (tmp_path / 'd').exists()


def _declare_room_default(monkeypatch, configs, **changes):
    """Declare a default reference for the synthetic scene room: the fake_flyable arrays on its inputs."""
    from activebench.eval import coverage_reference as policy
    clean = configs['d0']
    samples, _ = fake_flyable(clean)
    declared = dict(reference_version='flyable_consistent_v2', shell_aabb=None, points=len(samples.points),
                    file_sha256='f' * 64, arrays_sha256=policy.arrays_digest(samples),
                    inputs=dict(scene_sha256=file_digest(clean['habitat']['scene_path']), proxy_sha256=None,
                                start=[0.0, 1.0, 0.0]))
    declared.update(changes)
    monkeypatch.setitem(policy.DEFAULT_REFERENCES, 'room', declared)
    return declared


def test_declared_default_is_reproduced_and_recorded(configured, tmp_path, monkeypatch):
    from activebench.campaign import validate_assets
    from activebench.eval import coverage_reference as policy
    configs, scene = configured
    declared = _declare_room_default(monkeypatch, configs)
    result, record, samples = _prepare(configs, scene, tmp_path / 'references')
    entry = record['coverage_references']['room']
    assert entry['declared_default'] == dict(set=policy.DEFAULT_SET, file_sha256='f' * 64, points=len(FLYABLE_POINTS),
                                             arrays_sha256=declared['arrays_sha256'], inputs=declared['inputs'])
    assert entry['inputs'] == declared['inputs'] and entry['arrays_sha256'] == policy.arrays_digest(samples)
    selected = [('room__%s__s0' % d, Path('config.yaml'), payload) for d, payload in configs.items()]
    validated = validate_assets(Path(result['assets_dir']), selected)
    assert policy.check_assets(validated, dict(room=None)) == dict(room='flyable_consistent_v2')
    for key, value in (('declared_default', None), ('arrays_sha256', '0' * 64), ('file_sha256', '0' * 64)):
        changed = copy.deepcopy(validated)
        changed['coverage_references']['room'][key] = value
        with pytest.raises(ValueError, match='declared default|pinned file'):
            policy.check_assets(changed, dict(room=None))


def test_build_that_cannot_reproduce_the_declared_default_is_refused(configured, tmp_path, monkeypatch):
    configs, scene = configured
    _declare_room_default(monkeypatch, configs, inputs=dict(scene_sha256='c' * 64, proxy_sha256='p' * 64,
                                                            start=[0.0, 1.0, 0.0]))
    built = []
    def flyable(clean):
        built.append(clean)
        return fake_flyable(clean)
    monkeypatch.setattr(editor, '_default_builders', lambda sim_factory: dict(simulator=sim_factory, flyable=flyable))
    project = dict(scenes=[scene])
    with pytest.raises(ValueError, match='room: the coverage reference policy cannot reproduce.*scene_sha256.*proxy_sha256'):
        editor.prepare_fixed_references(project, dict(room=configs), tmp_path / 'inputs', FakeSim)
    assert not built and not (tmp_path / 'inputs').exists()       # refused before any rendering or writing
    # Same inputs, other points: the build runs and is refused; the refused file stays for diagnosis.
    _declare_room_default(monkeypatch, configs, arrays_sha256='0' * 64)
    with pytest.raises(ValueError, match='does not reproduce the declared default'):
        editor.prepare_fixed_references(project, dict(room=configs), tmp_path / 'arrays', FakeSim)
    assert built and (tmp_path / 'arrays' / 'assets' / 'surface' / 'room.npz').is_file()
    assert json.loads((tmp_path / 'arrays' / 'preparation.json').read_text())['complete'] is False
    # The explicit historical v2 recipe is not the default and is not compared with it.
    assert editor.prepare_fixed_references(project, dict(room=configs), tmp_path / 'historical', FakeSim,
                                           coverage_reference_recipe='flyable_consistent_v2')['complete'] is True
