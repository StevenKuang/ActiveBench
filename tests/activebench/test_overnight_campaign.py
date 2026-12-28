"""CPU-only tests for frozen overnight inputs, references and scheduler boundaries."""
import json
import math
from pathlib import Path
import pytest
import yaml
from activebench import overnight_campaign as overnight
from activebench.configuration import file_digest, write_json


@pytest.fixture
def archive(tmp_path):
    root=tmp_path/'archive'
    for scene,version in overnight.SCENES.items():
        for condition in ('d0','dyn'):
            folder=root/'configs/bench'/('campaign_'+version); folder.mkdir(parents=True,exist_ok=True)
            config={'habitat':{'scene_path': '/fake/'+scene+('.gs.ply' if version=='v6' else '.glb'),
                'width':640,'height':480,'hfov':75.1781789379499},
                'seed':0,'start_pose':[1,2,3,168. if version=='v6' else .4,0.],
                'episode':{'collision':'none','max_captures':640},
                'motion':{'speed':.5,'yaw_rate_deg':60.,'pitch_rate_deg':60.},
                'campaign':{'scene':scene,'difficulty':condition,'protocol':'historical'},
                'distractors':[] if condition=='d0' else [{'name':'chair','object_template':'chair','trajectory':{'type':'waypoint_patrol','waypoints':[[0,0,0],[1,0,0]],'speed':.35}}]}
            (folder/f'{scene}__{condition}__s0.yaml').write_text(yaml.safe_dump(config))
    return root


@pytest.fixture
def frozen(tmp_path,archive,monkeypatch):
    from activebench import realtime_campaign
    monkeypatch.setattr(realtime_campaign,'source_identity',lambda: {'CPU':'fixture'})
    root=tmp_path/'campaign'
    with overnight.campaign_lock(root):
        recipe=overnight.freeze_inputs(root,archive=archive,offline_backend='raum-native')
    return root,recipe


def test_default_night_recipe_uses_3000_steps_and_freezes_actual_evaluator(tmp_path,archive,monkeypatch):
    from activebench import realtime_campaign
    monkeypatch.setattr(realtime_campaign,'source_identity',lambda: {'CPU':'fixture'})
    actual={'schema':'CPU fixture','files':{'strategy':'original'}}
    monkeypatch.setattr(overnight,'offline_runtime_identity',lambda: actual)
    root=tmp_path/'default-night'
    recipe=overnight.freeze_inputs(root,archive=archive)
    assert recipe['offline_backend']=='gsplat' and recipe['offline_iterations']==3000
    assert recipe['backend_options']['runtime_identity']==actual
    with pytest.raises(ValueError,match='actual evaluator'):
        overnight.freeze_inputs(tmp_path/'wrong-runtime',archive=archive,
            backend_options={'runtime_identity':{'files':{'strategy':'changed'}}})


def test_prelaunch_queue_waits_for_two_idle_observations_and_times_out_without_launch(tmp_path):
    stamps=[0.]
    def sleep(dt):stamps[0]+=dt
    samples=iter([['another owner'],[],['another owner'],[],[]])
    overnight.wait_for_gpu(tmp_path,30.,gpu_check=lambda:next(samples),clock=lambda:stamps[0],sleep=sleep)
    assert stamps[0]==20.
    assert json.loads((tmp_path/'queue.json').read_text())['state']=='idle'
    with pytest.raises(TimeoutError,match='queue deadline'):
        overnight.wait_for_gpu(tmp_path,10.,gpu_check=lambda:['other live job'],clock=lambda:stamps[0],sleep=sleep)
    assert stamps[0]==30.


@pytest.mark.archived_entry     # the roster of the overnight comparisons names first adapters
def test_frozen_roster_has_all_56_cells_and_explicit_gs_yaw_conversion(frozen):
    root,recipe=frozen
    assert recipe['denominator']==len(recipe['roster'])==56
    assert len(recipe['unsupported_cells'])==4
    assert all(key.endswith('__magician') and key.startswith('interior_') for key in recipe['unsupported_cells'])
    assert recipe['offline_backend']=='raum-native' and recipe['native_deadline_policy']=='none'
    assert recipe['offline_iterations']==1000
    for record in recipe['configs']:
        config=yaml.safe_load(Path(record['config']).read_text())
        assert config['episode']['clock_mode']=='realtime_wall_v1'
        assert config['episode']['max_captures']==100000
        assert config['episode']['realtime']['scheduling']=='overlap'
        assert config['episode']['realtime']['capture_persistence_policy']=='causal_required_async_eval_v1'
        assert config['episode']['realtime']['evaluator_mask_storage_policy']=='bundle_npz_v1'
        assert config['episode']['max_sim_time']==300 and config['episode']['reconstruction_interval']==.1
        assert config['imu']['frequency']==100 and config['imu']['synthesis']=='causal_delayed_centered_v2'
        assert config['episode']['input_mode']=='minimal'
        assert config['distractors']==record['original']['distractors']
        assert file_digest(root/'originals'/Path(record['config']).name)==record['source_sha256']
        if record['scene'].startswith('interior_'):
            assert config['start_pose'][3]==pytest.approx(math.radians(168))
            assert record['conversion']['yaw_transform']=='deg2rad'
        else:
            assert config['start_pose'][3]==.4
    with pytest.raises(ValueError,match='already frozen'):
        overnight.freeze_inputs(root)


def test_prepare_commands_use_separate_qualified_scene_hosts(frozen):
    root,recipe=frozen
    commands=dict(overnight.prepare_commands(root,recipe))
    assert commands['mesh'][0]==overnight.MESH_PY
    assert commands['gs'][0]==overnight.GS_PY
    assert '--points' in commands['mesh'] and commands['mesh'][commands['mesh'].index('--resolution')+1]=='512'
    assert commands['mesh'][commands['mesh'].index('--out-dir')+1]!=commands['gs'][commands['gs'].index('--out-dir')+1]


def asset_fixture(root,scene,recipe=None):
    root.mkdir()
    data=root/'surface'/f'{scene}.npz';data.parent.mkdir();data.write_bytes(scene.encode())
    record={'schema_version':1,'recipe':recipe or {'shared':'fixed'},
            'groups':{scene+'__s0':{'scene_identity':scene}},
            'files':{str(data.relative_to(root)):file_digest(data)}}
    write_json(root/'assets.json',record)
    return record


def test_merge_uses_actual_hashes_and_disjoint_manifest_groups(tmp_path):
    a,b=tmp_path/'mesh',tmp_path/'gs'
    asset_fixture(a,'mesh');asset_fixture(b,'gs')
    merged=overnight.merge_assets([a,b],tmp_path/'assets')
    assert set(merged['groups'])=={'mesh__s0','gs__s0'}
    assert all(file_digest(tmp_path/'assets'/name)==expected for name,expected in merged['files'].items())
    with pytest.raises(ValueError,match='already exist'):
        overnight.merge_assets([a,b],tmp_path/'assets')
    (b/'surface/gs.npz').write_bytes(b'changed')
    with pytest.raises(ValueError,match='hash mismatch'):
        overnight.merge_assets([a,b],tmp_path/'bad')
    assert not (tmp_path/'bad').exists()


@pytest.mark.archived_entry     # the roster of the overnight comparisons names first adapters
def test_lock_excludes_other_owner_and_status_preserves_unsupported_denominator(frozen):
    root,recipe=frozen
    with overnight.campaign_lock(root):
        with pytest.raises(RuntimeError,match='another process'):
            with overnight.campaign_lock(root):pytest.fail('duplicate owner')
    summary=overnight.progress(root)
    assert summary['denominator']==56
    assert summary['counts']=={'not_started':52,'unsupported_not_started':4}


def test_frozen_config_change_rejected_before_launch(frozen):
    root,recipe=frozen
    Path(recipe['configs'][0]['config']).write_text('changed')
    with pytest.raises(ValueError,match='configuration changed'):
        overnight.validate_frozen(root,recipe)


@pytest.mark.archived_entry
def test_execute_schedules_full_roster_before_common_offline(frozen,monkeypatch):
    from activebench import realtime_campaign as campaign
    import activebench.campaign
    root,recipe=frozen
    (root/'assets').mkdir();write_json(root/'assets/assets.json',{'fake':'CPU fixture'})
    monkeypatch.setattr(campaign,'gpu_compute_apps',lambda: [])
    monkeypatch.setattr(activebench.campaign,'validate_assets',lambda *a: {'fake':'CPU fixture'})
    events=[];plans=[]
    monkeypatch.setattr(campaign,'prepare_campaign',lambda plan,out: plans.append(plan))
    monkeypatch.setattr(campaign,'execute_campaign',lambda plan,out: events.append('all acquisitions') or [])
    monkeypatch.setattr(campaign,'execute_offline',lambda plan,out: events.append('common offline'))
    import activebench.campaign_summary
    monkeypatch.setattr(activebench.campaign_summary,'write_results',lambda *a: {'eval_error_count':0})
    overnight.execute(root,recipe)
    assert events==['all acquisitions','common offline']
    assert len(plans[0]['cells'])==56
    assert [cell['key'] for cell in plans[0]['cells']]==[row['key'] for row in recipe['roster']]
    for left,right in zip(plans[0]['cells'][::2],plans[0]['cells'][1::2]):
        assert left['alias']==right['alias']
        assert {left['config']['campaign']['difficulty'],right['config']['campaign']['difficulty']}=={'d0','dyn'}
    assert sum(bool(cell['declared_unsupported_reason']) for cell in plans[0]['cells'])==4
    assert plans[0]['offline_recipe']['backend']=='raum-native'
    assert all(cell['identity_data']['offline_recipe']==plans[0]['offline_recipe'] for cell in plans[0]['cells'])


def test_recipe_mutation_and_source_changes_fail_before_launch(frozen,monkeypatch):
    from activebench import realtime_campaign
    root,recipe=frozen
    modified=dict(recipe,offline_backend='gsplat')
    with pytest.raises(ValueError,match='recipe identity changed'):
        overnight.validate_frozen(root,modified)
    monkeypatch.setattr(realtime_campaign,'source_identity',lambda: {'CPU':'changed'})
    with pytest.raises(ValueError,match='source changed'):
        overnight.validate_frozen(root,recipe)


def test_gpu_busy_is_observed_without_launch_or_retry(frozen,monkeypatch):
    from activebench import realtime_campaign
    root,recipe=frozen
    monkeypatch.setattr(realtime_campaign,'gpu_compute_apps',lambda: ['other GPU owner'])
    with pytest.raises(RuntimeError,match='active compute'):
        overnight.execute(root,recipe,prepare=True)
    assert not (root/'runs').exists() and not (root/'assets-mesh').exists()


def test_independent_baselines_ignore_raum_only_source_drift_but_keep_frozen_identity(frozen,monkeypatch):
    from activebench import realtime_campaign
    root,recipe=frozen
    monkeypatch.setattr(realtime_campaign,'source_identity',lambda: {'CPU':'fixture', 'src/raum/new.py':'changed'})
    overnight.validate_frozen(root,recipe)
    assert recipe['source']=={'CPU':'fixture'}


@pytest.mark.archived_entry
def test_backend_selection_is_frozen_in_campaign_identity(frozen,monkeypatch):
    from activebench import realtime_campaign as campaign
    import activebench.campaign
    from activebench.configuration import digest
    root,recipe=frozen
    recipe['backend_options']={'native_manifest':'/immutable/selection.json',
                              'native_manifest_sha256':'1'*64}
    recipe['identity']=digest({key:value for key,value in recipe.items() if key!='identity'})
    (root/'assets').mkdir();write_json(root/'assets/assets.json',{'fake':'CPU fixture'})
    monkeypatch.setattr(campaign,'gpu_compute_apps',lambda: [])
    monkeypatch.setattr(activebench.campaign,'validate_assets',lambda *a: {'fake':'CPU fixture'})
    plans=[]
    monkeypatch.setattr(campaign,'prepare_campaign',lambda plan,out: plans.append(plan))
    monkeypatch.setattr(campaign,'execute_campaign',lambda *a: [])
    monkeypatch.setattr(campaign,'execute_offline',lambda *a: [])
    import activebench.campaign_summary
    monkeypatch.setattr(activebench.campaign_summary,'write_results',lambda *a: {'eval_error_count':0})
    overnight.execute(root,recipe)
    assert plans[0]['offline_recipe']['backend_options']==recipe['backend_options']
    assert all(cell['identity_data']['offline_recipe']['backend_options']==recipe['backend_options']
               for cell in plans[0]['cells'])


@pytest.mark.archived_entry
def test_unknown_acquisition_cleanup_prevents_the_entire_offline_phase(frozen,monkeypatch):
    from activebench import realtime_campaign as campaign
    import activebench.campaign
    root,recipe=frozen
    (root/'assets').mkdir();write_json(root/'assets/assets.json',{'fake':'CPU fixture'})
    monkeypatch.setattr(campaign,'gpu_compute_apps',lambda: [])
    monkeypatch.setattr(activebench.campaign,'validate_assets',lambda *a: {'fake':'CPU fixture'})
    monkeypatch.setattr(campaign,'prepare_campaign',lambda *a: None)
    monkeypatch.setattr(campaign,'execute_campaign',lambda *a: [{'launch_state':'started','cleanup':None}])
    monkeypatch.setattr(campaign,'execute_offline',lambda *a: pytest.fail('unknown live process ownership'))
    with pytest.raises(RuntimeError,match='cleanup is unknown'):
        overnight.execute(root,recipe)
