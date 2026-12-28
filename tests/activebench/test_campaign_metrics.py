import json
from types import SimpleNamespace

import pytest
from activebench import campaign_metrics as cm
from activebench.replay import RunIndex


def fixture(tmp_path, rows, monkeypatch, action=None):
    root=tmp_path/'campaign';(root/'report').mkdir(parents=True)
    (root/'report/results.json').write_text(json.dumps({'rows':rows}))
    index=RunIndex()
    for r in rows:
        ep=root/'cells'/f"{r['scene']}__{r['condition']}__s{r['seed']}__{r['method']}"/'episode'
        ep.mkdir(parents=True)
        (ep/'manifest.json').write_text('{}')
        index.runs.setdefault(r['scene'],{}).setdefault(r['condition'],{}).setdefault('s'+str(r['seed']),{})[r['method']]=ep
    monkeypatch.setattr(cm,'_actions',lambda *args:action or dict(status='completed',budget_s=300,executed_total=2,started=2,completed=1,refused_endpoint_completions=255))
    return {'r':SimpleNamespace(label='Selected',index=index)},root


def row(scene='a',condition='d1',value=.2,**kw):
    result=dict(scene=scene,condition=condition,seed=0,method='m',acquisition='completed',qualification='qualified',comparable=True,
                actual_acquisition_wall_s=300.1,coverage_status='completed',coverage_observed_frac=value,
                coverage_reference_type='mesh_rendered_surface',offline_reconstruction='completed',native_final_evaluation='not_applicable',
                trajectory_status='not_applicable',geometry_depth_status='not_applicable')
    result.update(kw)
    return result


def metric(data,id):return data['overview']['methods'][0]['metrics'][id]


def test_scene_equal_macro_and_partial_population(tmp_path,monkeypatch):
    rows=[row('a','d0',.1),row('a','d1',.3),row('b','d0',.8)]
    rounds,_=fixture(tmp_path,rows,monkeypatch)
    d=cm.build_campaign_metrics(rounds)
    assert metric(d,'coverage_observed')['value']==pytest.approx(50) # (.2+.8)/2, not .4
    assert metric(d,'coverage_observed')['n']==3
    assert metric(d,'coverage_observed')['scene_n']==2
    assert d['selection']==dict(round='r',domain='all',scene='all',difficulty='all',seed='all',track='common')
    assert d['summary']['total_runs']==3


def test_failure_raw_visible_excluded_and_na_not_zero(tmp_path,monkeypatch):
    good=row('a','d0',.2);bad=row('a','d1',.9);bad.update(acquisition='failed',failure={'message':'Original method failure'},actual_acquisition_wall_s=82,benchmark_metrics={'acquisition_scope':'partial_or_disqualified'})
    unsupported=row('b','d0');unsupported.update(acquisition='unsupported_not_started',unsupported_reason='mesh-only',coverage_status='unavailable')
    rounds,_=fixture(tmp_path,[good,bad,unsupported],monkeypatch)
    d=cm.build_campaign_metrics(rounds)
    assert d['summary']==dict(total_runs=3,completed=1,failed=1,unsupported=1,pending=0,scene_count=2,method_count=1)
    assert d['rows'][1]['metrics']['coverage_observed']['value']==90
    assert d['rows'][1]['reason']=='Original method failure'
    assert not d['rows'][1]['aggregate_eligible']
    m=metric(d,'coverage_observed');assert (m['value'],m['n'],m['expected'],m['status'])==(20,1,3,'partial')
    assert d['rows'][0]['metrics']['ate_m']['status']=='not_applicable'
    assert d['rows'][0]['metrics']['ate_m']['value'] is None
    assert metric(d,'coverage_well_observed')['value'] is None


def test_native_track_and_saved_eval_fields(tmp_path,monkeypatch):
    e=tmp_path/'eval.json';e.write_text(json.dumps({'appearance_per_stratum':{'all':{'psnr':12,'ssim':.7,'lpips':.3}},'geometry':{'completeness@0.05':.4,'bins':{'side':{'completeness@0.05':.5}}}}))
    a=row();a.update(native_final_evaluation='completed',native_cube_eval_path=str(e),native_regional_eval_path=str(e),native_cube_psnr=12)
    rounds,_=fixture(tmp_path,[a],monkeypatch)
    d=cm.build_campaign_metrics(rounds,dict(track='native'))
    ids={x['id'] for x in d['metric_defs']}
    assert 'native_cube_ssim' in ids and 'common_cube_ssim' not in ids
    assert metric(d,'native_cube_ssim')['value']==.7
    assert metric(d,'native_geometry_overall_5cm')['value']==40
    assert metric(d,'native_geometry_side_5cm')['value']==50
    assert metric(d,'native_clean_psnr')['value'] is None
    with pytest.raises(ValueError):cm.build_campaign_metrics(rounds,dict(track='typo'))


def test_action_execution_uses_derived_total_not_refused_endpoints(tmp_path,monkeypatch):
    rounds,_=fixture(tmp_path,[row()],monkeypatch)
    d=cm.build_campaign_metrics(rounds)
    assert metric(d,'actions_executed')['value']==2
    assert d['rows'][0]['actions']['refused_endpoint_completions']==255
    monkeypatch.setattr(cm,'_actions',lambda *a:dict(status='completed',started=2,executed_total=None,execution_evidence_status='partial_unmatched_terminal'))
    d=cm.build_campaign_metrics(rounds)
    assert metric(d,'actions_executed')['value'] is None
    assert d['rows'][0]['metrics']['actions_executed']['reason']=='partial_unmatched_terminal'


def test_report_missing_and_compact_stat_cache(tmp_path,monkeypatch):
    rounds,root=fixture(tmp_path,[row()],monkeypatch)
    p=root/'report/results.json';p.unlink()
    d=cm.build_campaign_metrics(rounds)
    assert d['rows'][0]['reason']=='report_missing'
    assert metric(d,'coverage_observed')['value'] is None
    p.write_text(json.dumps({'rows':[row(benchmark_metrics={'collisions':{'proposals':[{'huge':'operand'}]},'coverage':{'bins':{}}})]}))
    d=cm.build_campaign_metrics(rounds)
    assert metric(d,'coverage_observed')['value']==20
    cached,_,_=cm._report(cm._stamp(p))
    assert 'benchmark_metrics' not in next(iter(cached.values()))
    assert 'proposals' not in str(cached)


def test_domain_filter_and_d0_class_na(tmp_path,monkeypatch):
    a=row('mesh','d0');b=row('gs','d0');b['coverage_reference_type']='gs_rendered_surrogate'
    rounds,_=fixture(tmp_path,[a,b],monkeypatch)
    assert cm.build_campaign_metrics(rounds)['overview']['mixed_domains']
    d=cm.build_campaign_metrics(rounds,dict(domain='mesh',seed='0'))
    assert len(d['rows'])==1 and d['selection']['seed']=='s0'
    m=metric(d,'common_clean_psnr');assert m['status']=='not_applicable' and m['not_applicable']==1


def test_explicit_not_applicable_never_exposes_stale_number():
    assert cm._metric(0, 'not_applicable')['value'] is None
    assert cm._metric(12, 'blocked_acquisition')['value'] is None
    assert cm._metric(float('nan'))['status']=='unavailable'


@pytest.mark.parametrize('budget',[60,120])
def test_declared_short_budget_is_not_treated_as_incomplete(tmp_path,monkeypatch,budget):
    good=row('a','d0',.2,actual_acquisition_wall_s=budget+.01)
    short=row('a','d1',.9,actual_acquisition_wall_s=budget-1)
    rounds,_=fixture(tmp_path,[good,short],monkeypatch,dict(status='completed',budget_s=budget,executed_total=2))
    d=cm.build_campaign_metrics(rounds)
    assert [r['aggregate_eligible'] for r in d['rows']]==[True,False]
    assert metric(d,'coverage_observed')['value']==20
    assert metric(d,'coverage_observed')['status']=='partial'


def test_common_link_names_the_actual_backend_directory(tmp_path,monkeypatch):
    common=tmp_path/'reconstructions/common-raum-native';common.mkdir(parents=True);(common/'gaussians.npz').write_bytes(b'fixture')
    ce=common/'eval.json';ce.write_text(json.dumps({'appearance_per_stratum':{'all':{'psnr':20}},'geometry':{}}))
    rounds,_=fixture(tmp_path,[row(eval_path=str(ce))],monkeypatch)
    d=cm.build_campaign_metrics(rounds)
    assert 'a_reconstruction=common-raum-native' in d['rows'][0]['view_url'] and d['rows'][0]['view_label']=='Open common'


def test_links_match_track_and_missing_report_preserves_operational_status(tmp_path,monkeypatch):
    common=tmp_path/'reconstructions/common-gsplat';common.mkdir(parents=True);(common/'gaussians.npz').write_bytes(b'fixture')
    ce=common/'eval.json';ce.write_text(json.dumps({'appearance_per_stratum':{'all':{'psnr':20}},'geometry':{}}))
    native=tmp_path/'native.npz';native.write_bytes(b'fixture')
    ne=tmp_path/'native.json';ne.write_text(json.dumps({'scored_artifact':{'path':str(native)},'appearance_per_stratum':{'all':{'psnr':15}},'geometry':{}}))
    a=row(eval_path=str(ce),native_cube_eval_path=str(ne),native_final_evaluation='completed')
    b=row('a','d2',eval_path=str(ce));failed=row('b','d1',acquisition='failed',failure='startup')
    unsupported=row('b','d2',acquisition='unsupported_not_started')
    rounds,root=fixture(tmp_path,[a,b,failed,unsupported],monkeypatch)
    d=cm.build_campaign_metrics(rounds,{'track':'native'})
    assert 'a_reconstruction=native-final-evaluation' in d['rows'][0]['view_url']
    assert 'a_reconstruction=common-gsplat' in d['rows'][1]['view_url']
    assert 'native unavailable' in d['rows'][1]['view_label']
    assert 'a_reconstruction=' in d['rows'][2]['view_url'] and d['rows'][2]['view_label']=='Open partial replay'
    assert d['rows'][3]['view_url']==''
    ep=root/'cells/a__d1__s0__m/episode';(ep/'manifest.json').unlink()
    assert cm.build_campaign_metrics(rounds)['rows'][0]['view_url']==''
    for raw in [failed,unsupported]:
        cell=root/'cells'/f"{raw['scene']}__{raw['condition']}__s0__m"
        (cell/'benchmark-run.json').write_text(json.dumps({'alias':'m','config':{'seed':0,'campaign':{'scene':raw['scene'],'difficulty':raw['condition']}}}))
        (cell/'status.json').write_text(json.dumps({'acquisition':raw['acquisition'],'qualification':'failed','failure':'real original failure'}))
    (root/'report/results.json').unlink()
    d=cm.build_campaign_metrics(rounds)
    assert d['rows'][2]['status']=='failed' and d['rows'][3]['status']=='unsupported'
    assert d['rows'][2]['qualification']=='failed'
    assert d['rows'][2]['metrics']['coverage_observed']==dict(value=None,status='unavailable',reason='report_missing')


def test_dynamic_fixed_threshold_and_resource_tracks(tmp_path,monkeypatch):
    a=row(dynamic_primary_fraction=.8,dynamic_frame_fraction_gt_10=.2,dynamic_frame_fraction_gt_05=.8,dynamic_frame_fraction_gt_20=.1,dynamic_view_status='completed',num_gaussians=120,num_train_views=9,train_wall_time_s=12)
    rounds,_=fixture(tmp_path,[a],monkeypatch)
    d=cm.build_campaign_metrics(rounds)
    assert metric(d,'dynamic_exposure')['value']==20
    assert metric(d,'dynamic_exposure_gt_05')['value']==80
    assert metric(d,'dynamic_exposure_gt_20')['value']==10
    assert metric(d,'common_num_gaussians')['value']==120
    n=cm.build_campaign_metrics(rounds,{'track':'native'})
    assert 'common_num_gaussians' not in n['rows'][0]['metrics']
    assert metric(n,'native_num_gaussians')['value'] is None


def test_lookahead_stops_split_by_kind_and_normalized(tmp_path,monkeypatch):
    look=dict(stops=6,stops_by_kind={'static':2,'unknown':1,'dynamic':3})
    a=row(scene='a',path_length_m=50.,benchmark_metrics={'collisions':{'execution_contacts':{'statistics':{'lookahead':look}}}})
    b=row(scene='b',path_length_m=50.,benchmark_metrics={'collisions':{'execution_contacts':{'statistics':{'truncated_commands':0}}}})
    action=dict(status='completed',budget_s=300,executed_total=12,started=12,completed=10,trajectory_started=10,move_to_started=2)
    rounds,_=fixture(tmp_path,[a,b],monkeypatch,action=action)
    d=cm.build_campaign_metrics(rounds)
    m=next(r for r in d['rows'] if r['scene']=='a')['metrics']
    assert m['lookahead_stops']['value']==6
    assert m['lookahead_static_stops']['value']==3      # occupied + unknown / outside cells are scene geometry
    assert m['lookahead_dynamic_stops']['value']==3
    assert m['lookahead_static_per_command']['value']==pytest.approx(3/12)   # trajectory and move_to starts
    assert m['lookahead_dynamic_per_100m']['value']==pytest.approx(6.)
    other=next(r for r in d['rows'] if r['scene']=='b')['metrics']
    for id in ('lookahead_stops','lookahead_static_stops','lookahead_dynamic_per_command','lookahead_static_per_100m'):
        assert other[id]==dict(value=None,status='unavailable',reason='not_lookahead_stop_v1')
    monkeypatch.setattr(cm,'_actions',lambda *args:dict(action,trajectory_started=0,move_to_started=0))
    m=next(r for r in cm.build_campaign_metrics(rounds)['rows'] if r['scene']=='a')['metrics']
    assert m['lookahead_static_stops']['value']==3
    assert m['lookahead_static_per_command']==dict(value=None,status='unavailable',reason='no_started_motion_command')


