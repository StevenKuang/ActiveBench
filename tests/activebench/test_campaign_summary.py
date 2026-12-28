"""CPU result extraction preserves failures and never rewrites published outputs."""
import csv
import json
from pathlib import Path
import shutil
import pytest
from activebench.campaign_summary import write_results
from activebench.configuration import write_json


def fixture(tmp_path):
    keys=['room__d0__s0__random','interior__dyn__s0__magician','room__dyn__s0__activegs']
    recipe={'denominator':3,'identity':'frozen','offline_backend':'gsplat',
            'roster':[{'key':key,'unsupported_reason':'GS-only scene' if i==1 else None} for i,key in enumerate(keys)]}
    success={'acquisition':'completed','offline_reconstruction':'completed','qualification':'qualified',
             'comparable':True,'clock':{'actual_acquisition_wall_s':300.1,'path_length_m':9.2}}
    write_json(tmp_path/'runs/cells'/keys[0]/'status.json',success)
    write_json(tmp_path/'runs/cells'/keys[2]/'status.json',dict(success,acquisition='failed',failure='method failed'))
    evaluation={'config':{'backend':'gsplat'},'resource_usage':{'train_wall_time_s':42.},
                'num_train_views':295,'num_gaussians':1000,
                'appearance_per_stratum':{'all':{'psnr':25.,'ssim':.8,'lpips':.2,'depth_mae':.1}},
                'geometry':{'bins':{name:{'completeness@0.05':.4} for name in ('up','down','side')},
                            'accuracy':{'median':.02}}}
    path=tmp_path/'runs/offline/room__d0__s0/random/reconstructions/common-gsplat/eval.json'
    write_json(path,evaluation)
    bad=tmp_path/'runs/offline/room__dyn__s0/activegs/reconstructions/common-gsplat/eval.json'
    write_json(bad,evaluation)
    return recipe,path


def test_success_unsupported_and_failure_stay_in_denominator(tmp_path):
    recipe,path=fixture(tmp_path)
    summary=write_results(tmp_path,recipe)
    result=json.loads((tmp_path/'results.json').read_text())
    assert summary['denominator']==len(result['rows'])==3
    good,unsupported,failed=result['rows']
    assert good['psnr']==25 and good['accuracy_median']==.02 and good['num_train_views']==295
    assert good['actual_acquisition_wall_s']==300.1 and good['completeness_up_0_05']==.4
    assert unsupported['unsupported_reason']=='GS-only scene' and unsupported['psnr'] is None
    assert failed['failure']=='method failed' and failed['psnr'] is None
    assert summary['eval_files']==[str(path)]
    with (tmp_path/'results.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==3 and rows[2]['psnr']==''
    assert write_results(tmp_path,recipe)==summary


def test_corrupt_eval_is_reported_without_dropping_cell_or_partial_scores(tmp_path):
    recipe,path=fixture(tmp_path);path.write_text('{broken')
    write_results(tmp_path,recipe)
    rows=json.loads((tmp_path/'results.json').read_text())['rows']
    assert len(rows)==3 and 'JSONDecodeError' in rows[0]['eval_error']
    assert rows[0]['psnr'] is None and rows[0]['num_gaussians'] is None


def test_different_existing_results_are_not_overwritten(tmp_path):
    recipe,path=fixture(tmp_path)
    (tmp_path/'results.csv').write_text('previous evidence\n')
    with pytest.raises(ValueError,match='refusing overwrite'):
        write_results(tmp_path,recipe)
    assert (tmp_path/'results.csv').read_text()=='previous evidence\n'
    assert not (tmp_path/'results.json').exists()


def test_direct_campaign_root_matches_historical_rows_in_report_directory(tmp_path):
    legacy = tmp_path / 'legacy'
    recipe, _ = fixture(legacy)
    write_results(legacy, recipe)
    direct = tmp_path / 'direct'
    shutil.copytree(legacy / 'runs', direct)
    report = direct / 'report'
    summary = write_results(direct, recipe, campaign_root=direct, output_dir=report)
    # All cells, including unsupported and failed attempts, retain identical
    # values. Only the explicit input root changes the recorded metric paths.
    expected_json = (legacy / 'results.json').read_text().replace(str(legacy / 'runs'), str(direct))
    expected_csv = (legacy / 'results.csv').read_text().replace(str(legacy / 'runs'), str(direct))
    assert (report / 'results.json').read_text() == expected_json
    assert (report / 'results.csv').read_text() == expected_csv
    assert summary['denominator'] == 3 and summary['available_primary_count'] == 1
    assert summary['results_json'] == str(report / 'results.json')
    assert summary['results_csv'] == str(report / 'results.csv')
    assert not (direct / 'results.json').exists()
    assert not (direct / 'results.csv').exists()
    assert write_results(direct, recipe, campaign_root=direct, output_dir=report) == summary


@pytest.mark.parametrize('conflict', ['results.json', 'results.csv'])
def test_conflicting_report_destination_preserves_existing_evidence(tmp_path, conflict):
    recipe, _ = fixture(tmp_path)
    report = tmp_path / 'report'
    report.mkdir()
    previous = b'previous evidence\n'
    (report / conflict).write_bytes(previous)
    with pytest.raises(ValueError, match='refusing overwrite'):
        write_results(tmp_path, recipe, campaign_root=tmp_path / 'runs', output_dir=report)
    assert (report / conflict).read_bytes() == previous
    assert {path.name for path in report.iterdir()} == {conflict}
    assert not (tmp_path / 'results.json').exists()
    assert not (tmp_path / 'results.csv').exists()


def test_noncomparable_success_never_exposes_existing_scores(tmp_path):
    recipe,path=fixture(tmp_path)
    status=tmp_path/'runs/cells/room__d0__s0__random/status.json'
    value=json.loads(status.read_text());value.update(comparable=False,qualification='failed')
    write_json(status,value)
    write_results(tmp_path,recipe)
    row=json.loads((tmp_path/'results.json').read_text())['rows'][0]
    assert row['psnr'] is None and row['train_wall_time_s'] is None


def test_full_56_roster_keeps_every_unstarted_cell(tmp_path):
    recipe,path=fixture(tmp_path)
    recipe['roster'] += [{'key':f'unrun{i}__d0__s0__random','unsupported_reason':None} for i in range(53)]
    recipe['denominator']=56
    summary=write_results(tmp_path,recipe)
    assert summary['denominator']==56 and summary['acquisition_counts']['not_started']==53
    assert len(json.loads((tmp_path/'results.json').read_text())['rows'])==56


def test_optional_nan_depth_preserves_valid_appearance_and_marks_unavailable(tmp_path):
    recipe,path=fixture(tmp_path)
    evaluation=json.loads(path.read_text())
    evaluation['appearance_per_stratum']['all']['depth_mae']=float('nan')
    path.write_text(json.dumps(evaluation))
    summary=write_results(tmp_path,recipe)
    row=json.loads((tmp_path/'results.json').read_text())['rows'][0]
    assert row['psnr']==25 and row['ssim']==.8
    assert row['depth_mae'] is None and row['unavailable_metrics']=='depth_mae'
    assert row['eval_error'] is None
    assert summary['available_primary_count']==1 and summary['eval_error_count']==0


@pytest.mark.parametrize('invalid', ['broken', float('inf')])
def test_structural_or_typed_corruption_still_invalidates_evaluation(tmp_path, invalid):
    recipe,path=fixture(tmp_path)
    evaluation=json.loads(path.read_text())
    if isinstance(invalid,str):
        evaluation['appearance_per_stratum']['all']['depth_mae']=invalid
    else:
        evaluation['num_gaussians']=invalid
    path.write_text(json.dumps(evaluation))
    summary=write_results(tmp_path,recipe)
    row=json.loads((tmp_path/'results.json').read_text())['rows'][0]
    assert row['psnr'] is None and row['eval_error']
    assert summary['available_primary_count']==0 and summary['eval_error_count']==1


def optional_fixture(tmp_path):
    """Separate maps/sets carry deliberately distinct scores for anti-pooling checks."""
    from activebench.configuration import file_digest
    recipe, cube = fixture(tmp_path)
    recipe.update(regional_evaluation=True, native_final_evaluation='existing_export_eval_only_v1')
    cell = tmp_path/'runs/cells/room__d0__s0__random'
    status_path = cell/'status.json'
    status = json.loads(status_path.read_text())
    status.update(offline_regional_reconstruction='completed',offline_regional_cleanup_qualified=True,
                  native_final_evaluation='completed',native_evaluation_cleanup_qualified=True)
    common = json.loads(cube.read_text())
    regional = cube.parent.with_name('common-gsplat-regional')
    common['appearance_per_stratum']['all']['psnr'] = 26.
    write_json(regional/'eval.json',common)
    write_json(regional/'eval_shared.json',dict(class_psnr=dict(d0=dict(
        severe=dict(psnr=18.,n=3),clean=dict(psnr=31.,n=2)),d3=dict(
        severe=dict(psnr=100.,n=1),clean=dict(psnr=101.,n=1)))))
    evaluations = {}
    for label, name, score in [('cube','native-final-evaluation',29.),('regional','native-final-regional',24.)]:
        target = cell/'episode/reconstructions'/name/'eval.json'
        native = json.loads(cube.read_text());native['config']['backend']='native'
        native['appearance_per_stratum']['all']['psnr']=score
        write_json(target,native)
        evaluations[label]=dict(path=str(target),sha256=file_digest(target),psnr=score)
        if label=='regional':
            shared=target.with_name('eval_shared.json')
            write_json(shared,dict(class_psnr=dict(d0=dict(severe=dict(psnr=16.,n=4),clean=dict(psnr=33.,n=2)))))
            evaluations[label].update(shared_path=str(shared),shared_sha256=file_digest(shared))
    status['native_evaluation_result']=dict(complete=True,additional_training=False,evaluations=evaluations)
    write_json(status_path,status)
    return recipe,cube,regional,status_path,status


def read_optional(tmp_path,recipe):
    summary=write_results(tmp_path,recipe)
    return summary,json.loads((tmp_path/'results.json').read_text())


def test_disabled_optional_flags_preserve_exact_default_output_bytes(tmp_path):
    from activebench.campaign_summary import FIELDS
    recipe,_=fixture(tmp_path)
    old=tmp_path/'old';new=tmp_path/'new'
    write_results(tmp_path,recipe,output_dir=old)
    write_results(tmp_path,dict(recipe,regional_evaluation=False,native_final_evaluation=False),output_dir=new)
    assert (old/'results.json').read_bytes()==(new/'results.json').read_bytes()
    assert (old/'results.csv').read_bytes()==(new/'results.csv').read_bytes()
    with (new/'results.csv').open() as stream:
        assert tuple(next(csv.reader(stream)))==FIELDS


def test_optional_sets_and_backends_remain_separate_with_fifteen_columns(tmp_path):
    from activebench.campaign_summary import FIELDS,REGIONAL_FIELDS,NATIVE_FIELDS
    recipe,_,_,_,_=optional_fixture(tmp_path)
    summary,result=read_optional(tmp_path,recipe);row=result['rows'][0]
    assert len(REGIONAL_FIELDS)+len(NATIVE_FIELDS)==15
    with (tmp_path/'results.csv').open() as stream:
        assert tuple(next(csv.reader(stream)))==FIELDS+REGIONAL_FIELDS+NATIVE_FIELDS
    assert [row[k] for k in ('psnr','regional_psnr','regional_severe_psnr','regional_clean_psnr')]==[25.,26.,18.,31.]
    assert [row[k] for k in ('native_cube_psnr','native_regional_psnr','native_regional_severe_psnr','native_regional_clean_psnr')]==[29.,24.,16.,33.]
    assert row['native_eval_error'] is row['regional_eval_error'] is None
    assert summary['available_primary_count']==summary['available_regional_count']==summary['available_native_cube_count']==1
    assert summary['native_evaluation_counts']==dict(completed=1,not_started=2)
    assert len(summary['native_eval_files'])==2 and len(summary['regional_eval_files'])==1


def test_native_scores_available_when_common_reconstruction_failed(tmp_path):
    recipe,_,_,status_path,status=optional_fixture(tmp_path)
    status.update(offline_reconstruction='failed',offline_failure='common training failed')
    write_json(status_path,status)
    summary,result=read_optional(tmp_path,recipe);row=result['rows'][0]
    assert row['failure']=='common training failed'
    assert row['psnr'] is None and row['regional_psnr'] is None
    assert row['native_cube_psnr']==29 and row['native_regional_severe_psnr']==16
    assert summary['available_primary_count']==0 and summary['available_native_cube_count']==1


def test_bad_native_cube_hash_does_not_invalidate_other_sets(tmp_path):
    recipe,_,_,_,status=optional_fixture(tmp_path)
    Path(status['native_evaluation_result']['evaluations']['cube']['path']).write_text('{}')
    _,result=read_optional(tmp_path,recipe);row=result['rows'][0]
    assert row['native_cube_psnr'] is None and 'hash mismatch' in row['native_eval_error']
    assert row['native_regional_psnr']==24 and row['native_regional_clean_psnr']==33
    assert row['psnr']==25 and row['regional_psnr']==26 and row['eval_error'] is None


def test_bad_native_class_hash_hides_only_classes(tmp_path):
    recipe,_,_,_,status=optional_fixture(tmp_path)
    record=status['native_evaluation_result']['evaluations']['regional']
    Path(record['shared_path']).write_text('{}')
    _,result=read_optional(tmp_path,recipe);row=result['rows'][0]
    assert row['native_regional_severe_psnr'] is row['native_regional_clean_psnr'] is None
    assert row['native_cube_psnr']==29 and row['native_regional_psnr']==24
    assert 'class summary hash mismatch' in row['native_eval_error']
    assert row['regional_severe_psnr']==18 and row['regional_clean_psnr']==31


@pytest.mark.parametrize('mutation',[
    dict(acquisition='failed',failure='native may not rescue acquisition'),
    dict(qualification='failed'),dict(comparable=False),
])
def test_native_cannot_rescue_unqualified_acquisition(tmp_path,mutation):
    recipe,_,_,status_path,status=optional_fixture(tmp_path);status.update(mutation);write_json(status_path,status)
    summary,result=read_optional(tmp_path,recipe);row=result['rows'][0]
    assert row['native_cube_psnr'] is row['native_regional_psnr'] is None
    assert summary['available_native_cube_count']==0
    assert result['denominator']==3


def test_native_nonclosed_process_never_exposes_existing_evaluations(tmp_path):
    recipe,_,_,status_path,status=optional_fixture(tmp_path)
    status['native_evaluation_cleanup_qualified']=False;write_json(status_path,status)
    _,result=read_optional(tmp_path,recipe);row=result['rows'][0]
    assert row['native_cube_psnr'] is None and 'cleanup' in row['native_eval_error']
    assert row['psnr']==25 and row['regional_psnr']==26


def test_class_shortfall_stays_null_and_corrupt_common_classes_do_not_pool(tmp_path):
    recipe,_,regional,_,_=optional_fixture(tmp_path)
    write_json(regional/'eval_shared.json',dict(class_psnr=dict(d0=dict(clean=dict(psnr=31.,n=2)))))
    _,result=read_optional(tmp_path,recipe);row=result['rows'][0]
    assert row['regional_severe_psnr'] is None and row['regional_clean_psnr']==31
    assert row['regional_eval_error'] is None and row['regional_psnr']==26


def test_native_failure_has_separate_status_and_error_fields(tmp_path):
    recipe,_,_,status_path,status=optional_fixture(tmp_path)
    status.update(native_final_evaluation='failed',native_evaluation_failure='native model unavailable')
    write_json(status_path,status)
    summary,result=read_optional(tmp_path,recipe);row=result['rows'][0]
    assert row['native_final_evaluation']=='failed' and row['native_evaluation_failure']=='native model unavailable'
    assert row['native_cube_psnr'] is None
    assert row['psnr']==25 and row['regional_psnr']==26
    assert summary['native_evaluation_counts']['failed']==1


def test_native_receipt_cannot_redirect_to_another_cells_valid_score(tmp_path):
    recipe,_,_,status_path,status=optional_fixture(tmp_path)
    status['native_evaluation_result']['evaluations']['cube']['path']=status['native_evaluation_result']['evaluations']['regional']['path']
    write_json(status_path,status)
    _,result=read_optional(tmp_path,recipe);row=result['rows'][0]
    assert row['native_cube_psnr'] is None and 'canonical output' in row['native_eval_error']
    assert row['native_regional_psnr']==24 and row['psnr']==25
