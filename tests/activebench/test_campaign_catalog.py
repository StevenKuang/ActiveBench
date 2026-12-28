"""Public assembled catalog across sources; terminal failure/NA never dropped."""
import json
from pathlib import Path
import pytest
from activebench.campaign_catalog import publish_assembled_campaign
from activebench.campaign_output import validate_manifest,load_resume
from activebench.replay import RunIndex

def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v))

def fixture(tmp_path):
 rows=[]
 for i,(acq,qual)in enumerate([('completed','qualified'),('failed','failed'),('unsupported_not_started',None)]):
  root=tmp_path/('a'if i<2 else'b');scene='scene';condition='d'+str(i);key=f'{scene}__{condition}__s0__method';campaign=root/'campaign.json';report=root/'report/results.json'
  cell=dict(key=key,scene_cell=f'{scene}__{condition}__s0',alias='method',identity='original-source-identity-'+str(i),identity_data={'source':{'frozen_source.py':'a'*64},'large_frozen_closure':'x'*10000},command=['original','worker'],config=dict(campaign=dict(scene=scene,difficulty=condition),seed=0))
  plan=json.loads(campaign.read_text())if campaign.exists()else dict(cells=[]);plan['cells'].append(cell);write(campaign,plan);write(report,dict(rows=[]))
  write(root/'cells'/key/'status.json',dict(acquisition=acq,qualification=qual,comparable=qual=='qualified',failure='actual error'if acq=='failed'else None,offline_reconstruction='completed'if qual else'not_started'))
  rows.append(dict(scene=scene,condition=condition,seed=0,method='method',acquisition=acq,qualification=qual,comparable=qual=='qualified',failure='actual error'if acq=='failed'else None,native_final_evaluation='not_applicable',native_cube_eval_path=str(root/'nonapplicable/eval.json'),assembly_source_campaign=str(campaign),assembly_source_report=str(report)))
 source=tmp_path/'selected/results.json';write(source,dict(schema='activebench_campaign_results_v1',denominator=3,rows=rows));return source

def test_cross_source_failure_NA_viewer_and_exact_reuse(tmp_path):
 source=fixture(tmp_path);out=tmp_path/'delivered';publish_assembled_campaign(source,out)
 assert len(validate_manifest(out)['cells'])==3
 index=json.loads((out/'index.json').read_text());assert index['acquisition_counts']=={'completed':1,'failed':1,'unsupported_not_started':1}
 assert all(c['native_cube_eval_path']['applicable']is False for c in index['cells'])
 assert (out/'report/results.json').is_symlink()and(out/'cells/scene__d1__s0__method').is_symlink()
 assert len(RunIndex.scan([out]).runs['scene'])==3
 with pytest.raises(ValueError,match='catalog'):load_resume(out)
 before=(out/'campaign.json').read_bytes();publish_assembled_campaign(source,out);assert(out/'campaign.json').read_bytes()==before

def test_same_root_and_conflict_not_overwritten(tmp_path):
 source=fixture(tmp_path);publish_assembled_campaign(source,source.parent)
 (source.parent/'README.md').write_text('unique user work')
 publish_assembled_campaign(source,source.parent)
 assert(source.parent/'README.md').read_text()=='unique user work'
 (source.parent/'index.json').write_text('conflicting index')
 with pytest.raises(ValueError,match='Conflicting'):publish_assembled_campaign(source,source.parent)
 assert(source.parent/'index.json').read_text()=='conflicting index'

def test_wrong_source_identity_fails_before_output(tmp_path):
 source=fixture(tmp_path);d=json.loads(source.read_text());d['rows'][0]['scene']='different';write(source,d);out=tmp_path/'out'
 with pytest.raises(ValueError,match='source cell'):publish_assembled_campaign(source,out)
 assert not out.exists()


def test_actual_status_mismatch_refused_before_output(tmp_path):
 source=fixture(tmp_path);row=json.loads(source.read_text())['rows'][0];campaign=Path(row['assembly_source_campaign']).parent
 status=campaign/'cells/scene__d0__s0__method/status.json';d=json.loads(status.read_text());d['qualification']='failed';write(status,d)
 out=tmp_path/'badstatus'
 with pytest.raises(ValueError,match='actual status'):publish_assembled_campaign(source,out)
 assert not out.exists()


def test_catalog_projection_keeps_original_identity_without_frozen_closure(tmp_path):
 source=fixture(tmp_path);out=tmp_path/'compact';publish_assembled_campaign(source,out)
 plan=json.loads((out/'campaign.json').read_text());cell=plan['cells'][0]
 assert 'identity_data'not in cell and 'command'not in cell
 assert cell['original_cell_identity']=='original-source-identity-0'
 original=json.loads(Path(cell['source_campaign']).read_text())['cells'][0]
 assert original['identity_data']['source']['frozen_source.py']=='a'*64
 assert (out/'cells'/cell['key']).resolve()==Path(cell['source_campaign']).parent/'cells'/cell['key']
 assert len((out/'campaign.json').read_bytes())<10000
