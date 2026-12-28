"""Separate collision geometry reporting without changing historical result bytes."""
import csv
import json
from activebench.campaign_summary import FIELDS, write_results
from activebench.configuration import write_json


def recipe_fixture(root):
    cells=[('meshscene','completed'),('gsscene','failed'),('gsscene','unsupported_not_started'),('unknownscene','not_started')]
    roster=[]
    for i,(scene,status) in enumerate(cells):
        key=f'{scene}__d0__s0__method{i}'
        roster.append({'key':key,'unsupported_reason':'unsupported GS input' if i==2 else None})
        if status!='not_started':
            write_json(root/'runs/cells'/key/'status.json',{'acquisition':status,'comparable':False})
    return {'denominator':4,'offline_backend':'gsplat','identity':'frozen','roster':roster,
            'collision_static_scene_identities':{
                'meshscene':{'report_group':'mesh','geometry_model':'static_triangle_mesh_v1'},
                'gsscene':{'report_group':'gs_surrogate','geometry_model':'clean_multiview_proxy_v1'}}}


def test_new_collision_protocol_groups_denominator_and_keeps_unknown_explicit(tmp_path):
    recipe=recipe_fixture(tmp_path);recipe['collision_protocol']='static_prefix_v1'
    summary=write_results(tmp_path,recipe)
    result=json.loads((tmp_path/'results.json').read_text())
    groups=result['collision_geometry_groups']
    assert groups['mesh']['denominator']==1 and groups['mesh']['completed']==1
    assert groups['gs_surrogate']['denominator']==2
    assert groups['gs_surrogate']['failed']==1 and groups['gs_surrogate']['unsupported']==1
    assert groups['unclassified']['denominator']==1
    assert sum(group['denominator'] for group in groups.values())==4
    assert result['rows'][1]['collision_geometry_model']=='clean_multiview_proxy_v1'
    assert result['rows'][3]['collision_geometry_group']=='unclassified'
    assert result['rows'][3]['collision_geometry_model']=='unclassified'
    assert summary['collision_geometry_groups']==groups
    with (tmp_path/'results.csv').open() as stream:
        reader=csv.DictReader(stream);rows=list(reader)
        assert reader.fieldnames==list(FIELDS)+['collision_geometry_group','collision_geometry_model']
    assert rows[1]['psnr']==''
    assert all('mean' not in key and 'ranking' not in key for group in groups.values() for key in group)


def test_legacy_recipe_keeps_identical_bytes_and_default_fields(tmp_path):
    recipe=recipe_fixture(tmp_path)
    first=write_results(tmp_path,recipe)
    original={name:(tmp_path/name).read_bytes() for name in ('results.json','results.csv')}
    # Metadata alone must not opt old recipes into the new protocol.
    recipe['collision_static_scene_identities']['meshscene']['geometry_model']='changed unused metadata'
    recipe['collision_protocol']=None
    assert write_results(tmp_path,recipe)==first
    assert all((tmp_path/name).read_bytes()==content for name,content in original.items())
    assert 'collision_geometry_groups' not in first
    with (tmp_path/'results.csv').open() as stream:
        assert next(csv.reader(stream))==list(FIELDS)
    assert all('collision_geometry_group' not in row for row in json.loads(original['results.json'])['rows'])


def test_gs_filename_cannot_infer_missing_geometry_metadata(tmp_path):
    recipe=recipe_fixture(tmp_path);recipe['collision_protocol']='static_prefix_v1'
    recipe['collision_static_scene_identities']={}
    summary=write_results(tmp_path,recipe)
    assert set(summary['collision_geometry_groups'])=={'unclassified'}
    assert summary['collision_geometry_groups']['unclassified']['denominator']==4
