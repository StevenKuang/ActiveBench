"""Public link-backed, nonresumable delivery of assembled campaign reports."""
from collections import Counter
import copy
import json
from pathlib import Path

from activebench.campaign_output import SCHEMA, manifest_for, initialize_output, validate_manifest
from activebench.configuration import digest


def _read(path):
    return json.loads(Path(path).read_text())


def inspect_assembled_campaign(results_json):
    """Resolve exact selected cells without writing, hashing payloads or scoring."""
    source=Path(results_json).absolute();result=_read(source);rows=result['rows']
    if (result.get('schema') not in ('activebench_campaign_results_v1','activebench_assembled_selected_cohort_v1')
            or type(result.get('denominator'))is not int or len(rows)!=result['denominator']):
        raise ValueError('Invalid assembled public denominator/schema')
    cells=[];index=[];links=[];groups={};plans={};keys=set()
    for row in rows:
        key='__'.join((row['scene'],row['condition'],'s'+str(row['seed']),row['method']))
        if key in keys:raise ValueError('Duplicate logical cell '+key)
        keys.add(key)
        campaign=Path(row['assembly_source_campaign']).absolute()
        report=Path(row['assembly_source_report']).absolute()
        if report.parent.parent!=campaign.parent:raise ValueError('Source report/campaign disagree')
        if campaign not in plans:plans[campaign]=_read(campaign)
        matches=[c for c in plans[campaign]['cells']if c['key']==key]
        if len(matches)!=1:raise ValueError('Missing/ambiguous source cell '+key)
        original=matches[0];cfg=original['config'];group=cfg['campaign']
        cell=dict(key=original['key'],scene_cell=original['scene_cell'],alias=original['alias'],
            config=dict(campaign=copy.deepcopy(cfg['campaign']),seed=cfg['seed']),
            original_cell_identity=original.get('identity'),source_campaign=str(campaign))
        if (group['scene'],group['difficulty'],cfg['seed'],cell['alias'])!=(row['scene'],row['condition'],row['seed'],row['method']):
            raise ValueError('Source cell identity mismatch '+key)
        physical=campaign.parent/'cells'/key
        if not(physical/'status.json').is_file():raise ValueError('Missing source status '+key)
        actual=_read(physical/'status.json')
        for field in ('acquisition','qualification','comparable','failure','unsupported_reason'):
            if field in row and row[field]!=actual.get(field):
                raise ValueError('Selected row differs from actual status '+key+'/'+field)
        if not report.is_file():raise ValueError('Missing source report')
        offline=campaign.parent/'offline'/cell['scene_cell']/cell['alias']
        links.append(('cells/'+key,physical));cells.append(cell)
        if offline.is_dir():links.append(('offline/'+cell['scene_cell']+'/'+cell['alias'],offline))
        record=dict(key=key,original_cell_identity=original.get('identity'),original_source_config=original.get('source_config'),physical_cell=str(physical),physical_status=str(physical/'status.json'),
            physical_offline=str(offline)if offline.is_dir()else None,source_campaign=str(campaign),source_report=str(report),
            acquisition=row['acquisition'],qualification=row.get('qualification'),comparable=row.get('comparable'),
            failure=row.get('failure'),unsupported_reason=row.get('unsupported_reason'),native_status=row.get('native_final_evaluation'))
        for field in ('eval_path','regional_eval_path','regional_shared_path','native_cube_eval_path','native_regional_eval_path'):
            path=row.get(field);exists=bool(path and Path(path).is_file())
            applicable=(row.get('qualification')=='qualified' and
                (not field.startswith('native')or row.get('native_final_evaluation')=='completed'))
            # Only fields declared by this report are required; older schemas may omit an evaluation track.
            if field in row and applicable and not exists:raise ValueError('Missing applicable artifact '+key+'/'+field)
            record[field]=dict(path=path,applicable=applicable if field in row else None,exists=exists)
        label=row.get('assembly_selection_group',str(campaign));identity=str(campaign)
        if identity not in groups:
            name='source-%02d'%len(groups)
            groups[identity]=dict(name=name,selection_groups=[],campaign=str(campaign),report=str(report),count=0)
            links.append(('sources/'+name,campaign.parent))
            for field,kind in [('assembly_uniform_assets_dir','uniform'),('assembly_regional_assets_dir','regional')]:
                if row.get(field):links.append(('assets/'+name+'/'+kind,Path(row[field]).absolute()));groups[identity][kind]=row[field]
        g=groups[identity];g['count']+=1
        if label not in g['selection_groups']:g['selection_groups'].append(label)
        index.append(record)
    for _,target in links:
        if not target.exists():raise ValueError('Missing backing link '+str(target))
    plan=dict(schema='activebench_realtime_campaign_v1',catalog_only=True,output_layout=SCHEMA,
        denominator=len(cells),track='assembled_delivery',cells=cells,
        identity=digest(dict(source_results=str(source),keys=[c['key']for c in cells],source_groups=groups)),
        source_results=str(source),selection_rule=result.get('selection_rule'),source_reports=result.get('source_reports',[]))
    return dict(result=result,plan=plan,cells=index,groups=list(groups.values()),links=links,
        counts=dict(Counter(r['acquisition']for r in rows)))


def publish_assembled_campaign(results_json, output_root, report_markdown=None, metadata_paths=None):
    """Publish fresh layout or supplement exact existing summary files; never overwrite.

    metadata_paths is an optional {report-relative-name: existing-path} mapping.
    All source report bytes/scores and original failure/NA semantics are retained.
    """
    source=Path(results_json).absolute();root=Path(output_root).absolute();data=inspect_assembled_campaign(source)
    if root.is_symlink():raise ValueError('Catalog root cannot redirect writes')
    links=list(data['links'])+[('report/results.json',source)]
    csv=source.with_suffix('.csv')
    if csv.is_file():links.append(('report/results.csv',csv))
    for name in ('selection-receipt.json','attempt-ledger.json','targets-v2','complete-comparators-v1'):
        if(source.parent/name).exists():links.append(('report/'+name,source.parent/name))
    if report_markdown is not None:links.append(('report/results.md',Path(report_markdown).absolute()))
    for name,path in (metadata_paths or {}).items():
        relative=Path(name)
        if relative.is_absolute()or '..'in relative.parts:raise ValueError('Metadata name escapes report')
        links.append(('report/'+str(relative),Path(path).absolute()))
    # Preserve complete old-attempt roots through the existing ledger, without interpreting scores.
    ledger=source.parent/'attempt-ledger.json'
    if ledger.is_file():
        for name in ('original_report','continuation_report','fine_proxy_report'):
            path=_read(ledger).get(name)
            if path:links.append(('history/'+name,Path(path).absolute().parent.parent))
    def encoded(value):return (json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    files={'campaign.json':encoded(data['plan']),'manifest.json':encoded(manifest_for(data['plan'])),
        'index.json':encoded(dict(schema='activebench_assembled_catalog_index_v1',catalog_only=True,denominator=len(data['cells']),cells=data['cells'],source_groups=data['groups'],acquisition_counts=data['counts'])),
        'sources.json':encoded(dict(source_results=str(source),groups=data['groups'],original_attempt_ledger=str(ledger)if ledger.exists()else None)),
        }
    if report_markdown is None:
        files['report/results.md']=('# Campaign results\n\nFrozen denominator: '+str(len(data['cells']))+'.\n\n'+ '\n'.join('- '+str(k)+': '+str(v)for k,v in data['counts'].items())+'\n\nOriginal scores and missing/NA states are in [results.json](results.json).\n').encode()
    for name in ('cells','offline','report','viewer','assets','sources','history'):
        p=root/name
        if p.is_symlink()or(p.exists()and not p.is_dir()):raise ValueError('Layout directory conflict '+str(p))
    for name,payload in files.items():
        p=root/name
        if p.is_symlink()or(p.exists()and p.read_bytes()!=payload):raise ValueError('Conflicting existing metadata '+str(p))
    seen={}
    for name,target in links:
        if name in seen and seen[name]!=target:raise ValueError('Conflicting link specification '+name)
        seen[name]=target;p=root/name
        if not p.parent.resolve().is_relative_to(root.resolve()):raise ValueError('Link parent escapes catalog '+str(p))
        if not target.exists():raise ValueError('Missing linked artifact '+str(target))
        if p.is_symlink():
            if p.resolve()!=target.resolve():raise ValueError('Existing link target differs '+str(p))
        elif p.exists():
            if not(p.is_file()and target.is_file()and p.read_bytes()==target.read_bytes()):raise ValueError('Existing artifact differs '+str(p))
    status_exists=(root/'status.json').exists()
    if status_exists:
        status=_read(root/'status.json')
        if (status.get('schema')!='activebench_campaign_progress_v1'
                or status.get('campaign_identity')!=data['plan']['identity']
                or status.get('denominator')!=len(data['cells'])
                or status.get('acquisition_counts')!=data['counts']):
            raise ValueError('Conflicting existing campaign status')
    root.mkdir(parents=True,exist_ok=True)
    for name in ('cells','offline','report','viewer','assets','sources','history'):(root/name).mkdir(exist_ok=True)
    for name,payload in files.items():
        p=root/name;p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():
            with p.open('xb')as stream:stream.write(payload)
    for name,target in seen.items():
        p=root/name;p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists()and not p.is_symlink():p.symlink_to(str(target),target_is_directory=target.is_dir())
    initialize_output(data['plan'],root);validate_manifest(root)
    return dict(output_root=str(root),denominator=len(data['cells']),acquisition_counts=data['counts'],catalog_only=True)
