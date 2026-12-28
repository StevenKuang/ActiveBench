"""Read-only, failure-inclusive campaign dashboard; no model evaluation or hashing."""
from collections import Counter, defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path
from threading import RLock
from urllib.parse import urlencode

from activebench.action_counts import count_actions
from activebench.replay import viewer_replay_sources

_BUILD_LOCK = RLock()


def _def(id, label, unit, group, track='acquisition', direction='descriptive', primary=False, description=''):
    return dict(id=id, label=label, unit=unit, group=group, track=track,
                direction=direction, primary=primary, description=description or label)


DEFS = [
    _def('coverage_observed', 'Observed coverage', '%', 'Coverage', direction='higher', primary=True),
    _def('coverage_well_observed', 'Well-observed coverage', '%', 'Coverage', direction='higher', primary=True,
         description='Reference points with best incidence cosine strictly above 0.5; not repeated-view count.'),
]
for orientation in ('up', 'down', 'side'):
    for measure in ('observed', 'well_observed'):
        DEFS.append(_def('coverage_'+orientation+'_'+measure, orientation.title()+' '+measure.replace('_',' '),
                         '%', 'Directional coverage', direction='higher'))
for track in ('common', 'native'):
    for region in ('cube', 'regional'):
        for metric, unit, direction in [('psnr','dB','higher'),('ssim','unitless','higher'),('lpips','unitless','lower')]:
            DEFS.append(_def(track+'_'+region+'_'+metric, region.title()+' '+metric.upper(), unit,
                             'Appearance', track, direction, metric=='psnr'))
    for label in ('severe','clean'):
        DEFS.append(_def(track+'_'+label+'_psnr', label.title()+' regional PSNR','dB','Appearance',track,'higher',True,
                         'Saved class PSNR, D1-D3 only; missing class remains unavailable.'))
    for orientation in ('overall','up','down','side'):
        DEFS.append(_def(track+'_geometry_'+orientation+'_5cm', orientation.title()+' completeness @5cm',
                         '%','Geometry',track,'higher'))
DEFS += [
    _def('common_num_gaussians','Common reconstructed Gaussians','count','Resources','common'),
    _def('common_train_views','Common training views','count','Resources','common'),
    _def('common_train_wall_s','Common training wall','s','Resources','common'),
    _def('native_num_gaussians','Native final Gaussians','count','Resources','native'),
    _def('dynamic_exposure_gt_05','Dynamic exposure >5% pixels','%','Dynamics'),
    _def('dynamic_exposure_gt_20','Dynamic exposure >20% pixels','%','Dynamics'),
    _def('path_m','Executed path','m','Acquisition',primary=True),
    _def('wall_s','Actual acquisition wall','s','Acquisition',primary=True),
    _def('recorded_frames','Full recorded coverage frames','count','Acquisition'),
    _def('sensor_exposures','Actual sensor exposures','count','Acquisition'),
    _def('dynamic_exposure','Dynamic exposure >10% pixels','%','Dynamics',description='Exposure, not detection or algorithmic consumption.'),
    _def('proposal_tested','Tested action proposals','count','Safety'),
    _def('proposal_refused','Rejected proposals','count','Safety'),
    _def('proposal_static','Static-blocked proposals','count','Safety'),
    _def('proposal_dynamic','Dynamic-blocked proposals','count','Safety'),
    _def('proposal_both','Both static/dynamic proposals','count','Safety'),
    _def('proposal_unknown','Unknown/outside proposals','count','Safety'),
    _def('proposal_operational','Operational refusals','count','Safety'),
    _def('contacts','Executed contact onsets','count','Safety',direction='lower',primary=True),
    _def('truncations','Executed motion truncations','count','Safety',direction='lower'),
    _def('lookahead_stops','Look-ahead stops','count','Safety',direction='descriptive',
         description='Commands braked to rest and ended because the contingency track (committed for the reaction time, '
                     'then braked to rest) predicted a contact (lookahead_stop_v1); unavailable under other collision responses.'),
    _def('lookahead_static_stops','Look-ahead stops: scene geometry','count','Safety',direction='descriptive',
         description='Look-ahead stops predicted against the static proxy, its unknown cells or the outside '
                     '(the counterpart of static refusals; near 0 expected in d0).'),
    _def('lookahead_dynamic_stops','Look-ahead stops: actors','count','Safety',direction='descriptive',
         description='Look-ahead stops predicted against an actor (people and moving objects).'),
    _def('lookahead_static_per_command','Scene-geometry stops per motion command','per command','Safety',direction='descriptive',
         description='Scene-geometry look-ahead stops / started motion commands (trajectory and move_to).'),
    _def('lookahead_dynamic_per_command','Actor stops per motion command','per command','Safety',direction='descriptive',
         description='Actor look-ahead stops / started motion commands (trajectory and move_to).'),
    _def('lookahead_static_per_100m','Scene-geometry stops per 100 m','per 100 m','Safety',direction='descriptive',
         description='Scene-geometry look-ahead stops per 100 m of executed path.'),
    _def('lookahead_dynamic_per_100m','Actor stops per 100 m','per 100 m','Safety',direction='descriptive',
         description='Actor look-ahead stops per 100 m of executed path.'),
    _def('ate_m','Trajectory ATE RMSE','m','Trajectory',direction='lower'),
    _def('rpe_m','Trajectory RPE translation RMSE','m','Trajectory',direction='lower'),
    _def('depth_mae_m','Native fixed-depth MAE','m','Geometry',direction='lower'),
]
for id, label in [('executed','Executed commands'),('completed','Completed commands'),('rejected','Timed rejected commands'),
                  ('trajectory','Started trajectories'),('hover','Started hovers'),('capture','Started captures')]:
    DEFS.append(_def('actions_'+id,label,'count','Actions',primary=id in ('executed','completed'),
                     description='Actual runtime-event evidence within the original budget; not decisions/proposals.'))


def _number(value):
    return type(value) in (int,float) and math.isfinite(value)


def _metric(value=None, status='completed', reason=None, scale=1):
    out=dict(value=float(value)*scale if _number(value) and status=='completed' else None,
             status=status if _number(value) or status!='completed' else 'unavailable')
    if reason: out['reason']=str(reason)
    return out


def _read(path):
    return json.loads(Path(path).read_text())


def _stamp(path):
    try:
        s=Path(path).stat();return (str(Path(path).absolute()),s.st_mtime_ns,s.st_size)
    except OSError:return (str(Path(path).absolute()),None,None)


def _seed(value):
    return 's'+str(int(str(value).removeprefix('s')))


def _identity(row):
    return str(row['scene']),str(row.get('condition',row.get('difficulty'))).lower(),_seed(row['seed']),str(row['method'])


@lru_cache(maxsize=8)
def _report(stamp):
    """Cache compact scalar rows only; discard original collision ledgers."""
    if stamp[1] is None:return {},{},'report_missing'
    try:
        data=_read(stamp[0]);rows={};scene_domains=defaultdict(set)
        for raw in data['rows']:
            identity=_identity(raw)
            if identity in rows:raise ValueError('duplicate_report_identity')
            row={k:v for k,v in raw.items() if not isinstance(v,(dict,list))}
            for field in ('failure', 'unsupported_reason', 'block_reason'):
                if isinstance(raw.get(field), dict):
                    row[field] = str(raw[field].get('message') or json.dumps(raw[field], sort_keys=True))
            b=raw.get('benchmark_metrics') or {};cov=b.get('coverage') or {}
            row['_coverage']={k:cov.get(k) for k in ('status','num_frames','bins')}
            stats=((b.get('collisions') or {}).get('execution_contacts') or {}).get('statistics')
            row['_execution_statistics']=stats
            row['_scope']=b.get('acquisition_scope')
            row['_depth_status']=(b.get('depth') or {}).get('status',raw.get('geometry_depth_status'))
            row['_trajectory_status']=(b.get('trajectory') or {}).get('status',raw.get('trajectory_status'))
            kind=raw.get('coverage_reference_type')
            domain={'mesh_rendered_surface':'mesh','gs_rendered_surrogate':'gs_surrogate'}.get(kind)
            if domain:scene_domains[identity[0]].add(domain)
            rows[identity]=row
        domains={s:next(iter(v)) if len(v)==1 else 'unknown' for s,v in scene_domains.items()}
        return rows,domains,None
    except (OSError,ValueError,KeyError,TypeError) as e:return {},{},'invalid_report: '+str(e)


@lru_cache(maxsize=512)
def _eval(stamp):
    if stamp[1] is None:return {}
    try:
        data=_read(stamp[0])
        if data.get('failure'):return {}
        a=(data.get('appearance_per_stratum') or {}).get('all') or {};g=data.get('geometry') or {}
        return dict(model_path=(data.get('scored_artifact') or {}).get('path'),num_gaussians=data.get('num_gaussians'),
                    appearance={k:a.get(k) for k in ('psnr','ssim','lpips')},
                    overall=g.get('completeness@0.05'),
                    bins={k:(g.get('bins',{}).get(k) or {}).get('completeness@0.05') for k in ('up','down','side')})
    except (OSError,ValueError,TypeError,AttributeError):return {}


@lru_cache(maxsize=256)
def _actions(manifest_stamp, events_stamp):
    if manifest_stamp[1] is None:return dict(status='unavailable',reason='manifest_missing')
    try:return count_actions(Path(manifest_stamp[0]).parent)
    except (OSError,ValueError,TypeError,KeyError) as e:return dict(status='unavailable',reason=str(e))


def _values(raw, actions, track):
    metrics={}
    def put(id,value,status='completed',scale=1,reason=None):metrics[id]=_metric(value,status,reason,scale)
    cov=raw.get('_coverage') or {};cs=raw.get('coverage_status','unavailable')
    for suffix,key in [('observed','coverage_observed_frac'),('well_observed','coverage_well_observed_frac')]:
        put('coverage_'+suffix,raw.get(key),cs,100)
    for orientation in ('up','down','side'):
        b=(cov.get('bins') or {}).get(orientation) or {}
        for suffix in ('observed','well_observed'):put('coverage_'+orientation+'_'+suffix,b.get(suffix+'_frac'),cs,100)
    for id,key in [('path_m','path_length_m'),('wall_s','actual_acquisition_wall_s'),('sensor_exposures','dynamic_frame_count')]:put(id,raw.get(key))
    put('recorded_frames',cov.get('num_frames'),cs)
    put('dynamic_exposure',raw.get('dynamic_frame_fraction_gt_10'),raw.get('dynamic_view_status','unavailable'),100)
    for threshold in ('05','20'):put('dynamic_exposure_gt_'+threshold,raw.get('dynamic_frame_fraction_gt_'+threshold),raw.get('dynamic_view_status','unavailable'),100)
    for id,key in [('tested','tested'),('refused','rejected'),('static','static'),('dynamic','dynamic'),('both','both'),('unknown','unknown'),('operational','operational_refusal')]:
        put('proposal_'+id,raw.get('collision_'+key+'_actions'),raw.get('collision_proposals_status','unavailable'))
    stats=raw.get('_execution_statistics')
    contacts=stats.get('contact_onsets_by_kind') if isinstance(stats,dict) else None
    put('contacts',sum(contacts.values()) if isinstance(contacts,dict) and all(_number(v) for v in contacts.values()) else None)
    put('truncations',stats.get('truncated_commands') if isinstance(stats,dict) else None)
    look=stats.get('lookahead') if isinstance(stats,dict) else None
    look_status='completed' if isinstance(look,dict) else 'unavailable'
    look_reason=None if isinstance(look,dict) else 'not_lookahead_stop_v1'
    put('lookahead_stops',look.get('stops') if isinstance(look,dict) else None,look_status,reason=look_reason)
    # stops_by_kind: 'static' (occupied proxy cells), 'unknown' (unknown cells / outside the proxy), 'dynamic' (actors)
    kinds=look.get('stops_by_kind') if isinstance(look,dict) else None
    by_kind=None
    if isinstance(kinds,dict) and all(_number(v) for v in kinds.values()):
        by_kind=dict(static=sum(v for k,v in kinds.items() if k!='dynamic'),dynamic=kinds.get('dynamic',0))
    started=[actions.get(k) for k in ('trajectory_started','move_to_started')]
    motion=sum(v for v in started if _number(v)) if _number(started[0]) else None
    path=raw.get('path_length_m')
    for kind in ('static','dynamic'):
        n=by_kind[kind] if by_kind is not None else None
        put('lookahead_'+kind+'_stops',n,look_status,reason=look_reason)
        put('lookahead_'+kind+'_per_command',n/motion if n is not None and _number(motion) and motion>0 else None,
            look_status,reason=look_reason or (None if _number(motion) and motion>0 else 'no_started_motion_command'))
        put('lookahead_'+kind+'_per_100m',100*n/path if n is not None and _number(path) and path>0 else None,
            look_status,reason=look_reason or (None if _number(path) and path>0 else 'no_executed_path'))
    put('ate_m',raw.get('trajectory_ate_rmse_m'),raw.get('_trajectory_status') or 'unavailable')
    put('rpe_m',raw.get('trajectory_rpe_translation_rmse_m'),raw.get('_trajectory_status') or 'unavailable')
    put('depth_mae_m',raw.get('native_depth_mae_fixed'),raw.get('_depth_status') or 'unavailable')
    for id,key in [('executed','executed_total'),('completed','completed'),('rejected','rejected'),('trajectory','trajectory_started'),('hover','hover_started'),('capture','capture_started')]:
        put('actions_'+id,actions.get(key),actions.get('status','unavailable'),reason=actions.get('reason') or (actions.get('execution_evidence_status') if id=='executed' and actions.get(key) is None else None))
    native=track=='native';quality_status=raw.get('native_final_evaluation') if native else raw.get('offline_reconstruction')
    na=quality_status=='not_applicable';qs='not_applicable' if na else 'completed' if quality_status=='completed' else 'unavailable'
    for region,pathkey in [('cube','native_cube_eval_path' if native else 'eval_path'),('regional','native_regional_eval_path' if native else 'regional_eval_path')]:
        path=raw.get(pathkey);data=_eval(_stamp(path)) if path and qs=='completed' else {}
        for metric in ('psnr','ssim','lpips'):
            flat=('native_cube_psnr' if native else 'psnr') if region=='cube' and metric=='psnr' else ('native_regional_psnr' if native else 'regional_psnr') if region=='regional' and metric=='psnr' else metric if not native and region=='cube' else None
            value=raw.get(flat) if flat else None
            if not _number(value):value=(data.get('appearance') or {}).get(metric)
            put(track+'_'+region+'_'+metric,value,qs)
        if region=='cube':
            if native:put('native_num_gaussians',data.get('num_gaussians'),qs)
            else:
                for id,key in [('common_num_gaussians','num_gaussians'),('common_train_views','num_train_views'),('common_train_wall_s','train_wall_time_s')]:put(id,raw.get(key),qs)
            for orientation in ('overall','up','down','side'):
                value=data.get('overall') if orientation=='overall' else (data.get('bins') or {}).get(orientation)
                if not native and orientation!='overall' and not _number(value):value=raw.get('completeness_'+orientation+'_0_05')
                put(track+'_geometry_'+orientation+'_5cm',value,qs,100)
    for label in ('severe','clean'):
        status='not_applicable' if raw.get('condition',raw.get('difficulty'))=='d0' or na else qs
        key=('native_' if native else '')+'regional_'+label+'_psnr'
        put(track+'_'+label+'_psnr',raw.get(key),status)
    return metrics


def _aggregate(rows, defs):
    out=[]
    for method in sorted({r['method'] for r in rows}):
        group=[r for r in rows if r['method']==method];counts=Counter(r['status'] for r in group)
        item=dict(method=method,expected_runs=len(group),completed_runs=counts['completed'],failed_runs=counts['failed'],
                  unsupported_runs=counts['unsupported'],pending_runs=counts['pending'],metrics={})
        for definition in defs:
            id=definition['id'];per_scene=defaultdict(list);n=na=0;scenes=set()
            for row in group:
                metric=row['metrics'][id];scenes.add(row['scene'])
                if metric['status']=='not_applicable':na+=1
                elif row['aggregate_eligible'] and metric['status']=='completed' and _number(metric['value']):
                    per_scene[row['scene']].append(metric['value']);n+=1
            means=[sum(v)/len(v) for v in per_scene.values()]
            state='not_applicable' if na==len(group) else 'unavailable' if not n else 'complete' if n+na==len(group) else 'partial'
            item['metrics'][id]=dict(value=sum(means)/len(means) if means else None,n=n,expected=len(group),not_applicable=na,
                                    scene_n=len(means),scene_expected=len(scenes),status=state)
        out.append(item)
    return out


def _build_campaign_metrics(rounds, query=None):
    """Build dashboard JSON for LiveRound mapping, with explicit selected roster."""
    query=query or {};first=next(iter(rounds),None)
    selection={k:str(query.get(k,default)) for k,default in [('round',first or 'all'),('domain','all'),('scene','all'),('difficulty','all'),('seed','all'),('track','common')]}
    if selection['track'] not in ('common','native'):raise ValueError('Unknown metrics track')
    if selection['seed']!='all':selection['seed']=_seed(selection['seed'])
    if selection['round']!='all' and selection['round'] not in rounds:raise ValueError('Unknown metrics round')
    all_rows=[];notices=set()
    for round_id,live in rounds.items():
        if selection['round'] not in ('all',round_id):continue
        index=live.index
        for scene in index.scenes():
            for difficulty in index.difficulties(scene):
                for seed in index.seeds(scene,difficulty):
                    for method in index.methods(scene,difficulty,seed):
                        episode=Path(index.episode_dir(scene,difficulty,seed,method))
                        report=episode.parents[2]/'report/results.json'
                        table,domains,error=_report(_stamp(report));identity=(str(scene),str(difficulty).lower(),_seed(seed),str(method))
                        raw=table.get(identity) or {};missing=error or ('report_cell_missing' if not raw else None)
                        fallback={}
                        if missing:
                            try:fallback=viewer_replay_sources(episode).status or {}
                            except (OSError,ValueError,KeyError,TypeError):pass
                        operational=raw if not missing else fallback
                        acquisition=operational.get('acquisition','pending')
                        status='unsupported' if acquisition.startswith('unsupported') else acquisition if acquisition in ('completed','failed') else 'pending'
                        qualified=status=='completed' and operational.get('comparable') is True and operational.get('qualification')=='qualified'
                        domain=domains.get(str(scene),'unknown')
                        actions=_actions(_stamp(episode/'manifest.json'),_stamp(episode/'runtime-events.jsonl')) if not missing and status!='unsupported' else dict(status='unavailable',reason=missing or 'unsupported_not_started')
                        budget=actions.get('budget_s');wall=raw.get('actual_acquisition_wall_s')
                        full_budget=(_number(budget) and budget>0 and _number(wall) and wall>=budget)
                        if not _number(budget):full_budget=raw.get('_scope')=='qualified' and _number(wall) and wall>0
                        eligible=not missing and qualified and raw.get('_scope') in (None,'qualified') and full_budget
                        reason=operational.get('failure') or operational.get('unsupported_reason') or operational.get('block_reason') or missing
                        if isinstance(reason, dict):
                            reason = str(reason.get('message') or json.dumps(reason, sort_keys=True))
                        elif reason is not None:
                            reason = str(reason)
                        view_query=dict(round=round_id,scene=scene,a_difficulty=difficulty,a_method=method,a_seed=_seed(seed))
                        view_url='';view_label='Unavailable'
                        if status!='unsupported' and (episode/'manifest.json').is_file():
                            reconstruction=None
                            if not missing and qualified:
                                native=selection['track']=='native' and raw.get('native_final_evaluation')=='completed'
                                eval_path=raw.get('native_cube_eval_path' if native else 'eval_path')
                                data=_eval(_stamp(eval_path)) if eval_path else {}
                                model=data.get('model_path')
                                candidate=(Path(model) if Path(model).is_absolute() else episode/model) if model else Path(eval_path).parent/'gaussians.npz' if eval_path else None
                                # The viewer names a common model by its reconstruction directory
                                # (reconstructions/common-BACKEND/, beside the scored eval.json).
                                if candidate and candidate.is_file():reconstruction='native-final-evaluation' if native else Path(eval_path).parent.name
                            if reconstruction:
                                view_query['a_reconstruction']=reconstruction
                                view_label='Open native' if native else 'Open common (native unavailable)' if selection['track']=='native' else 'Open common'
                            elif status=='failed':
                                view_query['a_reconstruction']='';view_label='Open partial replay'
                            else:view_label='Open available replay/model'
                            view_url='/view?'+urlencode(view_query)
                        if missing:notices.add(missing+': '+str(report))
                        row=dict(key=episode.parent.name,round=round_id,scene=str(scene),difficulty=str(difficulty),seed=_seed(seed),method=str(method),domain=domain,status=status,reason=reason,aggregate_eligible=eligible,
                                 metrics=_values(raw,actions,selection['track']),actions=actions,qualification=operational.get('qualification'),comparable=operational.get('comparable'),
                                 view_url=view_url,view_label=view_label)
                        if missing:row['metrics']={k:dict(value=None,status='unavailable',reason=missing) for k in row['metrics']}
                        all_rows.append(row)
    options=dict(rounds=[dict(value=k,label=v.label) for k,v in rounds.items()],
                 domains=[dict(value='all',label='All domains (descriptive)'),dict(value='mesh',label='Mesh reference'),dict(value='gs_surrogate',label='GS surrogate'),dict(value='unknown',label='Unknown')],
                 scenes=[dict(value='all',label='All scenes')]+[dict(value=s,label=s) for s in sorted({r['scene'] for r in all_rows})],
                 difficulties=[dict(value='all',label='All conditions')]+[dict(value=s,label=s.upper()) for s in sorted({r['difficulty'] for r in all_rows})],
                 seeds=[dict(value='all',label='All seeds')]+[dict(value=s,label=s) for s in sorted({r['seed'] for r in all_rows})],
                 tracks=[dict(value='common',label='Common backend'),dict(value='native',label='Native final')])
    options['rounds']=[dict(value='all',label='All rounds')]+options['rounds']
    for key,option in [('domain','domains'),('scene','scenes'),('difficulty','difficulties'),('seed','seeds')]:
        if selection[key] not in {v['value'] for v in options[option]}:raise ValueError('Unknown metrics '+key)
    rows=[r for r in all_rows if all(selection[k]=='all' or selection[k]==r[k] for k in ('domain','scene','difficulty','seed'))]
    defs=[d.copy() for d in DEFS if d['track'] in ('acquisition',selection['track'])]
    for r in rows:r['metrics']={d['id']:r['metrics'][d['id']] for d in defs}
    counts=Counter(r['status'] for r in rows);mixed=len({r['domain'] for r in rows}-{'unknown'})>1
    notices.update(['Scene-equal descriptive macro; no composite score or official cross-domain ranking.',
                    'Failed/partial acquisitions remain visible but do not enter qualified complete-budget averages.',
                    'Native/common models, recorded frames, sensor exposures, decisions and executed commands are distinct populations.',
                    'Severe/clean SSIM and LPIPS were not saved; no values are inferred.'])
    if mixed:notices.add('Mixed mesh/GS-surrogate values are descriptive only; select a domain for comparable interpretation.')
    return dict(schema='activebench_campaign_metrics_v1',selection=selection,options=options,metric_defs=defs,rows=rows,
                summary=dict(total_runs=len(rows),completed=counts['completed'],failed=counts['failed'],unsupported=counts['unsupported'],pending=counts['pending'],scene_count=len({r['scene'] for r in rows}),method_count=len({r['method'] for r in rows})),
                overview=dict(aggregation='scene_equal_macro',mixed_domains=mixed,methods=_aggregate(rows,defs)),
                scenes=[dict(scene=s,domain=next(r['domain'] for r in rows if r['scene']==s),methods=_aggregate([r for r in rows if r['scene']==s],defs)) for s in sorted({r['scene'] for r in rows})],notices=sorted(notices))


def build_campaign_metrics(rounds, query=None):
    """Return JSON-ready metrics; serialize cold loads to avoid duplicate log reads."""
    with _BUILD_LOCK:
        return _build_campaign_metrics(rounds, query)
