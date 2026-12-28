"""Read-only action execution counts from actual runtime events, not decisions."""
import json
import math
from pathlib import Path
from collections import Counter


def count_actions(episode_dir, *, budget_s=None):
    root=Path(episode_dir);result=dict(schema='activebench_action_counts_v1',status='unavailable',
        budget_s=budget_s,actual_elapsed_s=None,started=None,completed=None,rejected=None,expired=None,
        submitted=None,trajectory_started=None,hover_started=None,capture_started=None,
        unknown_kind_started=None,bootstrap_started=None,keep_decisions=None)
    try:manifest=json.loads((root/'manifest.json').read_text())
    except(FileNotFoundError,ValueError):return dict(result,reason='missing_or_invalid_manifest')
    clock=manifest.get('clock',{});epoch=clock.get('epoch_monotonic_s');deadline=clock.get('deadline_monotonic_s')
    if budget_s is None:budget_s=clock.get('max_sim_time',clock.get('final_sim_time'))
    if type(budget_s)not in(int,float)or not math.isfinite(budget_s)or budget_s<0:raise ValueError('Finite nonnegative acquisition budget required')
    elapsed=clock.get('actual_acquisition_wall_s',clock.get('final_sim_time'));result.update(budget_s=float(budget_s),actual_elapsed_s=elapsed,final_sim_time_s=clock.get('final_sim_time'))
    log=root/'runtime-events.jsonl'
    if not log.is_file():return dict(result,reason='runtime_event_log_missing')
    actions=manifest.get('actions',[]);bycommand={};submitted=set();keep=set()
    for i,a in enumerate(actions):
        rid=a.get('request_id',str(i));t=a.get('submission_time_s',a.get('time'))
        if type(t)in(int,float)and 0<=t<budget_s:
            submitted.add(rid)
            if(a.get('resolved_action')or{}).get('kind')=='keep':keep.add(rid)
        cmd=(a.get('envelope')or{}).get('command_id')
        if cmd:bycommand[cmd]=a.get('resolved_action')or{}
    started={};terminals={};unknown=[];late=[];reject=set();expire=set();duplicate=0
    def time(event):
        for k in ('execution_time_s','source_time_s','episode_time_s'):
            v=event.get(k)
            if type(v)in(int,float)and math.isfinite(v):return float(v)
        if type(epoch)in(int,float):
            for k in ('boundary_monotonic_s','supersession_monotonic_s','completed_monotonic_s','monotonic_s'):
                v=event.get(k)
                if type(v)in(int,float)and math.isfinite(v):return float(v-epoch)
        return None
    try:
        for line in log.open():
            e=json.loads(line);kind=e.get('type');cmd=e.get('command_id');t=time(e)
            if kind not in ('command_started','command_completed','command_rejected','action_rejected','command_expired'):continue
            if t is None:
                unknown.append(dict(type=kind,command_id=cmd,request_id=e.get('request_id')));continue
            inside=0<=t<budget_s
            if kind=='command_started':
                if not cmd:unknown.append(dict(type=kind,reason='missing_command_id'));continue
                if not inside:late.append(dict(type=kind,command_id=cmd,time_s=t));continue
                if cmd in started:duplicate+=1;continue
                action=e.get('action')or bycommand.get(cmd)or{}
                label=action.get('kind');bootstrap=cmd.startswith(('takeoff-command-','scan-command-'))
                started[cmd]=dict(time_s=t,kind=label or'unknown',bootstrap=bootstrap)
            elif kind=='command_completed':
                if cmd in terminals:duplicate+=1;continue
                terminals[cmd]=dict(time_s=t,within_budget=inside,reason=e.get('reason'),target_reached=e.get('target_reached'))
            elif inside:
                identity=cmd or e.get('request_id')
                if identity is None:unknown.append(dict(type=kind,reason='missing_identity'));continue
                (expire if kind=='command_expired'else reject).add(identity)
            else:late.append(dict(type=kind,command_id=cmd,time_s=t))
    except(ValueError,TypeError,AttributeError)as error:return dict(result,status='invalid',reason=str(error))
    unknown_rejected=sum(x.get('type')in ('action_rejected','command_rejected')for x in unknown)
    unknown_expired=sum(x.get('type')=='command_expired'for x in unknown)
    kinds=Counter(x['kind']for x in started.values());matched={k:v for k,v in terminals.items()if k in started};unmatched=[k for k in terminals if k not in started]
    refused_endpoints=[k for k in unmatched if terminals[k]['target_reached'] is False and terminals[k]['reason'] in ('collision_proposal_refused','execution_obstructed')]
    unresolved_execution=[k for k in unmatched if k not in refused_endpoints]
    result.update(status='completed',observed_started=len(started),executed_total=None if unresolved_execution else len(started),
        execution_evidence_status='partial_unmatched_terminal' if unresolved_execution else 'direct_started_with_refused_endpoint_compatibility',
        refused_endpoint_completions=len(refused_endpoints),submitted=len(submitted),started=len(started),completed=sum(v['within_budget']for v in matched.values()),
        completed_after_cutoff=sum(not v['within_budget']for v in matched.values()),rejected=None if unknown_rejected else len(reject),expired=None if unknown_expired else len(expire),
        rejected_timed_within_budget=len(reject),rejected_timestamp_unknown=unknown_rejected,
        expired_timed_within_budget=len(expire),expired_timestamp_unknown=unknown_expired,
        trajectory_started=kinds['trajectory'],hover_started=kinds['hover'],capture_started=kinds['capture'],move_to_started=kinds['move_to'],
        unknown_kind_started=kinds['unknown'],started_by_kind=dict(kinds),bootstrap_started=sum(x['bootstrap']for x in started.values()),keep_decisions=len(keep),
        censored_started=len(set(started)-set(matched)),duplicate_events_ignored=duplicate,
        diagnostics=dict(timestamp_unknown_count=len(unknown),timestamp_unknown_examples=unknown[:5],late_events_count=len(late),late_examples=late[:5],unmatched_completed_count=len(unmatched),unmatched_examples=unmatched[:5]),
        rejection_scope='Only events with proven in-budget timestamps; untimed action_rejected kept unknown',
        scope='Unique actual command starts; bootstrap included; no extrapolation for partial acquisitions')
    return result
