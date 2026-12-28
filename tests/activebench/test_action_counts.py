import json
from activebench.action_counts import count_actions

def fixture(root,events,actions=None,elapsed=300):
 (root/'manifest.json').write_text(json.dumps(dict(clock=dict(epoch_monotonic_s=1000,deadline_monotonic_s=1300,max_sim_time=300,final_sim_time=elapsed,actual_acquisition_wall_s=elapsed),actions=actions or[])))
 if events is not None:(root/'runtime-events.jsonl').write_text(''.join(json.dumps(e)+'\n'for e in events))

def test_unique_start_completion_cutoff_keep_and_unknown(tmp_path):
 start=dict(type='command_started',command_id='c',execution_time_s=1,action={'kind':'trajectory'})
 fixture(tmp_path,[start,start,dict(type='command_completed',command_id='c',source_time_s=301),dict(type='command_started',command_id='u',execution_time_s=2),dict(type='command_started',command_id='late',execution_time_s=301),dict(type='action_rejected',request_id='r')],[dict(request_id='keep',time=3,resolved_action={'kind':'keep'})])
 d=count_actions(tmp_path);assert d['started']==2 and d['trajectory_started']==1 and d['unknown_kind_started']==1
 assert d['completed']==0 and d['completed_after_cutoff']==1 and d['censored_started']==1
 assert d['keep_decisions']==1 and d['duplicate_events_ignored']==1 and d['diagnostics']['timestamp_unknown_count']==1

def test_missing_vs_valid_empty_and_partial(tmp_path):
 fixture(tmp_path,None,elapsed=47);assert count_actions(tmp_path)['started']is None
 (tmp_path/'runtime-events.jsonl').write_text('');d=count_actions(tmp_path);assert d['status']=='completed'and d['started']==0 and d['actual_elapsed_s']==47 and d['budget_s']==300

def test_terminal_matching_and_bootstrap(tmp_path):
 fixture(tmp_path,[dict(type='command_started',command_id='takeoff-command-x',execution_time_s=1),dict(type='command_completed',command_id='takeoff-command-x',boundary_monotonic_s=1021),dict(type='command_completed',command_id='unowned',source_time_s=22),dict(type='command_rejected',request_id='r',episode_time_s=23),dict(type='command_rejected',request_id='r',episode_time_s=23)])
 d=count_actions(tmp_path);assert d['started']==1 and d['completed']==1 and d['bootstrap_started']==1 and d['rejected']==1 and d['diagnostics']['unmatched_completed_count']==1


def test_refused_legacy_endpoint_completion_is_not_execution(tmp_path):
 fixture(tmp_path,[dict(type='command_completed',command_id='refused',source_time_s=10,reason='collision_proposal_refused',target_reached=False)])
 d=count_actions(tmp_path);assert d['executed_total']==0 and d['refused_endpoint_completions']==1
 assert d['completed']==0 and d['observed_started']==0

def test_unexplained_endpoint_prevents_false_exact_execution_total(tmp_path):
 fixture(tmp_path,[dict(type='command_completed',command_id='missing-start',source_time_s=10,target_reached=True)])
 d=count_actions(tmp_path);assert d['observed_started']==0 and d['executed_total']is None
 assert d['execution_evidence_status']=='partial_unmatched_terminal'
