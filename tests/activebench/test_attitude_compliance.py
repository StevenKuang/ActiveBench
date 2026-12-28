"""Mechanical pitch diagnostic remains evaluator-only and outside qualification."""
import json
import math
import numpy as np
import pytest
from activebench.common.transforms import yaw_pitch_to_rotation
from activebench.eval import benchmark_metrics as metrics
from test_benchmark_metrics import episode_fixture


def declaration(low=-90.,high=25.):
    return dict(runtime=dict(embodiment_receipt=dict(limits=dict(min_pitch_rad=math.radians(low),max_pitch_rad=math.radians(high)))))


def stream(tmp_path,pitches):
    frames=[]
    for p in pitches:
        pose=np.eye(4);pose[:3,:3]=yaw_pitch_to_rotation(.7,math.radians(p))
        frames.append(dict(transform_matrix=pose.tolist()))
    (tmp_path/'transforms_stream.json').write_text(json.dumps(dict(frames=frames)))
    return frames


def test_inverted_mechanical_pitch_is_not_folded_asin_and_warning_denominator_differs(tmp_path):
    frames=stream(tmp_path,[0.,80.,110.])
    (tmp_path/'runtime-events.jsonl').write_text(json.dumps(dict(type='attitude_limit_exceeded',waypoints=[dict(index=0),dict(index=1)]))+'\n')
    result=metrics.attitude_compliance(tmp_path,declaration(-90,90))
    folded=math.degrees(math.asin(-frames[-1]['transform_matrix'][1][2]))
    assert folded==pytest.approx(70.)
    assert result['status']=='completed' and result['frame_count']==3
    assert math.degrees(result['max_pitch_rad'])==pytest.approx(110.)
    assert result['outside_count']==1 and result['outside_fraction']==pytest.approx(1/3)
    assert result['warning_event_count']==1 and result['warning_waypoint_count']==2
    assert result['enforcement_mode']=='warn_only'


def test_no_declaration_preserves_old_collected_output(tmp_path):
    root,episode,surface,manifest,status=episode_fixture(tmp_path)
    before=metrics.collect_episode_metrics(episode,status,metrics.metric_policy(),surface_path=surface)
    manifest['runtime']['embodiment_receipt']={'limits':{'max_speed_m_s':.5}}
    (episode/'manifest.json').write_text(json.dumps(manifest))
    after=metrics.collect_episode_metrics(episode,status,metrics.metric_policy(),surface_path=surface)
    assert after==before and 'attitude_compliance' not in after


@pytest.mark.parametrize('case',['missing','empty','bad_matrix','nonfinite','roll'])
def test_missing_empty_or_invalid_stream_keeps_unknown_count(tmp_path,case):
    if case=='empty':stream(tmp_path,[])
    elif case!='missing':
        frames=stream(tmp_path,[0.])
        if case=='bad_matrix':frames[0]['transform_matrix']=[[1.]]
        elif case=='nonfinite':frames[0]['transform_matrix'][0][3]=float('nan')
        else:
            t=.2;r=np.array([[np.cos(t),-np.sin(t),0],[np.sin(t),np.cos(t),0],[0,0,1.]])
            frames[0]['transform_matrix']=np.eye(4).tolist()
            for i in range(3):frames[0]['transform_matrix'][i][:3]=r[i].tolist()
        (tmp_path/'transforms_stream.json').write_text(json.dumps(dict(frames=frames)))
    result=metrics.attitude_compliance(tmp_path,declaration())
    assert result['status']==('unavailable' if case in ('missing','empty') else 'invalid')
    assert result['outside_count'] is None and result['outside_fraction'] is None
    assert result['warning_event_count'] is None and result['warning_events_status']=='unavailable'
    assert result['frame_count']==(None if case=='missing' else 0 if case=='empty' else 1)


def test_missing_warning_log_never_becomes_zero_and_bad_range_is_invalid(tmp_path):
    stream(tmp_path,[10.])
    result=metrics.attitude_compliance(tmp_path,declaration())
    assert result['status']=='completed' and result['outside_count']==0
    assert result['warning_event_count'] is None and result['warning_events_status']=='unavailable'
    d=declaration();del d['runtime']['embodiment_receipt']['limits']['max_pitch_rad']
    assert metrics.attitude_compliance(tmp_path,d)['status']=='invalid'


def test_optional_invalid_diagnostic_does_not_reclassify_acquisition_or_metrics(tmp_path,monkeypatch):
    root,episode,surface,manifest,status=episode_fixture(tmp_path)
    before=metrics.collect_episode_metrics(episode,status,metrics.metric_policy(),surface_path=surface)
    monkeypatch.setattr(metrics,'attitude_compliance',lambda *a:dict(status='invalid',reason='fixture'))
    after=metrics.collect_episode_metrics(episode,status,metrics.metric_policy(),surface_path=surface)
    assert after.pop('attitude_compliance')['status']=='invalid'
    assert after==before


@pytest.mark.parametrize('executed,acknowledged,policy,expected', [
    ('jerk_limited_bspline_v4', 'jerk_limited_bspline_v4', 'native_optional_v1', 'target_saturation_hard_bounds_v1'),
    ('jerk_limited_bspline_v4', 'jerk_limited_bspline_v4', 'report_only_v1', 'target_saturation_hard_bounds_v1'),
    ('jerk_limited_bspline_v1', 'jerk_limited_bspline_v1', 'report_only_v1', 'warn_only'),
    ('jerk_limited_bspline_v2', 'jerk_limited_bspline_v2', 'report_only_v1', 'warn_only'),
    ('jerk_limited_bspline_v3', None, 'native_optional_v1', 'warn_only'),
    (None, 'jerk_limited_bspline_v4', 'report_only_v1', 'unknown'),
    ('future_model', None, 'native_optional_v1', 'unknown'),
    ('jerk_limited_bspline_v4', 'jerk_limited_bspline_v3', 'native_optional_v1', 'unknown'),
    ('malformed', None, 'report_only_v1', 'unknown'),
])
def test_enforcement_label_uses_execution_declaration_without_changing_measurements(
        tmp_path, executed, acknowledged, policy, expected):
    stream(tmp_path, [0., 10., 40.])
    original = metrics.attitude_compliance(tmp_path, declaration())
    manifest = declaration()
    manifest['runtime']['embodiment_receipt']['policy'] = policy
    if acknowledged is not None:
        manifest['runtime']['embodiment_receipt']['limits']['motion_dynamics_model'] = acknowledged
    if executed is not None:
        manifest['runtime']['motion_dynamics'] = ('invalid' if executed == 'malformed'
                                                else dict(declaration=dict(model=executed)))
    result = metrics.attitude_compliance(tmp_path, manifest)
    assert result.pop('enforcement_mode') == expected
    original.pop('enforcement_mode')
    assert result == original  # Counts, missing logs, denominators and status are unchanged.


def test_invalid_optional_diagnostic_keeps_v4_execution_label(tmp_path, monkeypatch):
    _, episode, surface, manifest, status = episode_fixture(tmp_path)
    manifest['runtime'].update(declaration()['runtime'])
    manifest['runtime']['motion_dynamics'] = dict(declaration=dict(model='jerk_limited_bspline_v4'))
    (episode/'manifest.json').write_text(json.dumps(manifest))
    def fail(*args):
        raise ValueError('preserved optional diagnostic error')
    monkeypatch.setattr(metrics, 'attitude_compliance', fail)
    result = metrics.collect_episode_metrics(episode, status, metrics.metric_policy(), surface_path=surface)
    assert result['attitude_compliance']['status'] == 'invalid'
    assert result['attitude_compliance']['enforcement_mode'] == 'target_saturation_hard_bounds_v1'
