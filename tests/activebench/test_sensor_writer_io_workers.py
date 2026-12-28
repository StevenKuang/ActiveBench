"""Explicit bounded sensor I/O concurrency configuration and public forwarding."""
import copy
from contextlib import nullcontext
from dataclasses import asdict
import importlib.util
from pathlib import Path

import pytest

from activebench import overnight_campaign as overnight
from activebench.realtime_protocol import RealtimeConfig
from activebench.realtime_campaign import plan_campaign

ROOT = Path(__file__).resolve().parents[2]
NEW = 'causal_required_async_sensor_v1'
OLD = 'causal_required_async_eval_v1'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def original():
    return dict(habitat={'width':640,'height':480,'hfov':75.1781789379499},seed=0,
                start_pose=[1,2,3,.4,0],campaign={'scene':'apartment_1'},
                episode={},distractors=[],motion={})


@pytest.mark.parametrize('value',[False,True,0,-1,17,1.0,2.0,None,'2',float('nan'),float('inf')])
def test_worker_count_is_strict_bounded_integer(value):
    with pytest.raises(ValueError,match='sensor_writer_io_workers'):
        RealtimeConfig(capture_persistence_policy=NEW,sensor_writer_io_workers=value)


@pytest.mark.parametrize('policy',['inline_v1',OLD,NEW])
def test_default_count_roundtrip_and_nondefault_policy_boundary(policy):
    value=RealtimeConfig(capture_persistence_policy=policy)
    # 2026-11-06: the asynchronous sensor policy defaults to 16 IO workers; the
    # other policies support (and default to) exactly one.
    assert value.sensor_writer_io_workers==(16 if policy==NEW else 1)
    assert asdict(RealtimeConfig.from_dict(asdict(value)))==asdict(value)
    if policy!=NEW:
        with pytest.raises(ValueError,match='requires'):RealtimeConfig(capture_persistence_policy=policy,sensor_writer_io_workers=2)


def test_workers_cannot_exceed_unchanged_job_budget():
    RealtimeConfig(capture_persistence_policy=NEW,sensor_writer_max_jobs=4,sensor_writer_io_workers=4)
    # The omitted count follows a smaller explicit job budget.
    assert RealtimeConfig(capture_persistence_policy=NEW,sensor_writer_max_jobs=3).sensor_writer_io_workers==3
    with pytest.raises(ValueError,match='no greater'):
        RealtimeConfig(capture_persistence_policy=NEW,sensor_writer_max_jobs=3,sensor_writer_io_workers=4)


@pytest.mark.parametrize('policy',[OLD,NEW])
def test_default_public_config_pins_historical_count_and_explicit_count_is_only_difference(policy):
    old,_=overnight.converted_config(original(),'apartment_1',capture_persistence_policy=policy)
    explicit,_=overnight.converted_config(original(),'apartment_1',capture_persistence_policy=policy,sensor_writer_io_workers=1)
    assert old==explicit
    # The historical overnight recipe writes its one worker explicitly under NEW,
    # whose code default became 16 on 2026-11-06; OLD supports only one.
    assert old['episode']['realtime'].get('sensor_writer_io_workers')==(1 if policy==NEW else None)
    assert RealtimeConfig.from_dict(old['episode']['realtime']).sensor_writer_io_workers==1
    if policy==NEW:
        updated,_=overnight.converted_config(original(),'apartment_1',capture_persistence_policy=NEW,sensor_writer_io_workers=4)
        expected=copy.deepcopy(old);expected['episode']['realtime']['sensor_writer_io_workers']=4
        assert updated==expected
        assert updated['episode']['realtime']['sensor_writer_max_jobs']==16
        assert updated['episode']['realtime']['sensor_writer_max_bytes']==134217728


@pytest.mark.parametrize('policy,value',[(OLD,2),(NEW,True),(NEW,17),(NEW,0)])
def test_public_recipe_rejects_invalid_selection_before_preparation(tmp_path,policy,value):
    with pytest.raises(ValueError,match='sensor_writer_io_workers'):
        overnight.freeze_inputs(tmp_path/'absent',archive=tmp_path/'no-archive',capture_persistence_policy=policy,sensor_writer_io_workers=value)
    assert not (tmp_path/'absent').exists()


def test_public_cli_forwards_explicit_selection(tmp_path,monkeypatch):
    captured={}
    def freeze(root,**kwargs):captured.update(kwargs);return {}
    monkeypatch.setattr(overnight,'campaign_lock',lambda root:nullcontext())
    monkeypatch.setattr(overnight,'freeze_inputs',freeze)
    monkeypatch.setattr(overnight,'prepare_commands',lambda *args:[])
    assert overnight.main(['prepare','--root',str(tmp_path/'public'),'--capture-persistence-policy',NEW,'--sensor-writer-io-workers','4'])==0
    assert captured['capture_persistence_policy']==NEW and captured['sensor_writer_io_workers']==4


def test_all_method_plans_preserve_explicit_count_and_other_contracts(tmp_path):
    aliases=('random','r3con-pano','activegs-zero-step-fix1','activegamer','fisherrf','gavis-fix1','magician','raum')
    methods={alias:dict(agent=alias,options={}) for alias in aliases}
    old,_=overnight.converted_config(original(),'apartment_1',capture_persistence_policy=NEW)
    new=copy.deepcopy(old);new['episode']['realtime']['sensor_writer_io_workers']=4
    plans=[plan_campaign([('apartment_1__d0__s0',tmp_path/'source.yaml',config)],methods,tmp_path/'output',
        habitat_python='/habitat/python',ros_python='/ros/python',sources={'CPU':'fixture'}) for config in (old,new)]
    for first,second in zip(plans[0]['cells'],plans[1]['cells']):
        expected=copy.deepcopy(first['config']);expected['episode']['realtime']['sensor_writer_io_workers']=4
        assert second['config']==expected
        assert first['identity_data']['method']==second['identity_data']['method']
        assert first['command']==second['command']
        assert first['identity_data']['source']==second['identity_data']['source']


def test_actual_runner_forwards_count_to_only_required_writer(tmp_path,monkeypatch):
    fixture=load('io_worker_runner_fixture',ROOT/'tests/activebench/test_async_required_capture.py')
    original_spec=fixture.specification
    def specification(**kwargs):
        result=original_spec(**kwargs);result.realtime['sensor_writer_io_workers']=4;return result
    monkeypatch.setattr(fixture,'specification',specification)
    original_init=fixture.Writer.__init__;calls=[]
    def observed(self,root,**kwargs):calls.append((type(self).__name__,kwargs));original_init(self,root,**kwargs)
    monkeypatch.setattr(fixture.Writer,'__init__',observed)
    fixture.execute(tmp_path,monkeypatch,duration=1.2)
    assert next(kwargs for kind,kwargs in calls if kind=='SensorWriter')['io_workers']==4
    assert 'io_workers' not in next(kwargs for kind,kwargs in calls if kind=='Writer')
