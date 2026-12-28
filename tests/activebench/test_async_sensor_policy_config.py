"""Additive required-sensor persistence configuration; no native imports."""
import copy
from dataclasses import asdict
import json

import pytest
from activebench.realtime_protocol import RealtimeConfig
from activebench.overnight_campaign import converted_config

OLD = 'causal_required_async_eval_v1'
NEW = 'causal_required_async_sensor_v1'


@pytest.mark.parametrize('policy', ['inline_v1', OLD, NEW])
def test_roundtrip_and_current_default(policy):
    config = RealtimeConfig(capture_persistence_policy=policy)
    assert asdict(RealtimeConfig.from_dict(json.loads(json.dumps(asdict(config))))) == asdict(config)
    # 2026-11-06: the asynchronous required-sensor writer is the code default.
    assert RealtimeConfig().capture_persistence_policy == NEW
    assert config.sensor_writer_max_jobs == 32 and config.sensor_writer_max_bytes == 134217728


@pytest.mark.parametrize('field,maximum', [('sensor_writer_max_jobs',32),('sensor_writer_max_bytes',134217728)])
@pytest.mark.parametrize('value', [True, False, 0, -1, 1.0, float('nan'), float('inf'), '1', None, 'overflow'])
def test_strict_independent_sensor_bounds(field, maximum, value):
    with pytest.raises(ValueError, match=field):
        RealtimeConfig(**{field:maximum+1 if value=='overflow' else value})


def test_bundle_masks_accept_both_async_policies():
    for policy in [OLD,NEW]:
        RealtimeConfig(capture_persistence_policy=policy,evaluator_mask_storage_policy='bundle_npz_v1')
    RealtimeConfig(evaluator_mask_storage_policy='bundle_npz_v1')  # default policy is asynchronous
    with pytest.raises(ValueError):
        RealtimeConfig(capture_persistence_policy='inline_v1',evaluator_mask_storage_policy='bundle_npz_v1')


def original():
    return dict(habitat={'width':640,'height':480,'hfov':75.1781789379499}, seed=0,
                start_pose=[1,2,3,.4,0], campaign={'scene':'apartment_1'},
                episode={}, distractors=[], motion={})


def test_explicit_overnight_option_preserves_other_config():
    old,_ = converted_config(original(),'apartment_1')
    new,_ = converted_config(original(),'apartment_1',capture_persistence_policy=NEW)
    assert old['episode']['realtime']['capture_persistence_policy'] == OLD
    assert 'sensor_writer_max_jobs' not in old['episode']['realtime']
    expected=copy.deepcopy(old)
    # The historical overnight recipe pins its one IO worker explicitly, so the
    # 2026-11-06 code default (16 for NEW) does not change its episodes.
    expected['episode']['realtime'].update(capture_persistence_policy=NEW,sensor_writer_max_jobs=16,
                                           sensor_writer_max_bytes=134217728,sensor_writer_io_workers=1)
    assert new==expected
    assert RealtimeConfig.from_dict(new['episode']['realtime']).sensor_writer_io_workers == 1
    RealtimeConfig.from_dict(new['episode']['realtime'])
