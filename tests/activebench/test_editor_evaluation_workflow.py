"""The worker binds classification receipts to its actual immutable snapshot."""
import copy
import sys

import pytest

from campaign_editor.backends.activebench.backend import ActiveBenchBackend
from campaign_editor.backends.activebench.document import new_project
from campaign_editor.backends.activebench import evaluation, worker
from campaign_editor.server import EditorWorkspace


@pytest.fixture
def project(tmp_path):
    return new_project([dict(habitat=dict(scene_path=str(tmp_path/'room.glb')),
                            campaign=dict(scene='room', difficulty='d0'),
                            episode=dict(max_sim_time=2., collision='none', clock_mode='realtime_wall_v1'))])


@pytest.mark.parametrize('operation,function', [
    ('sample_regional','sample_regional'), ('measure_regional','measure_current_regional'),
])
def test_worker_passes_frozen_project_to_measurement_builder(project, tmp_path, monkeypatch, operation, function):
    original = copy.deepcopy(project)
    calls = []
    def fake_sample(factory, configs, scene, *, project):
        calls.append((project, scene, configs))
        return dict(views=[], labels=[], fixture='no renderer started')
    monkeypatch.setattr(evaluation, function, fake_sample)
    result = worker.run_job(dict(operation=operation,project=project,scene_id='room',difficulty='d1'),tmp_path/'job')
    assert result['fixture'] == 'no renderer started'
    assert len(calls) == 1 and calls[0][0] == original
    assert calls[0][1] == original['scenes'][0]
    assert set(calls[0][2]) == {'d0','d1','d2','d3'}
    assert project == original


def test_measuring_missing_views_is_rejected_before_queue(project, tmp_path):
    ws = EditorWorkspace(tmp_path/'workspace',dict(project=project),sys.executable)
    try:
        with pytest.raises(ValueError, match='Generate or add'):
            ws.submit(dict(operation='measure_regional',project=project,scene_id='room'))
        assert ws.jobs == {} and not (ws.root/'jobs').exists()
    finally:
        ws.executor.shutdown(wait=True,cancel_futures=True)


def test_existing_view_measurement_uses_serial_gpu_worker(project):
    project['scenes'][0]['evaluation']['regional']['views'] = [dict(position=[0,1,0],yaw=0,pitch=0,stratum='edited')]
    request = dict(operation='measure_regional',project=project,scene_id='room',difficulty='d1')
    backend = ActiveBenchBackend()
    assert backend.validate_request(request)['operation'] == 'measure_regional'
    assert backend.requires_gpu(request)
