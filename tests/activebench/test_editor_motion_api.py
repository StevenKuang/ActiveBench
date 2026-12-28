"""Removed clip requests never queue workers; portable actor motion stays available."""
import sys

import numpy as np
import pytest

from campaign_editor.backends.activebench import worker
from campaign_editor.backends.activebench.backend import ActiveBenchBackend
from campaign_editor.backends.activebench.document import new_project
from campaign_editor.server import EditorWorkspace


@pytest.fixture
def project(tmp_path):
    return new_project([dict(habitat=dict(scene_path=str(tmp_path / 'room.glb')),
                            campaign=dict(scene='room', difficulty='d0'))])


def test_removed_clip_is_rejected_before_creating_worker_job(project, tmp_path, monkeypatch):
    workspace = EditorWorkspace(tmp_path / 'workspace', dict(project=project), sys.executable)
    def unexpected(*args, **kwargs):
        raise AssertionError('Removed clip operation must not queue a worker')
    monkeypatch.setattr(workspace.executor, 'submit', unexpected)
    try:
        with pytest.raises(ValueError, match='unsupported editor operation'):
            workspace.submit(dict(operation='preview_clip', project=project,
                                  scene_id='room', difficulty='d1',
                                  clip_start_s=0., clip_end_s=2., clip_fps=4.))
        assert workspace.jobs == {}
        assert not (workspace.root / 'jobs').exists()
    finally:
        workspace.executor.shutdown(wait=True, cancel_futures=True)


def test_motion_refresh_needs_no_gpu_or_native_scene(project):
    backend = ActiveBenchBackend()
    request = dict(operation='motion', project=project, scene_id='room', difficulty='d1')
    assert backend.validate_request(request)['operation'] == 'motion'
    assert backend.requires_gpu(request) is False
    preview = dict(request, operation='preview')
    assert backend.validate_request(preview)['operation'] == 'preview'
    assert backend.requires_gpu(preview) is True


def test_motion_refresh_requires_no_renderer_and_matches_seeded_runtime(project,tmp_path,monkeypatch):
    from activebench.distractors import make_trajectory
    project['scenes'][0]['difficulty_profiles']['d2']['distractors']=[dict(name='chair',object_template='chair',trajectory=dict(type='waypoint_patrol',waypoints=[[0.,1.,0.],[1.,1.,0.]],speed=.3))]
    project['trajectory_seed']=1729
    trajectory=dict(type='random_walk',bounds_min=[-1.,1.,-1.],bounds_max=[1.,1.,1.],
                    num_waypoints=5,speed=.3)
    project['scenes'][0]['difficulty_profiles']['d2']['distractors'][0]['trajectory']=trajectory
    def unexpected(*args,**kwargs):raise AssertionError('motion refresh must not render or compile')
    monkeypatch.setitem(sys.modules,'habitat_sim',None)
    monkeypatch.setattr(worker,'simulator',unexpected)
    monkeypatch.setattr(worker,'compile_scene',unexpected)
    result=worker.run_job(dict(operation='motion',project=project,scene_id='room',difficulty='d2',time_s=1.7),tmp_path/'motion')
    expected_position,expected_yaw=make_trajectory(trajectory,seed=1729).pose_at(1.7)
    assert np.allclose(result['actors'][0]['position'],expected_position)
    assert result['actors'][0]['yaw']==pytest.approx(expected_yaw)
    assert result['actor_profiles']['d0']==[]
    assert result['trajectory_seed']==1729 and result['time_s']==1.7
    assert not any((tmp_path/'motion').iterdir())
