"""CPU tests isolate renderer ownership and reuse the actual runtime boundary."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from activebench.common.camera import CameraPose
from activebench.editor.document import new_project, compile_scene
from activebench.editor import worker


@pytest.fixture
def project(tmp_path):
    payload = dict(habitat=dict(scene_path=str(tmp_path/'room.glb')),
        campaign=dict(scene='room',difficulty='d0'), start_pose=[1.,2.,3.,0.,0.],
        episode=dict(clock_mode='realtime_wall_v1',max_sim_time=2.,collision='none'))
    return new_project([payload])


def test_geometry_recorded_human_uses_three_state_values(project, tmp_path, monkeypatch):
    scene = project['scenes'][0]
    stage = Path(scene['config']['habitat']['scene_path']);stage.write_bytes(b'mesh')
    stage.with_suffix('.navmesh').write_bytes(b'nav')
    scene['difficulty_profiles']['d1']['humans'] = [dict(name='walker',asset='person.urdf',motion='walk.pkl',
        trajectory=dict(type='waypoint_patrol',waypoints=[[0.,0.,0.],[1.,0.,0.]],speed=.5,mode='pingpong'))]
    payload = compile_scene(project,'room','d1',tmp_path/'tracks')
    scene['difficulty_profiles']['d1']['humans'] = payload['humans']
    class Pathfinder:
        def load_nav_mesh(self,path): return True
        def build_navmesh_vertices(self): return [[0.,0.,0.],[1.,0.,0.],[0.,0.,1.]]
        def build_navmesh_vertex_indices(self): return [0,1,2]
    monkeypatch.setitem(sys.modules,'habitat_sim',SimpleNamespace(PathFinder=Pathfinder))
    result = worker.geometry(scene,'d1',1.)
    assert result['actors'][0]['position'] == [.5,0.,0.]
    assert result['actors'][0]['yaw'] == pytest.approx(0.)
    assert len(result['actors'][0]['waypoints']) >= 2
    assert result['navmesh_available']
    assert result['_assets']['scene_url'] == str(stage)
    assert result['geometry_scope'].startswith('navigation floor')


def test_start_validation_calls_runtime_gate_then_stationary_sweeps(project, monkeypatch):
    from activebench.realtime_runner import RealtimeEpisodeRunner
    scene = project['scenes'][0]
    scene['constraints']['startup_clearance_window_s'] = .12
    payload = scene['config'].copy()
    payload['episode'] = dict(payload['episode'],collision='swept3d_v1',collision_config=dict(
        proxy_path='/tmp/proxy.npz',proxy_sha256='0'*64,body_radius_m=.15,contact_margin_m=.005))
    times, sweeps, initial = [], [], []
    class Collider:
        def sweep(self,a,b,*,dynamic_obstacles):
            sweeps.append((np.asarray(a).tolist(),np.asarray(b).tolist(),dynamic_obstacles))
            return dict(blocked=dynamic_obstacles[0]['start'] >= .05,kind='dynamic',obstacle_id='rigid:chair')
    def gate(owner):
        initial.append(owner)
        owner.collider = Collider()
        owner._collision_setup = dict(geometry_scope='test runtime geometry')
    monkeypatch.setattr(RealtimeEpisodeRunner,'_prepare_collision',gate)
    def obstacles(a,b):
        times.append((a,b));return [dict(start=a,end=b)]
    sim = SimpleNamespace(start_pose=lambda: CameraPose.from_xyz_yaw_pitch([1.,2.,3.],0.,0.),
        collision_obstacles=obstacles,env=SimpleNamespace(sim=SimpleNamespace(pathfinder=None)))
    result = worker.validate_start(sim,payload,scene,dt=.05)
    assert len(initial) == 1
    assert times == [(0.,.05),(.05,.1),(.1,.12)]
    assert all(a == b == [1.,2.,3.] for a,b,_ in sweeps)
    assert not result['valid']
    assert len(result['contacts']) == 2
    assert result['initial_sphere_clear']
    assert result['geometry_scope'] == 'test runtime geometry'


def test_start_validation_reports_real_initial_gate_failure(project, monkeypatch):
    from activebench.realtime_runner import RealtimeEpisodeRunner
    scene = project['scenes'][0]
    payload = scene['config'].copy()
    payload['episode'] = dict(payload['episode'],collision='swept3d_v1',collision_config=dict(
        proxy_path='/tmp/proxy.npz',proxy_sha256='0'*64,body_radius_m=.15,contact_margin_m=.005))
    def gate(owner): raise ValueError('initial sphere is not clear in the collision proxy: dynamic')
    monkeypatch.setattr(RealtimeEpisodeRunner,'_prepare_collision',gate)
    sim = SimpleNamespace(start_pose=lambda: CameraPose.from_xyz_yaw_pitch([1.,2.,3.],0.,0.))
    result = worker.validate_start(sim,payload,scene)
    assert result['status'] == 'failed_initial_or_resource_gate'
    assert result['valid'] is False
    assert 'dynamic' in result['reasons'][0]


def test_preview_front_occlusion_and_simulator_close(project, tmp_path, monkeypatch):
    closed, calls = [], []
    class Sim:
        def observe(self,pose,time,**kwargs):
            calls.append((pose,time,kwargs))
            return dict(rgb=np.zeros((1,3,3),np.uint8),rgb_clean=np.full((1,3,3),255,np.uint8),
                depth=np.asarray([[.4,.6,.8]]),depth_clean=np.asarray([[.5,.5,.8]]))
        def close(self):closed.append(True)
    monkeypatch.setattr(worker,'simulator',lambda payload: Sim())
    result = worker.run_job(dict(operation='preview',project=project,scene_id='room',difficulty='d0',time_s=.5),tmp_path/'job')
    assert result['occlusion_fraction'] == pytest.approx(1/3)
    assert calls[0][2] == dict(include_clean=True,include_mask=True)
    assert all(Path(path).is_file() for path in result['_assets'].values())
    assert closed == [True]


def test_preview_invalid_pose_closes_owned_simulator(project, tmp_path, monkeypatch):
    closed = []
    monkeypatch.setattr(worker,'simulator',lambda payload: SimpleNamespace(close=lambda:closed.append(True)))
    with pytest.raises(ValueError,match='finite XYZ'):
        worker.run_job(dict(operation='preview',project=project,scene_id='room',pose=[0.,0.,0.]),tmp_path/'job')
    assert closed == [True]


@pytest.mark.parametrize('time', [-1.,3.,float('nan')])
def test_invalid_preview_time_does_not_start_simulator(project, tmp_path, monkeypatch,time):
    def unexpected(payload):raise AssertionError('renderer should not start')
    monkeypatch.setattr(worker,'simulator',unexpected)
    with pytest.raises(ValueError,match='horizon'):
        worker.run_job(dict(operation='preview',project=project,scene_id='room',time_s=time),tmp_path/'job')


def test_export_reference_job_accepts_whole_project_without_scene_id(project, tmp_path, monkeypatch):
    from activebench.editor import evaluation
    calls=[]
    def prepare(saved, configs, destination, sim_factory, coverage_reference_recipe, coverage_references):
        calls.append((saved,configs,destination,sim_factory,coverage_reference_recipe,coverage_references))
        return dict(complete=True)
    monkeypatch.setattr(evaluation,'prepare_fixed_references',prepare)
    configs={'room':{'d0':{'exact':'exported payload'}}}
    destination=tmp_path/'fixed'
    result=worker.run_job(dict(operation='prepare_export_references',project=project,
        compiled_configs_by_scene=configs,destination=str(destination)),tmp_path/'job')
    assert result=={'complete':True}
    assert calls[0][0]==project and calls[0][1] is configs
    assert calls[0][2]==destination and calls[0][3] is worker.simulator
    assert calls[0][4]=='current'   # the coverage reference policy unless a historical recipe is requested
    assert calls[0][5] is None      # no prebuilt coverage reference: built here


def test_coverage_reference_job_runs_the_reference_step_alone(project, tmp_path, monkeypatch):
    """The flyable reference runs as its own job under the reference interpreter (torch with CUDA)."""
    from activebench.editor import evaluation
    calls, seen = [], []
    def prepare(saved, configs, destination, coverage_reference_recipe):
        calls.append((saved, configs, destination, coverage_reference_recipe))
        return dict(complete=True)
    monkeypatch.setattr(evaluation, 'prepare_coverage_reference', prepare)
    monkeypatch.setattr(worker, 'simulator', lambda payload: pytest.fail('the reference step opens its own simulator'))
    configs = dict(room=dict(d0=dict(exact='exported payload')))
    result = worker.run_job(dict(operation='prepare_coverage_reference', project=project,
        compiled_configs_by_scene=configs, destination=str(tmp_path/'coverage')), tmp_path/'job')
    assert result == dict(complete=True)
    assert calls == [(project, configs, tmp_path/'coverage', 'current')]
    monkeypatch.setattr(evaluation, 'prepare_fixed_references', lambda *args, **kwargs: seen.append(kwargs) or {})
    worker.run_job(dict(operation='prepare_export_references', project=project, compiled_configs_by_scene=configs,
        destination=str(tmp_path/'fixed'), coverage_references=str(tmp_path/'coverage')), tmp_path/'job2')
    assert seen == [dict(coverage_reference_recipe='current', coverage_references=str(tmp_path/'coverage'))]
