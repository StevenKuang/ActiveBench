"""New mixed-axis profile through real catalog, collision admission and executed IMU."""
from dataclasses import replace
import math
from types import SimpleNamespace
import numpy as np
import pytest
from activebench import realtime_takeoff as platform
from activebench.collision import FREE,OCCUPIED,FrozenVoxelCollider
from activebench.common.camera import CameraPose
from activebench.imu import ImuRecorder,SyntheticImuConfig
from activebench.realtime_runner import _Segment
from test_collision_runtime import manual_runner

ID='mixed_axis_100_040_020_21s_cw_v1'
OLD='vertical_cycle_100_040_4s_cw_v1'


def test_both_catalogs_exact_state_metadata_and_old_endpoint_yaw_contract():
    # parity with the method's port of the catalog; skipped where the method package is absent
    port=pytest.importorskip('raum.ports.realtime_takeoff')
    a,b=platform.get_profile(ID),port.get_profile(ID);old=platform.get_profile(OLD)
    assert ID not in platform.PROFILE_IDS and len(platform.PROFILE_IDS)==4
    assert a.to_dict()==b.to_dict()
    meta=a.to_dict();assert meta['duration_s']==21 and meta['total_translation_travel_m']==pytest.approx(2.4)
    assert meta['simultaneous_translational_axes'] is False
    assert [row[0] for row in meta['height_knots_s_m']]==[2,6,10,12,14,16,18]
    for time in np.linspace(0,21,85):
        assert a.state(time)==b.state(time)
        for field in ['yaw_rad','yaw_rate_rad_s','yaw_acceleration_rad_s2']:
            assert a.state(time)[field]==old.state(time)[field]
    assert a.state(0)['height_m']==0 and a.state(21)['height_m']==pytest.approx(.4)
    assert a.state(21)['x_offset_m']==a.state(21)['z_offset_m']==0


def test_actual_state_derivatives_speed_acceleration_and_C2_boundaries():
    profile=platform.get_profile(ID);eps=1e-4
    def vectors(t):
        s=profile.state(t)
        return (np.array([s['x_offset_m'],s['height_m'],s['z_offset_m']]),
                np.array([s['x_velocity_m_s'],s['vertical_velocity_m_s'],s['z_velocity_m_s']]),
                np.array([s['x_acceleration_m_s2'],s['vertical_acceleration_m_s2'],s['z_acceleration_m_s2']]))
    for time in np.linspace(.01,20.99,161):
        p,v,a=vectors(time);left=vectors(time-eps);right=vectors(time+eps)
        assert np.isfinite([p,v,a]).all()
        np.testing.assert_allclose((right[0]-left[0])/(2*eps),v,atol=2e-7)
        np.testing.assert_allclose((right[1]-left[1])/(2*eps),a,atol=2e-7)
        assert np.linalg.norm(v)<=.46875+1e-10
        assert np.linalg.norm(a)<=10*math.sqrt(3)/3/16+1e-10
        assert np.count_nonzero(abs(v)>1e-10)<=1
    for knot in [2,6,10,12,14,16,18]:
        _,v,a=vectors(knot);np.testing.assert_allclose(v,0,atol=1e-12);np.testing.assert_allclose(a,0,atol=1e-12)
        np.testing.assert_allclose(vectors(knot-eps)[2],vectors(knot+eps)[2],atol=4e-4)


def test_world_axes_and_outback_distance_not_endpoint_chord():
    start=CameraPose.from_xyz_yaw_pitch([2.,3.,4.],yaw=1.1,pitch=.2);path=platform.TakeoffPath(start,ID)
    np.testing.assert_allclose(path.pose_at(12/21).position,[2.2,3.4,4.])
    np.testing.assert_allclose(path.pose_at(16/21).position,[2.,3.4,4.2])
    np.testing.assert_allclose(path.pose_at(1).position,[2.,3.4,4.])
    assert path.distance_between(0,1)==pytest.approx(2.4)
    assert path.distance_between(10/21,14/21)==pytest.approx(.4)
    assert path.moves_between(10/21,14/21)
    np.testing.assert_allclose(path.pose_at(10/21).position,path.pose_at(14/21).position)


def setup_admission(tmp_path,profile,kind):
    runner,clock,sim=manual_runner(tmp_path,wall=False)
    states=np.full((80,80,80),FREE,np.uint8)
    if kind=='static':states[26,:,:]=OCCUPIED  # worldX=.3, outside old vertical swept body.
    runner.collider=FrozenVoxelCollider(states,[-1.,-1.,-1.],.05)
    runner.spec.max_sim_time=22.;runner.deadline=runner.epoch+22.;runner.spec.motion.speed=.5;runner.spec.motion.yaw_rate=math.pi/3
    runner.spec.collision_response='reject_whole_action_v1';runner.config=replace(runner.config,scheduling='overlap')
    runner.streaming=True;runner.capabilities={'continuous_takeoff_control_v1':True}
    request=dict(request_id='startup',anchor_id='anchor',reference_time_s=0.,state_ref=None,submitted_monotonic_s=clock(),deadline_monotonic_s=runner.deadline,motion_generation=0)
    runner.pending=dict(request=request);runner.delivered_anchors['anchor']=dict(anchor=SimpleNamespace(measurement_time_s=0.,motion_generation=0),sequence=0)
    runner._feedback=lambda *a,**k:None
    if kind=='dynamic':
        box=[[.3,.2,-.25],[.35,1.7,.25]]
        sim.obstacles=lambda a,b:[dict(id='horizontal_only',bounds_start=box,bounds_end=box)] if b>=10 and a<=14 else []
    event=dict(request_id='startup',request=request,created_monotonic_s=clock(),takeoff_control=platform.TakeoffControlReply.start('startup',profile).to_dict())
    runner._takeoff_event(event)
    return runner


@pytest.mark.parametrize('kind',['static','dynamic'])
def test_actual_common_full_preflight_catches_horizontal_leg_old_vertical_clear(tmp_path,kind):
    (tmp_path/'old').mkdir();(tmp_path/'new').mkdir()
    old=setup_admission(tmp_path/'old',OLD,kind);new=setup_admission(tmp_path/'new',ID,kind)
    assert old.takeoff is not None and old.active is not None
    assert new.takeoff is None and new.active is None and not new.segments
    assert new.events[-1]['reason']=='collision_proposal_refused'
    proposal=list(new._collision_proposals.values())[-1]
    assert proposal['static_collision' if kind=='static' else 'dynamic_collision']


def test_actual_runtime_execution_generates_lateral_IMU_from_executed_path(tmp_path):
    runner,clock,sim=manual_runner(tmp_path,wall=False);runner.spec.max_sim_time=22.;runner.deadline=runner.epoch+22.
    runner.collider=FrozenVoxelCollider(np.full((80,80,80),FREE,np.uint8),[-1.,-1.,-1.],.05)
    runner.imu=ImuRecorder(SyntheticImuConfig(synthesis='causal_delayed_centered_v2',accelerometer_noise_density=0,gyroscope_noise_density=0,accelerometer_random_walk=0,gyroscope_random_walk=0),0)
    path=platform.TakeoffPath(runner.pose,ID)
    # Standard manual_runner execution boundary, as existing collision takeoff tests:
    # admission is tested above; a real authority owns the accepted21s path here.
    runner.takeoff=platform.TakeoffAuthority(trajectory_id='t',command_id='c',start_monotonic_s=clock(),goal_monotonic_s=clock()+21.,lease_end_monotonic_s=clock()+22.,source_sequence=0,profile=ID)
    runner.segments=[_Segment(0.,21.,21.,path,'c')]
    runner.active=dict(command_id='c',trajectory_id='t',valid_until_monotonic_s=clock()+22.,nominal_end_monotonic_s=clock()+21.,end_monotonic_s=clock()+21.,remaining=[],capture_each=False)
    clock.sleep(21.);runner._advance(clock())
    assert runner.path_length==pytest.approx(2.4,abs=1e-6)
    np.testing.assert_allclose(runner.pose.position,[0.,.4,0.],atol=1e-8)
    times=np.array(runner.imu.times);poses=np.array(runner.imu.poses);rows=np.array(runner.imu.rows)
    np.testing.assert_allclose(poses[np.argmin(abs(times-12)),:3,3],[.2,.4,0.],atol=1e-8)
    indices=np.rint(rows[:,0]*100).astype(int);world_specific=np.einsum('nij,nj->ni',poses[indices,:3,:3],rows[:,4:])
    x=(rows[:,0]>10.1)&(rows[:,0]<13.9);z=(rows[:,0]>14.1)&(rows[:,0]<17.9)
    assert abs(world_specific[x,0]).max()>.1 and abs(world_specific[z,2]).max()>.1
    assert abs(world_specific[x,2]).max()<1e-6 and abs(world_specific[z,0]).max()<1e-6
