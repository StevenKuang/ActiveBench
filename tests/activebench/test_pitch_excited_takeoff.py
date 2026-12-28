"""Pitch-only excitation with genuine admission, physical path and generated IMU."""
from dataclasses import replace
import math
from types import SimpleNamespace
import numpy as np
import pytest
from activebench import realtime_takeoff as takeoff
from activebench.collision import FREE,OCCUPIED,FrozenVoxelCollider
from activebench.common.camera import CameraPose
from activebench.imu import ImuRecorder,SyntheticImuConfig
from activebench.realtime_runner import _Segment
from test_collision_runtime import manual_runner

ID='vertical_cycle_100_040_pitch10_21s_cw_v1';OLD='vertical_cycle_100_040_4s_cw_v1'
FIELDS={'pitch_offset_rad','pitch_rate_rad_s','pitch_acceleration_rad_s2'}


def test_exact_tall_state_geometry_yaw_and_new_port_parity():
    # parity with the method's port of the catalog; skipped where the method package is absent
    port=pytest.importorskip('raum.ports.realtime_takeoff')
    new,old,other=takeoff.get_profile(ID),takeoff.get_profile(OLD),port.get_profile(ID)
    assert new.to_dict()==other.to_dict()
    assert new.height_knots==old.height_knots and new.duration_s==21.
    assert new.total_vertical_travel_m==old.total_vertical_travel_m==2.8
    assert new.peak_pitch_rate==pytest.approx(math.radians(9.375))
    for t in np.linspace(0,21,169):
        state=new.state(t);assert state==other.state(t)
        assert {k:v for k,v in state.items() if k not in FIELDS}==old.state(t)
    for t,value in [(0,0),(10,0),(12,10),(14,0),(16,-10),(18,0),(21,0)]:
        assert math.degrees(new.state(t)['pitch_offset_rad'])==pytest.approx(value)


def test_pitch_derivatives_C2_and_finite_rate_contract():
    profile=takeoff.get_profile(ID);h=1e-4
    for t in np.linspace(.01,20.99,171):
        s=profile.state(t);left,right=profile.state(t-h),profile.state(t+h)
        assert all(math.isfinite(s[k]) for k in FIELDS)
        assert (right['pitch_offset_rad']-left['pitch_offset_rad'])/(2*h)==pytest.approx(s['pitch_rate_rad_s'],abs=1e-8)
        assert (right['pitch_rate_rad_s']-left['pitch_rate_rad_s'])/(2*h)==pytest.approx(s['pitch_acceleration_rad_s2'],abs=1e-8)
        assert abs(s['pitch_rate_rad_s'])<=math.radians(9.375)+1e-12
        assert abs(s['pitch_acceleration_rad_s2'])<=math.radians(14.4337568)+1e-10
    for t in [10,12,14,16,18]:
        s=profile.state(t);assert s['pitch_rate_rad_s']==pytest.approx(0,abs=1e-12);assert s['pitch_acceleration_rad_s2']==pytest.approx(0,abs=1e-12)


def test_takeoff_path_keeps_positions_yaw_and_adds_to_real_start_pitch():
    start=CameraPose.from_xyz_yaw_pitch([2.,3.,4.],yaw=.6,pitch=.12)
    new,old=takeoff.TakeoffPath(start,ID),takeoff.TakeoffPath(start,OLD)
    for f in np.linspace(0,1,85):
        a,b=new.pose_at(f),old.pose_at(f)
        np.testing.assert_array_equal(a.position,b.position);assert a.yaw==b.yaw
        assert a.pitch==pytest.approx(start.pitch+takeoff.get_profile(ID).state(f*21)['pitch_offset_rad'])
    assert new.distance_between(0,1)==old.distance_between(0,1)==pytest.approx(2.8)
    assert new.pose_at(1).pitch==pytest.approx(start.pitch)


def admission(tmp_path,profile,*,rate=60.,start_pitch=0.,ceiling=False,race=False):
    runner,clock,sim=manual_runner(tmp_path,wall=False);runner.spec.max_sim_time=22.;runner.deadline=runner.epoch+22.
    runner.pose=CameraPose.from_xyz_yaw_pitch([0.,0.,0.],pitch=math.radians(start_pitch));runner._initial_pose=runner.pose.copy()
    states=np.full((80,80,80),FREE,np.uint8)
    if ceiling:states[:,42:,:]=OCCUPIED  # y=1.1, same sphere collision for both paths.
    runner.collider=FrozenVoxelCollider(states,[-1.,-1.,-1.],.05)
    runner.spec.motion.speed=.5;runner.spec.motion.yaw_rate=math.pi/3;runner.spec.motion.pitch_rate=math.radians(rate);runner.spec.motion.pitch_range=(math.radians(-90),math.radians(25))
    runner.spec.collision_response='reject_whole_action_v1';runner.config=replace(runner.config,scheduling='overlap');runner.streaming=True;runner.capabilities={'continuous_takeoff_control_v1':True}
    request=dict(request_id='startup',anchor_id='anchor',reference_time_s=0.,state_ref=None,submitted_monotonic_s=clock(),deadline_monotonic_s=runner.deadline,motion_generation=0)
    runner.pending=dict(request=request);runner.delivered_anchors['anchor']=dict(anchor=SimpleNamespace(measurement_time_s=0.,motion_generation=0),sequence=0)
    def feedback(event,*args,**kwargs):
        if race and event=='command_accepted':runner.spec.motion.pitch_rate=math.radians(1.)
    runner._feedback=feedback
    event=dict(request_id='startup',request=request,created_monotonic_s=clock(),takeoff_control=takeoff.TakeoffControlReply.start('startup',profile).to_dict())
    runner._takeoff_event(event);return runner


@pytest.mark.parametrize('rate,accepted',[(9.374,False),(9.375,True)])
def test_actual_pitch_rate_threshold_does_not_change_old_tall(tmp_path,rate,accepted):
    (tmp_path/'old').mkdir();(tmp_path/'new').mkdir()
    old=admission(tmp_path/'old',OLD,rate=rate);new=admission(tmp_path/'new',ID,rate=rate)
    assert old.takeoff is not None
    assert (new.takeoff is not None)==accepted
    if not accepted:assert new.events[-1]['reason']=='takeoff_pitch_rate_incompatible' and not new.segments


def test_actual_start_pitch_range_rejects_without_clamp_old_unchanged(tmp_path):
    (tmp_path/'old').mkdir();(tmp_path/'new').mkdir()
    assert admission(tmp_path/'old',OLD,start_pitch=20).takeoff is not None
    runner=admission(tmp_path/'new',ID,start_pitch=20)
    assert runner.takeoff is None and not runner.segments
    assert runner.events[-1]['reason']=='takeoff_pitch_range_incompatible'
    assert runner.pose.pitch==pytest.approx(math.radians(20))


def test_final_start_rechecks_actual_pitch_cap_after_acceptance_race(tmp_path):
    runner=admission(tmp_path,ID,race=True)
    assert runner.takeoff is None and runner.active is None and not runner.segments
    assert runner.events[-1]['reason']=='takeoff_pitch_rate_incompatible'


@pytest.mark.parametrize('ceiling',[False,True])
def test_unchanged_position_sweep_preserves_common_collision_outcome(tmp_path,ceiling):
    (tmp_path/'old').mkdir();(tmp_path/'new').mkdir()
    old=admission(tmp_path/'old',OLD,ceiling=ceiling);new=admission(tmp_path/'new',ID,ceiling=ceiling)
    assert (old.takeoff is not None)==(new.takeoff is not None)==(not ceiling)
    if ceiling:
        assert old.events[-1]['reason']==new.events[-1]['reason']=='collision_proposal_refused'


def execute(tmp_path,profile):
    runner,clock,_=manual_runner(tmp_path,wall=False);runner.spec.max_sim_time=22.;runner.deadline=runner.epoch+22.
    runner.collider=FrozenVoxelCollider(np.full((80,80,80),FREE,np.uint8),[-1.,-1.,-1.],.05)
    runner.imu=ImuRecorder(SyntheticImuConfig(synthesis='causal_delayed_centered_v2',accelerometer_noise_density=0,gyroscope_noise_density=0,accelerometer_random_walk=0,gyroscope_random_walk=0),0)
    path=takeoff.TakeoffPath(runner.pose,profile)
    runner.takeoff=takeoff.TakeoffAuthority(trajectory_id='t',command_id='c',start_monotonic_s=clock(),goal_monotonic_s=clock()+21.,lease_end_monotonic_s=clock()+22.,source_sequence=0,profile=profile)
    runner.segments=[_Segment(0.,21.,21.,path,'c')];runner.active=dict(command_id='c',trajectory_id='t',valid_until_monotonic_s=clock()+22.,nominal_end_monotonic_s=clock()+21.,end_monotonic_s=clock()+21.,remaining=[],capture_each=False)
    clock.sleep(21.);runner._advance(clock());return runner


def test_executed_full_rotation_generates_real_3D_IMU_without_lateral_motion(tmp_path):
    (tmp_path/'old').mkdir();(tmp_path/'new').mkdir();old,new=execute(tmp_path/'old',OLD),execute(tmp_path/'new',ID)
    A,B=np.array(old.imu.poses),np.array(new.imu.poses)
    np.testing.assert_array_equal(A[:,:3,3],B[:,:3,3]);assert new.path_length==old.path_length==pytest.approx(2.8,abs=1e-6)
    rows=np.array(new.imu.rows);previous=np.array(old.imu.rows)
    assert np.isfinite(rows).all() and np.max(abs(rows[:,1]))>.1 and np.max(abs(rows[:,2]))>.1 and np.max(abs(rows[:,3]))>.01
    assert np.max(abs(previous[:,1]))<1e-8 and np.max(abs(previous[:,3]))<1e-8
    indices=np.rint(rows[:,0]*100).astype(int);world=np.einsum('nij,nj->ni',B[indices,:3,:3],rows[:,4:])
    np.testing.assert_allclose(world[:,[0,2]],0,atol=1e-7)
    assert new.pose.pitch==pytest.approx(0,abs=1e-12)
