"""CPU native Panda actuation and FK for pre-command grasp-volume checks."""
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from scipy.spatial import cKDTree

from reham.execution.contact import MovingFrameSegment
from reham.robots.panda.finger_drive import actuator_bounds as native_slide_bounds
from reham.execution.finger import finger_volumes
from reham.execution.intercept import InterceptScheduler
from reham.world.tracker import TrackedAnchor, SE3_POSE
from reham.robots.panda.robot_model import RobotModel
from .test_reham_dyna_contact import servo


@pytest.fixture(scope='module')
def panda():
    from robosuite.models.grippers import PandaGripper
    from robosuite.models.robots import Panda
    arm,gripper=Panda(idn=0),PandaGripper(idn=0)
    arm.add_gripper(gripper)
    model=mujoco.MjModel.from_xml_string(arm.get_xml())
    # Test free motor travel and purely geometric obstacles without contact impulses.
    model.opt.gravity[:]=0
    model.dof_armature[:7]=1.e10  # Fixed-arm fixture; leave both native slide dynamics untouched.
    data=mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    rm=RobotModel(model,data)
    model.geom_contype[:]=0
    model.geom_conaffinity[:]=0
    return rm,gripper


@pytest.mark.parametrize('direction',[-1.,1.])
def test_actual_motor_and_finger_surface_enter_an_independent_obstacle_before_old_guard(panda,direction):
    rm,gripper=panda
    m=rm.m
    d=mujoco.MjData(m)
    d.qpos[rm.qpos_adr[:7]]=[0.,-.3,0.,-2.,0.,1.7,.8]
    start,width_target=(.018,.028) if direction<0 else (.018,.008)
    d.qpos[-2:]=[start,-start]
    d.qvel[-2:]=[-.08*direction,.08*direction]
    ctrl_range=m.actuator_ctrlrange[-2:]
    bias,scale=ctrl_range.mean(1),np.diff(ctrl_range,axis=1).ravel()*.5
    gripper.current_action=(np.array([width_target,-width_target])-bias)/scale
    rb=SimpleNamespace(m=m,robot=SimpleNamespace(gripper=gripper),q=lambda:d.qpos.copy(),joint_vel=lambda:d.qvel.copy())
    q0=rb.q()
    state=gripper.current_action.copy()
    lo,hi=native_slide_bounds(rb,direction,.05)
    np.testing.assert_array_equal(state,gripper.current_action)
    actual=[]
    for _ in range(25):
        d.ctrl[-2:]=bias+scale*gripper.format_action(np.array([direction]))
        mujoco.mj_step(m,d)
        actual.append(d.qpos.copy())
    path=np.array(actual)
    assert (lo<=path[:,-2:]+1e-8).all() and (hi>=path[:,-2:]-1e-8).all()
    assert abs(path[-1,-2]-start)>.002
    q1=path[-1]
    # Locate a real robot sample whose native margin is clear before and
    # breached after this command. Both tests use the two full finger meshes.
    clouds=rm.points_world(np.array([q0,q1]),groups=(2,))
    base_r=rm.points.radius[rm.points.group==2]
    axis=clouds[1]-clouds[0]
    axis/=np.maximum(np.linalg.norm(axis,axis=1,keepdims=True),1e-12)
    probes=clouds[0]+axis*(base_r[:,None]+.008)
    before=cKDTree(clouds[0]).query(probes)[0]-base_r-.007
    after=cKDTree(clouds[1]).query(probes)[0]-base_r-.007
    ids=np.flatnonzero((before>.0005)&(after<-.0005))
    assert len(ids)
    witness=probes[ids[0]]
    a=TrackedAnchor('object',state=SE3_POSE,points=witness[None],ever_moved=True)
    target=TrackedAnchor('goal',state=SE3_POSE,points=np.array([[3.,3.,3.]]),ever_moved=True)
    rt=SimpleNamespace(has_unseen=False,entities=[a],parts={'cert4d'},h=SimpleNamespace(checker=None))
    scheduler=InterceptScheduler(rt)
    covers=list(finger_volumes(rm,q0,q1[:7],lo,hi))
    hits=[scheduler.check_finger_volume(pts,radii,t*.05,.0125,target) for t,pts,radii,_ in covers]
    assert any(hit and hit['anchor']=='object' and hit['group']=='finger' for hit in hits)
    # Exercise the ordinary segment entry with the same measured motor memory
    # and robot geometry. Its normal full-body endpoint check alone returned clear.
    motion,_ = servo()
    motion.rb.q = lambda:q0.copy()
    measured_velocity = np.r_[np.zeros(7),-.08*direction,.08*direction]
    motion.rb.joint_vel = lambda:measured_velocity.copy()
    motion.rb.robot, motion.rb.m = rb.robot, rm.m
    motion.rb.finger_bounds = lambda grip, dt: native_slide_bounds(motion.rb, grip, dt)
    motion.rb.robot.gripper.current_action = state.copy()
    motion.h.rm = rm
    motion.runtime.entities = [a]
    motion.runtime.has_unseen = False
    motion.runtime.frame = target
    motion.runtime.scheduler = scheduler
    motion._retreat = lambda result,name:result
    motion._brake_posture = lambda q,limits,base,*args,**kwargs:base
    ck=SimpleNamespace(attached=None,scene=SimpleNamespace(table_z=None),
                       near=SimpleNamespace(distance=lambda pts,*args,**kwargs:np.ones(len(pts))))
    motion._contact_checker = lambda:ck
    ok,reason,detail=motion._contact(dict(skill='set_gripper',gripper='open' if direction<0 else 'close',max_steps=1),
                                     *motion.rb.eef_pose(),'goal')
    assert not ok and reason=='dynamic_obstacle_clearance' and detail['phase']=='finger_sweep'
    assert motion.rb.steps == 0

    # The named finger contact itself is still legal, with the same geometry.
    assert all(scheduler.check_finger_volume(pts,radii,t*.05,.0125,a) is None for t,pts,radii,_ in covers)


def test_motionless_scene_skips_finger_preview_and_preserves_base_certificate():
    motion,calls=servo()
    motion.runtime.entities=[]
    frame=MovingFrameSegment(motion)
    assert frame.check_command(motion.rb.q(),motion.rb.q()[:7],1.,.05,None) is None
    assert len(calls)==1


def test_held_payload_remains_in_command_check_and_after_unbind_a_former_target_is_an_obstacle():
    motion,_=servo()
    motion.runtime.entities=[object()]
    motion.runtime.check_dynamic_q=lambda *args,**kwargs:dict(group='payload',anchor='independent')
    frame=MovingFrameSegment(motion)
    reason,hit=frame.check_command(motion.rb.q(),motion.rb.q()[:7],-1.,.05,None)
    assert reason=='dynamic_obstacle_clearance' and hit['group']=='payload' and motion.rb.steps==0
    at=np.array([[0.,0.,1.]])
    goal=TrackedAnchor('goal',state=SE3_POSE,points=at,live_points=at,ever_moved=True)
    other=TrackedAnchor('released load',state=SE3_POSE,points=at,live_points=at,independent_release=True)
    rt=SimpleNamespace(has_unseen=False,entities=[goal],parts={'cert4d'},h=SimpleNamespace(checker=None))
    scheduler=InterceptScheduler(rt)
    assert scheduler.check_finger_volume(at,np.array([.002]),.025,.0125,goal) is None
    assert scheduler.check_finger_volume(at,np.array([.002]),.025,.0125,None)['anchor']=='goal'
    rt.entities=[goal,other]
    assert scheduler.check_finger_volume(at,np.array([.002]),.025,.0125,goal)['anchor']=='released load'


def test_static_independent_wall_inside_swept_volume_survives_material_exception():
    from reham.world.scene import SceneMap, NearField
    from reham.execution.finger import static_fingers
    scene=SceneMap(np.full(3,-.2),np.full(3,.2),res=.005)
    named=np.array([[0.,0.,0.]])
    independent=np.array([[.009,0.,0.]])
    scene.cloud=np.r_[named,independent]
    scene.cloud_version+=1
    ck=SimpleNamespace(scene=scene,near=NearField(lambda:scene,{}),attached=None)
    anchor=TrackedAnchor('goal',state=SE3_POSE,points=named,live_points=named)
    point=np.array([[.011,0.,0.]])
    hit=static_fingers(ck,point,np.array([.002]),np.array([.001]),anchor,0.)
    assert hit['group']=='finger'
    np.testing.assert_allclose(hit['nearest_surface_m'],independent[0])
    far=point+.04
    assert static_fingers(ck,far,np.array([.002]),np.array([.001]),anchor,0.) is None


def test_each_asymmetric_jaw_and_inertial_reversal_are_bounded(panda):
    rm,gripper=panda
    m=rm.m
    data=mujoco.MjData(m)
    data.qpos[rm.qpos_adr]=[0,-.3,0,-2.,0,1.7,.8,.012,-.025]
    data.qvel[-2:]=[.09,-.06]
    gripper.current_action=np.array([.45,-.5])
    rb=SimpleNamespace(m=m,robot=SimpleNamespace(gripper=gripper),q=lambda:data.qpos.copy(),
                       joint_vel=lambda:data.qvel.copy())
    previous=data.qpos[-2:].copy()
    lo,hi=native_slide_bounds(rb,1.,.05)
    ranges=m.actuator_ctrlrange[-2:]
    bias,span=ranges.mean(axis=1),np.diff(ranges,axis=1).ravel()*.5
    for _ in range(25):
        data.ctrl[-2:]=bias+span*gripper.format_action(np.array([1.]))
        mujoco.mj_step(m,data)
        assert np.all(data.qpos[-2:]>=lo-1.e-8) and np.all(data.qpos[-2:]<=hi+1.e-8)
    assert data.qpos[-2]>previous[0]  # close command while the left native motor still opens


def test_two_ms_refinement_can_certify_a_moving_neighbor_without_relabeling_it():
    # A tangentially moving surface stays outside the 7 mm native point guard.
    # A scalar half-control-tick speed bound initially intersects the fingers.
    obstacle=TrackedAnchor('independent',state=SE3_POSE,points=np.array([[.0094,0.,0.]]),
                           linear_velocity=np.array([0.,.08,0.]),ever_moved=True)
    rt=SimpleNamespace(has_unseen=False,entities=[obstacle],parts={'cert4d'},h=SimpleNamespace(checker=None))
    scheduler=InterceptScheduler(rt)
    fingers=np.array([[0.,0.,0.]])
    radii=np.array([.002])
    assert scheduler.check_finger_volume(fingers,radii,.0125,.0125,None)['anchor']=='independent'
    for k in range(25):
        assert scheduler.check_finger_volume(fingers,radii,(k+.5)*.002,.001,None) is None


def test_swept_fingers_keep_the_native_lost_obstacle_separation():
    from .material_rig import PandaRuntime
    rt = PandaRuntime(SimpleNamespace(dyna_parts={"cert4d"}))
    rt.lost["neighbor"] = SimpleNamespace(points=np.zeros((1, 3)), current_time=0.,
                                          linear_velocity=np.zeros(3))
    radius = np.array([.002])
    # A fresh observation's uncertainty box extends to x=20 mm. The measured
    # 2 mm fingertip sphere must leave another 10 mm around the unseen surface.
    for x, expected_hit in ((.031, True), (.033, False)):
        point = np.array([[x, 0., 0.]])
        hit = rt.unseen_hit(None, None, None, 0., 0., swept_fingers=(point, radius))
        assert (hit is not None) == expected_hit


def test_releasing_preloaded_native_jaws_can_expand_while_pd_target_is_still_inward(panda):
    model, gripper = panda
    m = model.m
    # Native encoder/drive state at a squeezed grasp. A compliant object pushes
    # outwards on both pads as the first open action relaxes the motor torque.
    data = mujoco.MjData(m)
    data.qpos[model.qpos_adr] = [0., -.3, 0., -2., 0., 1.7, .8, .01327, -.01327]
    initial = data.qpos[-2:].copy()
    ranges = m.actuator_ctrlrange[-2:]
    bias, scale = ranges.mean(axis=1), np.diff(ranges, axis=1).ravel() / 2
    gripper.current_action = np.array([-1., 1.])
    start_control = bias + scale * gripper.current_action
    preload = m.actuator_gainprm[-2:, 0] * (initial - start_control)
    rb = SimpleNamespace(m=m, robot=SimpleNamespace(gripper=gripper), q=lambda:data.qpos.copy(),
                         joint_vel=lambda:data.qvel.copy())
    lo, hi = native_slide_bounds(rb, -1., .05)
    for _ in range(25):
        data.ctrl[-2:] = bias + scale * gripper.format_action(np.array([-1.]))
        data.qfrc_applied[-2:] = preload - 3000 * (data.qpos[-2:] - initial)
        mujoco.mj_step(m, data)
        assert np.all(data.qpos[-2:] >= lo) and np.all(data.qpos[-2:] <= hi)
    assert data.ctrl[-2] < initial[0]
    assert data.qpos[-2] > initial[0] + .0001
