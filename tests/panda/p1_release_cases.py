"""P1-B. Replay the motor, camera and map boundaries with calibrated observations."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from reham.robots.panda.harness import Harness
from reham.robots.panda.robot_model import RobotModel
from reham.execution.motion import Attached, Checker
from reham.world.scene import FREE, ObjectModel, SceneMap
from reham.robots.panda.sim_iface import Frame, HEAD_CAMERA, WRIST_CAMERA, SimRobot
from reham.robots.panda.servo import PandaServo
from .servo import _turbo_servo


def release_rig(jump=False):
    m = _turbo_servo(finger=.0037, jump_at=1 if jump else None)
    rb = m.rb
    rb.dt_s = SimRobot.dt_s
    h = Harness.__new__(Harness)
    h.__dict__.update(m.h.__dict__)
    h.placement = "reham_dyna"
    m.h, h.rb, h.motion = h, rb, m
    rb.position[2] = .1
    original_q = rb.q
    def q():
        v = original_q()
        v[1] = rb.position[0]
        v[7:9] = [rb.finger/2, -rb.finger/2]
        return v
    rb.q = q
    h.table_z = 0.
    h.scene = SceneMap([-.09, -.05, .04], [.1, .05, .17], res=.005, table_z=0.)
    # The underside was directly observed before the opaque wall entered the view.
    h.scene.state[:,:,h.scene.layer(.083)] = FREE
    h.ucs_r1, h.swept, h.recorder = False, [], None
    h.gripper_geom = dict(pad_inner_open=.04, pad_y=.01, pad_z=[-.005,.012])
    rm = h.rm
    rm.root_p = [-1.,0.,0.]
    rm.points = SimpleNamespace(local=[np.array([[-.055,0.,0.],[-.04,0.,0.]])],
                                group=np.array([0,1]),radius=np.zeros(2))
    rm.full_q = RobotModel.full_q.__get__(rm)
    rm.site_pose = lambda q, *args: (np.tile(np.eye(3), (len(q),1,1)),
                                       np.column_stack((q[:,1],np.zeros(len(q)),q[:,0])))
    rm.fk = lambda q: tuple(x[:,None] for x in rm.site_pose(q))
    rm.points_world = lambda q, groups: rm.site_pose(q)[1][:,None,:] + rm.points.local[0]
    h.held, h.held_width, h.id_map = 1, rb.finger, {"load":1}
    pts = np.array([[x,y,z] for x in np.arange(0,.061,.004) for y in (-.004,0.,.004)
                    for z in (.004,.008)])
    obj = ObjectModel(1,"load","load","payload",0.,held=True)
    obj.set_points(pts + rb.position)
    h.objects = {1:obj}
    h.checker = Checker(rm,h.scene,h.objects)
    h.checker.attached = Attached(1,pts,.004,pts.copy(),np.array([0.,0.,1.]))
    h.log = lambda *a, **kw: None
    m._contact_model = rm
    m._held_radius = .12
    m.gap_floor, m.gripper_command = .0037, "close"
    for attr in ("_contact_clearances","_contact_checker","_detach","_refresh"):
        delattr(m, attr)
    # Camera looking down. A horizontal wall patch 8 mm above the distal load
    # occludes its silhouette there. The opaque wrist covers the proximal portion.
    def capture(name):
        H = 96
        K = np.array([[220.,0.,48.],[0.,220.,48.],[0.,0.,1.]])
        T = np.diag([1.,-1.,-1.,1.])
        T[:3,3] = [.037,0.,.34]
        mask = np.ones((H,H),bool)
        z = np.full((H,H),.08)
        y,x = np.mgrid[:H,:H]
        wall = ((x-70)**2 + (y-48)**2) < 6**2
        if jump:
            # A real connected 16+ sample fragment at the pads is visible while the
            # remaining outboard material is occluded. P0 can replace the full load.
            visible_load = (x >= 14) & (x <= 36) & (abs(y-48) <= 7)
            mask[visible_load] = False
            z[visible_load] = .34-.104
        mask[wall] = False
        z[wall] = .34-.116
        return Frame(name,np.zeros((H,H,3),np.uint8),z,K,T,mask,rb.steps,rb.q())
    rb.capture = capture
    return m


def blocked_open(m):
    rb = m.rb
    old_step = rb.step
    def opening_step(*a, **kw):
        old_step(*a, **kw)
        rb.finger = .00402
    rb.step = opening_step
    result = m._contact(dict(skill="set_gripper",gripper="open"),*rb.eef_pose(),"load")
    assert result[:2] == (False,"wrist_force_jump") and rb.steps == 1


@pytest.mark.parametrize("pending",[False,True],ids=["held","unconfirmed"])
@pytest.mark.parametrize("skill",["contact","wait"])
def test_release_capture_observe_carve_and_payload_only_collision(pending,skill):
    m = release_rig(jump=pending)
    h, rb = m.h, m.rb
    before = h.checker.attached.pts_site.copy()
    if pending:
        blocked_open(m)
        # Enough change to trigger the old shape replacement, without separation.
        rb.finger = .0102
        assert m._gap_event(rb.finger) is None
    rb.steps += 1
    frames = [h.capture(cam) for cam in (HEAD_CAMERA, WRIST_CAMERA)]
    if pending:
        fragment = m._pad_component(*rb.eef_pose(), rb.finger, frames=frames)
        assert len(fragment) >= 16 and fragment[:,0].max() < .035
        assert all("held_mask" not in f.meta and "held_box" not in f.meta for f in frames)
    carved = []
    raw_carve = h.scene.carve_points
    def record_carve(pts,radius):
        carved.append(pts.copy())
        return raw_carve(pts,radius)
    h.scene.carve_points = record_carve
    m.observe(*frames)
    distal = rb.position + [.06,0.,.008]
    assert len(h.scene.cloud) and cKDTree(h.scene.cloud).query(distal + [0.,0.,.008])[0] < .003
    if pending:
        np.testing.assert_array_equal(h.checker.attached.pts_site,before)
        assert all(np.max(row[:,0]) < 0. for row in carved)
        assert all("held_mask" not in f.meta and "held_box" not in f.meta for f in frames)
    ck = m._contact_checker()
    rows = m._contact_clearances(ck,(1,),rb.q()[:7],rb.finger/2)
    assert rows["palm"][0] > .03 and rows["payload"][0] == pytest.approx(.006,abs=.001)
    rb.jump_at = None
    step = rb.steps
    if skill == "contact":
        ok,why,hit = m._contact(dict(skill="move_to_pose"), np.eye(3), rb.position+[0,0,.02],"load")
    else:
        # A hold with residual actuator velocity predicts 6 mm inward.
        predict = m._contact_predictor
        m._contact_predictor = lambda q,p: lambda d: predict(q,p)(d)+np.r_[.006,np.zeros(6)]
        ok,why,hit = m._contact(dict(skill="wait",max_steps=1),*rb.eef_pose(),"load")
    assert (ok,why,hit.get("body"),rb.steps-step) == (False,"obstacle_clearance","payload",0)


@pytest.mark.parametrize("proof",["occluded","seen_free","left_at_release"])
def test_static_release_requires_positive_separation(proof):
    m = release_rig(jump=True)
    h,rb = m.h,m.rb
    att = h.checker.attached
    local = att.pts_site.copy()
    origin = rb.position.copy()
    blocked_open(m)
    rb.finger = .078
    assert m._gap_event(rb.finger) is None
    assert h.checker.attached is att
    rb.steps += 1
    if proof == "left_at_release":
        rb.position[0] += .030
    frames = [h.capture(cam) for cam in (HEAD_CAMERA,WRIST_CAMERA)]
    for f in frames:
        if proof == "seen_free":
            f.depth[:], f.robot_mask[:] = .45,False
        elif proof == "left_at_release":
            f.depth[:], f.robot_mask[:] = .07,True
            uv,z = f.project(origin + local)
            u,v = np.floor(uv).astype(int).T
            f.robot_mask[v,u], f.depth[v,u] = False,z
        else:
            f.robot_mask[:] = True
    m.observe(*frames)
    if proof == "occluded":
        assert h.checker.attached is att and h.held == 1
        assert m.release_machine.state == "RELEASE_UNCONFIRMED"
    else:
        assert h.checker.attached is None and h.held is None


def test_contact_checker_keeps_unlabelled_wall_next_to_grasp_component():
    m = release_rig()
    h = m.h
    h.held = h.checker.attached = None
    h.objects.clear()
    m.frames = (h.capture(HEAD_CAMERA),h.capture(WRIST_CAMERA))
    pad = np.array([[0.,0.,.11],[0.,.002,.11],[0.,-.002,.11]])
    m._pad_component = lambda *a,**kw: pad
    wall = pad+[.004,0,0]
    h.scene.add_surface(wall)
    ck = m._contact_checker()
    assert ck.near.distance(wall[:1],(),free_near=ck.free_near,unknown=False)[0] <= 0.


def test_retreat_exemption_uses_known_pad_material_pair_only():
    from reham.execution.payload import OpeningPadContacts
    material = np.array([[-.0001,0.,.1]])
    fingers = np.array([[.002,0.,.1],[.020,0.,.1]])
    radii = np.array([.002,.002])
    exemptions = OpeningPadContacts(fingers,radii,material,[True,True])
    scene = SceneMap([-.02,-.02,.07],[.05,.02,.13],res=.005)
    scene.add_surface(material)
    fingers[0,0] += .001
    assert exemptions.clearance(scene,fingers,radii)[0] >= .003
    # The identical material sample approached by a different finger is still guarded.
    crossed = fingers.copy()
    crossed[1] = [.001,0.,.1]
    assert exemptions.clearance(scene,crossed,radii)[0] <= 0.
    # An unlabelled adjacent wall less than 1 mm from the sample is independently guarded.
    scene.add_surface(material + [.0007,0.,0.])
    assert exemptions.clearance(scene,fingers,radii)[0] < .003
