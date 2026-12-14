from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from reham.geometry import make_T
from reham.execution.contact import lift_clear
from reham.execution.intercept import InterceptScheduler
from reham.execution.contact_window import ContactWindow


def anchor(name, points, tilt=0.):
    pose = make_T(Rotation.from_euler("x", tilt, degrees=True).as_matrix(), np.zeros(3))
    cloud = np.asarray(points, float)
    return SimpleNamespace(anchor_id=name, state="SE3_POSE", points=cloud, collision_points=cloud,
                           live_points=cloud, measured_transform=pose, transform_at=lambda t: pose,
                           reference_points=(cloud-pose[:3, 3]) @ pose[:3, :3], current_time=0.,
                           center=cloud.mean(0), ever_moved=False, linear_velocity=np.zeros(3),
                           angular_velocity=np.zeros(3))


class Checker:
    def __init__(self, site_points, body):
        self.attached = None if site_points is None else SimpleNamespace(pts_site=np.asarray(site_points), oid=2)
        self.body = body
        self.pg, self.pr = np.array([0, 1, 2]), np.array([.002, .002, .002])
        self.scene = SimpleNamespace(table_z=-.5)
        self.point_clearance = lambda world, exclude, unknown: np.ones(len(world))

    def clearance(self, Q, **kw):
        return {}

    def world_points(self, Q, f):
        return np.array([self.body(q, f) for q in Q]), None


def rig(site_points=None, body=None, tilt=30., extras=(), z_bias=0.):
    a = anchor("part", [[.055, 0, 0], [.057, 0, 0]], tilt)
    body = body or (lambda q, f: np.array([[.3, 0, .2], [.2, 0, .1], [0, 0, q[2]]]))
    ck = Checker(site_points, body)
    identity = np.eye(3)
    rm = SimpleNamespace(limits=np.tile([-3., 3.], (9, 1)),
                         full_q=lambda Q,f: np.c_[Q, np.broadcast_to(f, len(Q)), -np.broadcast_to(f, len(Q))],
                         site_pose=lambda Q: (np.tile(identity,(len(Q),1,1)), Q[:,:3]+[0., 0., z_bias]),
                         points_world=lambda q,groups: body(q, q[-2])[2:][None],
                         points=SimpleNamespace(radius=ck.pr, group=ck.pg))
    h = SimpleNamespace(rm=rm, cm=SimpleNamespace(_dls=lambda q,R,p,last,lo,hi: np.c_[p, q[:,3:]]),
                        turbo_parts=set(), checker=ck,
                        motion=SimpleNamespace(_self_collision=lambda q:False, _contact_model=rm))
    rt = SimpleNamespace(h=h, frame=a, parts={"cert4d"}, tracks={a.anchor_id:a},
                         entities=[a, *extras], guarded_world_points=lambda ck,Q,f:ck.world_points(Q,f))
    scheduler = InterceptScheduler(rt)
    return a, scheduler


def command(skill, **params):
    return {"candidates":[dict(profile="contact", skill=skill, **params)]}


def execute(scheduler, following, finger=.02):
    return scheduler._contact_path(np.zeros(7), np.eye(3), np.zeros(3), 0., following, finger, "part")


def test_tilted_grasp_releases_at_actual_fitted_site_along_the_carrier_normal():
    a, sch = rig(z_bias=.002)
    calls = []
    original = sch.check_dynamic_q
    def traced(q, f, t, **kw):
        calls.append((q.copy(), t))
        return original(q, f, t, **kw)
    sch.check_dynamic_q = traced
    chain = [command("set_gripper", gripper="close"), command("move_relative", xyz_m=[0., 0., .025]),
             command("move_relative", xyz_m=[0., 0., .07])]
    assert execute(sch, chain) is None
    normal = a.measured_transform[:3, 2]
    assert calls[-2][0][:3] @ normal <= .015 < calls[-1][0][:3] @ normal
    assert calls[-1][0][2] == pytest.approx(.0175)
    assert calls[-1][1] == pytest.approx(1.30)
    assert calls[0][0][2] == 0.


@pytest.mark.parametrize("kind", ["static", "dynamic", "lost"])
def test_new_visual_grasp_geometry_blocks_a_nonfinger_sweep_before_detachment(kind):
    obstacle = anchor("neighbor", [[.055, 0., .023]])
    a, sch = rig(extras=([obstacle] if kind == "dynamic" else []))
    if kind == "static":
        sch.h.checker.point_clearance = lambda P, exclude, unknown: np.linalg.norm(P-obstacle.center, axis=1)-.006
    elif kind == "lost":
        sch.rt.has_unseen = True
        sch.rt.unseen_hit = lambda *args, extra_points=None: ({"anchor":"lost_neighbor"}
            if extra_points is not None and np.min(np.linalg.norm(extra_points-obstacle.center,axis=1)) < .009 else None)
    hit = execute(sch, [command("set_gripper", gripper="close"), command("move_relative", xyz_m=[0,0,.025])])
    assert hit["load_state"] == "held" and hit["step"] > 12
    assert hit["reason"] == ("static_collision" if kind == "static" else "dynamic_collision")
    assert hit["group"] == ("untracked_dynamic" if kind == "lost" else "payload")


def test_retaining_the_held_load_after_open_still_checks_a_native_payload_obstacle():
    a, sch = rig(site_points=[[.055,0,0]])
    def clearance(Q, **kw):
        return {"payload":np.where(Q[:,2] > .0045, -.001, .02)}
    sch.h.checker.clearance = clearance
    sch._static_witness = lambda *args: {}
    # The rim is high enough for the first upward stroke to still be bound.
    a.reference_points = np.array([[0,0,.05], [.1,.05,.05]])
    hit = execute(sch, [command("set_gripper", gripper="open"),
                        command("move_relative", xyz_m=[0,0,.012])])
    assert hit["reason"] == "static_collision" and hit["group"] == "payload" and hit["step"] > 8


def test_on_support_load_keeps_initial_opening_contact_but_rejects_new_finger_or_arm_contact():
    def fingers(q, f):
        # The gripper opens from 20 to 40 mm, the pad withdraws from a surface touching it at entry.
        return np.array([[.3, 0, .2], [.2, 0, .2], [.055 + f-.02, 0., 0.]])
    a, sch = rig(site_points=[[.055, 0, 0]], body=fingers)
    w = ContactWindow(sch,a)
    zero = np.zeros(7)
    w.opening(np.eye(3), zero[:3], zero, .02, 0.)
    assert w._released_against_robot(zero, .02, .0) is None
    assert w._released_against_robot(zero, .04, .4) is None
    assert w._released_against_robot(zero, .02, .45)["group"] == "finger"
    sch.h.checker.body = lambda q,f: np.array([[.055,0,0], [.2,0,.2], [.2,0,.2]])
    assert w._released_against_robot(zero, .04, .45)["group"] == "arm"
    sch.h.checker.body = fingers
    # A fresh sphere whose initial gap was safe cannot acquire a new finger exemption.
    w = ContactWindow(sch,a)
    w.opening(np.eye(3), zero[:3], zero, .04, 0.)
    assert w._released_against_robot(zero, .02, .5)["group"] == "finger"


def test_preexisting_support_contact_requires_local_face_and_nondecreasing_separation():
    x,y = np.mgrid[-.02:.021:.0025,-.02:.021:.0025]
    plane = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    deck = anchor("support",plane)
    a, sch = rig()
    w = ContactWindow(sch,a)
    w.support, w.support_at_grip, w.source_samples = deck, np.eye(4), np.array([[0.,0.,.002]])
    need=.011
    assert w._original_support(sch._surface(deck), np.array([[0.,0.,.004]]), .1, need)
    assert not w._original_support(sch._surface(deck), np.array([[0.,0.,.003]]), .2, need)
    assert w._original_support(sch._surface(deck), np.array([[0.,0.,.013]]), .3, need)
    assert not w._original_support(sch._surface(deck), np.array([[0.,0.,.005]]), .4, need)
    w.previous_support_load = None
    lip = anchor("lip", np.vstack((plane, [[0,0,.006], [0.,0.,.008]])))
    w.support_faces.clear()
    assert not w._original_support(sch._surface(lip), np.array([[0.,0.,.004]]), .1, need)


def test_close_latch_advects_site_and_rotates_measured_normal_about_carrier_center():
    R = Rotation.from_euler("y", .5).as_matrix()
    latch=dict(site=np.array([.04,0,0]), center=np.zeros(3), omega=np.array([0.,.5,0.]),
               v=np.array([0.,.03,0.]), normal=np.array([0.,0.,1.]), time=2.)
    expected = latch["v"] + R @ latch["site"]
    assert not lift_clear(latch, expected+.0149*R[:,2],3.)
    assert lift_clear(latch, expected+.0151*R[:,2],3.)


def test_pending_opening_keeps_last_observed_material_site_in_a_later_batch():
    a, sch = rig(site_points=None)
    # The hand is already 40 mm higher when another batch starts.
    probe = SimpleNamespace(carrier=a, carrier_start=a.measured_transform, site=np.zeros(3),
                            local=np.array([[.055, 0, 0]]), rotation=np.eye(3),
                            initial_finger_points=np.array([[.055, 0., 0.]]))
    sch.rt.opening_load = probe
    sch.rt.payload_local = probe.local.copy()
    sch.h.checker.body = lambda q, finger: np.array([[.055, 0, 0], [.2, 0, .2], [.055, 0, .04]])
    w = ContactWindow(sch, a)
    q = np.zeros(7)
    q[2] = .04
    hit = w.check(np.eye(3), q[:3], q, .04, 2., 2.)
    assert hit["reason"] == "released_payload_clearance" and hit["group"] == "arm"


def test_preexisting_palm_clearance_allows_stationary_open_but_rejects_approaching_or_colliding_palm():
    def body_fn(q, f):
        return np.array([[.3, 0., .2], [.055, 0., q[2]], [.055 + f - .02, 0., 0.]])

    a, sch = rig(site_points=[[.055, 0., 0.]], body=body_fn)
    w = ContactWindow(sch, a)
    q0 = np.zeros(7)
    # pr[1] = 0.002 -> need = 0.012 m, native threshold = 0.007 m; start at 0.0114 m (0.6 mm below 10 mm margin).
    q0[2] = .0114
    w.opening(np.eye(3), np.zeros(3), q0, .02, 0.)
    assert w._released_against_robot(q0, .02, 0.) is None
    assert w._released_against_robot(q0, .04, .2) is None
    # Moving the palm closer into the released payload must still be rejected.
    q_closer = q0.copy()
    q_closer[2] = .0100
    assert w._released_against_robot(q_closer, .04, .3)["group"] == "palm"
    # Starting below the 5 mm physical palm margin must still be rejected immediately.
    w_low = ContactWindow(sch, a)
    q_low = np.zeros(7)
    q_low[2] = .0060
    w_low.opening(np.eye(3), np.zeros(3), q_low, .02, 0.)
    assert w_low._released_against_robot(q_low, .02, 0.)["group"] == "palm"
