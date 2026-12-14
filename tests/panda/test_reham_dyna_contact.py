from types import SimpleNamespace

import numpy as np
import pytest

from reham.geometry import make_T
from reham.execution.contact import MovingFrameContactMixin
from reham.robots.panda.servo import PandaServo
from .servo import _turbo_servo


class Motion(MovingFrameContactMixin, PandaServo):
    pass


def servo(wall=None):
    m = _turbo_servo(wall=wall)
    m.__class__ = Motion
    m.h.cm.kp, m.h.cm.kd, m.h.cm.dt = 150., 2*np.sqrt(150.), .05
    frame = SimpleNamespace(state="SE3_POSE", anchor_id="tray",
                            transform_at=lambda t: make_T(np.eye(3), [0., 0., .06*t]))
    check = []
    class Runtime:
        parts = {"moving_contact", "cert4d"}
        @property
        def now(self):
            return m.rb.steps * .05
        def sync(self):
            pass
        def check_dynamic_q(self, q, finger, t, *, contact_target):
            check.append((q.copy(), t, contact_target))
    m.runtime = Runtime()
    m.runtime.frame = frame
    return m, check


@pytest.mark.parametrize("skill,gripper", [("set_gripper", "open"), ("set_gripper", "close"), ("wait", "keep")])
def test_frame_motion_runs_native_obstacle_precheck_while_gripping_or_waiting(skill, gripper):
    m, _ = servo(wall=.024)
    ok, reason, info = m._contact(dict(skill=skill, gripper=gripper, max_steps=1), *m.rb.eef_pose(), "tray")
    assert not ok and reason == "obstacle_clearance" and info["body"] == "plane_arm"
    assert m.rb.steps == 0


def test_lead_is_inside_prediction_and_dynamic_certification():
    m, checked = servo()
    ok, why, _ = m._contact(dict(skill="wait", max_steps=1), *m.rb.eef_pose(), "tray")
    assert ok and why == "wait_elapsed"
    entry_z, sent_norm = m.rb.commands[0]
    expected = .06 * (m.h.cm.kd/m.h.cm.kp + .025)
    assert sent_norm == pytest.approx(expected)
    assert checked[0][0][0] == pytest.approx(entry_z + expected)
    assert checked[0][1:] == (.05, "tray")
    assert len(checked) == 2


def test_untracked_frame_stops_before_motion():
    m, _ = servo()
    m.runtime.frame.state = "UNTRACKED"
    ok, why, _ = m._contact(dict(skill="wait", max_steps=1), *m.rb.eef_pose(), "tray")
    assert not ok and why == "anchor_tracking_lost" and m.rb.steps == 0


def test_removing_cert4d_preserves_world_motion_static_guards():
    m, checked = servo(wall=.024)
    m.runtime.parts = {"moving_contact"}
    ok, why, _ = m._contact(dict(skill="wait", max_steps=1), *m.rb.eef_pose(), "tray")
    assert not ok and why == "obstacle_clearance" and not checked
    assert m.rb.steps == 0


def test_grasp_releases_only_after_lift_along_measured_carrier_normal():
    from reham.execution.contact import MovingFrameSegment
    m, _ = servo()
    ctx = MovingFrameSegment(m)
    retired = []
    m.runtime.release_grasp_anchor = retired.append
    m.h.log = lambda *a, **k: None
    m._dyna_release = dict(id="tray", grip="close", time=0., v=np.zeros(3), omega=np.zeros(3),
                           center=np.zeros(3), site=np.zeros(3), normal=np.array([0.,0.,1.]))
    m.rb.position[:] = [.2,0.,.014]
    ctx.after_tick("move_relative")
    assert not retired
    m.rb.position[2] = .016
    ctx.after_tick("move_relative")
    assert retired == ["tray"] and ctx.frame is None


def test_release_waits_for_all_finger_spheres_to_clear_box_margin():
    from reham.execution.contact import MovingFrameSegment, open_latch
    from reham.execution.intercept import InterceptScheduler
    m, _ = servo()
    a = m.runtime.frame
    a.points = a.reference_points = np.array([[-.07,-.07,0.], [.07,.07,.03]])
    a.current_time, a.measured_transform = 0., np.eye(4)
    a.center, a.linear_velocity, a.angular_velocity = a.points.mean(0), np.array([0.,0.,.06]), np.zeros(3)
    m.runtime.tracks, m.runtime.h = {"tray": a}, m.h
    m.runtime.scheduler = InterceptScheduler(m.runtime)
    m._dyna_release = open_latch(a)
    ctx = MovingFrameSegment(m)
    m.h.log = lambda *a, **k: None
    balls = np.array([[0.,0.,.039],[.1,0.,.05]])
    m._contact_model.points_world = lambda q, groups: balls[None]
    m._contact_model.points = SimpleNamespace(radius=np.array([.005,.005]), group=np.array([2,2]))
    ctx.after_tick("move_relative")
    assert m.runtime.frame is not None
    balls[0,2] = .041
    ctx.after_tick("move_relative")
    assert m.runtime.frame is None


def test_force_compliance_setpoint_does_not_accumulate_frame_lead():
    from reham.execution.contact import MovingFrameSegment
    m, _ = servo()
    ctx = MovingFrameSegment(m)
    R, p = m.rb.eef_pose()
    ctx.advance(R, p, np.array([0.,0.,1.]), p)
    local = np.array([.003,-.001,.002,0.,0.,0.])
    total = ctx.compose(local, R, p)
    np.testing.assert_allclose(ctx.local_setpoint(p + total[:3]), p + local[:3], atol=1e-12)


def test_grasped_static_source_motion_does_not_move_reference_or_unbind_early():
    from reham.execution.contact import MovingFrameSegment
    m, _ = servo()
    m.runtime.hand_driven_id = "tray"
    ctx = MovingFrameSegment(m)
    R, p = m.rb.eef_pose()
    m.rb.steps = 6
    Rg, pg, _, _ = ctx.advance(R, p, np.array([0.,0.,1.]), p)
    np.testing.assert_array_equal(Rg, R)
    np.testing.assert_array_equal(pg, p)
    assert not ctx.world_moving and ctx.frame is m.runtime.frame


def test_support_requires_recent_joint_motion_and_broad_independent_lower_surface():
    from reham.execution.contact import supporting_track
    xs, ys, zs = np.mgrid[-.018:.018:6j, -.014:.014:6j, 0:.032:5j]
    block = np.column_stack([xs.ravel(),ys.ravel(),zs.ravel()])
    xs, ys = np.mgrid[-.067:.067:17j,-.065:.065:17j]
    deck = np.column_stack([xs.ravel(),ys.ravel(),np.zeros(xs.size)])
    poses = {i:make_T(np.eye(3), [0,i*.003,0]) for i in (0,4,8,12,16)}
    body = dict(current_time=.8, ever_moved=True, state="SE3_POSE")
    target = SimpleNamespace(**body, anchor_id="a", points=block, center=block.mean(0), _poses=poses)
    carrier = SimpleNamespace(**body, anchor_id="b", live_points=deck, _poses=poses.copy())
    assert supporting_track(target,[target,carrier]) is carrier
    carrier._poses = {i:make_T(np.eye(3), [0,0,0]) for i in poses}
    assert supporting_track(target,[carrier]) is None
    carrier._poses = poses
    carrier.live_points = deck + [.2,0,0]
    assert supporting_track(target,[carrier]) is None


def test_failed_retreat_preserves_interruption_and_flags_wait():
    m, _ = servo()
    m.runtime.standoff_world = lambda: None
    result = m._retreat((False, "dynamic_obstacle_clearance", {"group":"palm"}), "tray")
    assert result == (False,"dynamic_obstacle_clearance",{"group":"palm","unsafe_to_wait":True,"retreat":"unavailable"})


def test_retreat_keeps_grip_and_reuses_native_precheck():
    m, checked = servo()
    m.runtime.frame = None
    m.runtime.parts = {"cert4d"}
    m.h.log = lambda *a, **k: None
    m.gripper_command = "close"
    goal = m.rb.position + [0,0,.025]
    m.runtime.standoff_world = lambda: (np.eye(3),goal)
    ok, reason, detail = m._retreat((False, "segment_stall", {"original":True}), "tray")
    assert not ok and reason == "segment_stall" and detail["original"]
    assert detail["retreat"] == "at_certified_standoff" and m.gripper_command == "close" and checked
    assert np.linalg.norm(m.rb.position-goal)<.01


def test_clock_waits_once_retains_grip_and_matches_multitick_material_hold():
    singles, checks = servo()
    batch, _ = servo()
    for motion in (singles, batch):
        motion.gripper_command = "close"
    original_R, original_p = singles.rb.eef_pose()
    for i in range(3):
        ok, why, _ = singles.clock_wait_tick(original_R, original_p)
        assert ok and why == "wait_elapsed" and singles.rb.steps == i+1
        assert singles.gripper_command == "close"
    ok, _, _ = batch._contact(dict(skill="wait", max_steps=3), original_R, original_p, "tray")
    assert ok and len(checks) == 6
    np.testing.assert_allclose(singles.rb.commands, batch.rb.commands, atol=1e-12)


def test_clock_wait_rejects_unsafe_tick_without_multistep_recovery():
    m, _ = servo(wall=.024)
    goal = m.rb.eef_pose()
    m.runtime.standoff_world = lambda: (goal[0], goal[1]+[0.,0.,.025])
    ok, why, _ = m.clock_wait_tick(*goal)
    assert not ok and why == "obstacle_clearance" and m.rb.steps == 0


def test_grasp_follows_continuous_support_through_opposite_depth_fit_jumps():
    from reham.execution.contact import SupportMotion, ContactLost
    def pose(t, offset=0.):
        return make_T(np.eye(3), [0., .06*t+offset, .0])
    hist = {k:pose(k*.05) for k in range(0,21,4)}
    a = SimpleNamespace(_poses=hist.copy(), current_time=1., linear_velocity=np.array([0,.06,0]),
                        angular_velocity=np.zeros(3), measured_transform=pose(1.))
    a.transform_at = lambda t: a.measured_transform.copy()
    target = SimpleNamespace(_poses=hist, dt_s=.05, transform_at=lambda t: pose(t))
    smooth = SupportMotion(a, target, np.array([0.,.06,1.]), 1.)
    for k in range(21,37):
        t = .05*k
        if k%4 == 0:
            jump = -.016 if k<32 else .010
            a.current_time, a.measured_transform = t, pose(t,jump)
            a._poses[k] = a.measured_transform
        old = smooth.pose.copy()
        updated = smooth.advance(a,t)
        assert .001 < updated[1,3]-old[1,3] < .005
        assert abs(updated[1,3]-.06*t) < .006
    # No fresh accepted observation during an extended occlusion.
    with pytest.raises(ContactLost):
        smooth.advance(a,3.)


def test_failed_grasp_retreat_height_is_bound_to_support_before_load_rises():
    m, _ = servo()
    base = make_T(np.eye(3), [0.,.10,.0])
    m._support_motion = SimpleNamespace(advance=lambda a,t:base)
    m._standoff_on_support = np.eye(3), np.array([0.,0.,1.])
    m.contact_carrier = lambda: object()
    m.runtime.standoff_world = lambda: (np.eye(3), np.array([0.,.10,1.08]))
    _, p = m._retreat_goal()
    np.testing.assert_allclose(p,[0.,.10,1.])
