"""Dynamic obstacles between two safe endpoints and asymmetric finger readouts."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.execution.contact import MovingFrameSegment
from reham.execution.intercept import InterceptScheduler
from reham.execution.material import MaterialRuntime
from reham.execution.servo import ServoStep, run_servo
from reham.execution.steps import StepLedger, issue_step
from reham.robots.panda.step_gate import StepCommitGate
from reham.world.tracker import SE3_POSE, TrackedAnchor


def rig(dt, *, crosses=True):
    q = np.zeros(9)
    elbow = np.full(3, .25)
    rb = NS(dt_s=dt, steps=0, eef_pose=lambda: (np.eye(3), np.zeros(3)), q=lambda: q.copy(),
            joint_vel=lambda: np.zeros(9), posture=np.zeros(7), step_ledger=StepLedger(),
            finger_bounds=lambda grip, dt: np.stack([q[7:], q[7:]]))
    def send(*args, **kwargs):
        return issue_step(rb, rb._step_ticket["wire"], lambda: None, rb._step_ticket["phase"])
    rb.step = send
    gate = rb.step_gate = StepCommitGate(rb)
    rb.step_ledger.bind(gate)
    rm = NS(points=NS(radius=np.array([.001]), group=np.array([2]), local=[np.zeros((1, 3))]),
            points_world=lambda Q, groups: np.zeros((len(Q), 1, 3)), local_p=np.zeros((1,3)))
    checker = NS(attached=None, pr=np.array([.002]), pg=np.array([0]), rm=rm,
                 world_points=lambda qs, f: (np.tile(elbow, (len(qs), 1, 1)), None))
    h = NS(rb=rb, checker=checker, rm=rm, cm=NS(dt=dt))
    rt = MaterialRuntime(h, dt_s=dt, views=("a", "b"), camera_pair=("a", "b"))
    rt.scheduler = InterceptScheduler(rt)
    start = elbow - [.05, 0. if crosses else .1, 0.]
    hazard = TrackedAnchor("passing", state=SE3_POSE, center=start, points=start[None], ever_moved=True,
                           linear_velocity=np.array([.1 / dt, 0., 0.]))
    rt.tracker = NS(anchors={"passing": hazard})
    rt.fresh_for_tick = lambda: None
    rt.motion = NS(h=h, rb=rb, runtime=rt, _contact_checker=lambda: checker)
    rb.step_pre, rb.step_post = rt.step_pre, rt.step_post
    return rt, q


@pytest.mark.parametrize("dt", [.05, 1 / 15])
@pytest.mark.parametrize("host_cap", ["absolute", "elapsed"])
def test_phase_wait_stops_at_host_limit_even_when_the_forecast_is_still_valid(dt, host_cap, monkeypatch):
    from reham.execution import intercept
    from reham.execution.intercept import _Retry

    rt, q = rig(dt, crosses=False)
    h, rb = rt.h, rt.h.rb
    h.scene = NS(lo=-np.ones(3), hi=np.ones(3))
    h.log = lambda *a, **kw: None
    h.elapsed = lambda: rb.steps * dt
    monkeypatch.setattr(intercept, "monotonic", lambda: 10. + h.elapsed())
    if host_cap == "absolute":
        h.deadline = 10. + dt
    else:
        h.max_wall_s = dt
    a = rt.frame = rt.tracks["passing"]
    a.linear_velocity[:] = [-.060, 0., 0.]
    rb.last_goal, rb.grip_cmd = rb.eef_pose(), -1.
    rt.gate.cm = NS(command_trace=lambda *a: (q[:7][None], None))
    actual = dict(aim_transform=a.transform_at(0.), R=np.eye(3), p=np.array([.018, 0., 0.]),
                  nominal=np.zeros(3), standoff=0.)
    with pytest.raises(_Retry, match="timeout"):
        rt.scheduler._safe_wait(10, .0)
    assert rb.steps == len(rb.step_ledger.receipts) == 1
    ok, why, _ = rt.scheduler._phase_gate(actual, [], .0)
    assert not ok and why == "timeout"
    assert rb.steps == len(rb.step_ledger.receipts) == 1


@pytest.mark.parametrize("hz", [15, 20])
@pytest.mark.parametrize("sample", ["reversal", "stale", "boundary", "current"])
def test_servo_uses_end_of_tick_freshness_before_composing(hz, sample):
    dt = 1 / hz
    rt, q = rig(dt, crosses=False)
    rb, motion = rt.h.rb, rt.motion
    # At 15 Hz the current frame is inside the 100 ms suspect-track window,
    # but composing one more command from it would extend to 133 ms.
    rb.steps = hz // 10
    if sample == "boundary":
        rb.steps = hz // 5 - 1  # last admissible tick of a normal 200 ms window
    else:
        rt.signals["passing"] = NS(state="suspect")
    start = rb.steps
    last = rb.steps if sample == "current" else 0
    rt.last_head = NS(step=last, t_phys_s=last * dt)
    rt.fresh_for_tick = MaterialRuntime.fresh_for_tick.__get__(rt)
    anchor = rt.frame = rt.tracks["passing"]
    anchor.linear_velocity[:] = [.06, 0., 0.]
    motion.contact_carrier = lambda: None
    rt.h.cm.kp, rt.h.cm.kd = 150., 2 * np.sqrt(150.)
    rt.h.checker.near = NS(distance=lambda x, *a, **kw: np.ones(len(x)))
    rt.h.checker.scene = NS(table_z=None)
    ctx = motion._moving_frame_segment = MovingFrameSegment(motion)
    captures, proposals = [], []

    def sync():
        captures.append(rb.steps)
        if sample != "stale":
            # The tracker updates the existing anchor, preserving its identity.
            anchor.current_time = rt.now
            anchor.linear_velocity[0] = -.06
            rt.last_head = NS(step=rb.steps, t_phys_s=rt.now)

    def propose(n):
        proposals.append(anchor.linear_velocity[0])
        R, p = rb.eef_pose()
        ctx.advance(R, p, np.array([1., 0., 0.]), p)
        dx = ctx.compose(np.zeros(6), R, p)
        return ServoStep(rt.gate.pose(R, p + dx[:3], rb.posture, -1.), q[:7], lambda: None)

    rt.sync = sync
    ok, reason, detail = run_servo(motion, rt.gate, dict(skill="move_to_pose"), None, propose, step_cap=1)
    assert captures == ([start] if sample in ("reversal", "stale") else [])
    if sample == "stale":
        assert not ok and reason == "stale_obstacle_observation"
        assert detail["age_s"] > detail["max_age_s"]
        assert not proposals and not rb.step_ledger.receipts and rb.steps == start
        return
    velocity = -.06 if sample == "reversal" else .06
    assert proposals == [velocity]
    assert ok and reason == "step_cap" and rb.steps == start + 1
    assert len(rb.step_ledger.receipts) == 1
    expected = velocity * (rt.h.cm.kd / rt.h.cm.kp + dt / 2)
    assert rb.step_ledger.receipts[0].command[0] == pytest.approx(expected)


@pytest.mark.parametrize("drive", ["joint", "osc"])
def test_material_twist_uses_native_tracking_loop_lead(drive):
    from test_kinematic_backend import make_droid, make_panda
    rm, controller, q0 = (make_droid if drive == "joint" else make_panda)()
    cm = controller(rm)
    rt, _ = rig(cm.dt, crosses=False)
    rt.h.cm = cm
    rt.motion.contact_carrier = lambda: None
    rt.frame = rt.tracks["passing"]
    rt.frame.linear_velocity[:] = [.06, 0., 0.]
    ctx = MovingFrameSegment(rt.motion)
    R, p = rt.h.rb.eef_pose()
    ctx.advance(R, p, np.array([1., 0., 0.]), p)
    delta = ctx.compose(np.zeros(6), R, p)
    if drive == "joint":
        # Constant velocity and zero acceleration in the actual joint-PD inverse.
        v = np.full(7, .02)
        equilibrium = cm.joint_feedforward(q0, v, np.zeros(7))
        tau = cm.kd_q / cm.kp_q
        np.testing.assert_allclose(equilibrium - q0, tau * v)
        assert tau != pytest.approx(cm.kd / cm.kp)
    else:
        tau = cm.kd / cm.kp
    np.testing.assert_allclose(delta, [.06 * (tau + cm.dt / 2), 0., 0., 0., 0., 0.], atol=1.e-12)


@pytest.mark.parametrize("dt", [.05, 1 / 15])
@pytest.mark.parametrize("phase,framed", [("contact", True), ("gripper", True), ("escape", True),
                                           ("retreat", True), ("retreat", False), ("contact", False)])
@pytest.mark.parametrize("crosses", [True, False])
def test_crossing_rejected_before_any_servo_command(dt, phase, framed, crosses):
    rt, q = rig(dt, crosses=crosses)
    motion, rb = rt.motion, rt.h.rb
    motion._moving_frame_segment = MovingFrameSegment(motion) if framed else None
    for t in (0., dt):
        assert rt.check_dynamic_q(q[:7], .0, t) is None
    cmd = rt.gate.pose(*rb.eef_pose(), rb.posture, -1.)
    ok, reason, detail = run_servo(motion, rt.gate, dict(skill="move_to_pose", _step_phase=phase),
                                   None, lambda n: ServoStep(cmd, q[:7], lambda: None), step_cap=1)
    assert len(rb.step_ledger.receipts) == rb.steps == int(not crosses)
    if crosses:
        assert not ok and reason == "dynamic_obstacle_clearance"
        assert detail["group"] == "arm" and 0 < detail["time_s"] < dt
    else:
        assert ok and reason == "step_cap"
        assert rb.step_ledger.receipts[0].post_status == "ok"


@pytest.mark.parametrize("phase", ["retreat", "clock_wait", "review_hold", "brake", "terminal_settle",
                                    "trajectory", "settle"])
def test_postcheck_uses_each_measured_slide_even_when_the_hand_is_open(phase):
    rt, q = rig(.05)
    q[7:] = [.019, -.033]
    rt.h.rb.finger_opening = lambda: pytest.fail("pad opening is not an encoder coordinate")
    evidence = []
    def check(arm, finger, t, **kwargs):
        evidence.append(finger)
        return dict(group="finger")
    rt.scheduler.check_dynamic_q = check
    assert rt.step_post(phase, None) == ("dynamic_obstacle_clearance", {"group": "finger"})
    np.testing.assert_array_equal(evidence[0], q[None, 7:9])


def test_right_jaw_still_dangerous_when_the_other_encoder_does_not_move():
    rt, q = rig(.05)
    rb, ck = rt.h.rb, rt.h.checker
    q[7:] = [.01, -.01]
    # Only the right finger may coast out to -.038. A symmetric approximation
    # would stop at -.024 and miss the obstacle at -.037 entirely.
    rb.finger_bounds = lambda *args: np.array([[.010, -.038], [.010, -.010]])
    def fingers(full, groups):
        return np.column_stack((full[:, 8], np.zeros((len(full), 2))))[:, None, :]
    ck.rm.points_world = fingers
    ck.pg = np.array([2])
    def body(arms, slides):
        pair = np.broadcast_to(slides if np.ndim(slides) == 2 else [slides, -slides], (len(arms), 2))
        return fingers(np.column_stack((arms, pair)), (2,)), None
    ck.world_points = body
    track = rt.tracks["passing"]
    track.center[:] = [-.037, 0., 0.]
    track.points[:] = track.center
    track.linear_velocity[:] = 0.
    for aperture in (.010, .024):
        assert rt.check_dynamic_q(q[:7], aperture, .05) is None
    hit = rt.scheduler.check_tick(q, q[:7], -1.)
    assert hit["group"] == "finger" and hit["phase"] == "finger_sweep"
