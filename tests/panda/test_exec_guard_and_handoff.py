"""P0 execution and handoff regressions on deterministic CPU plants."""
from collections import Counter, deque
from io import StringIO
from types import SimpleNamespace

from reham.execution.control import execute_segment

import numpy as np
import pytest

from reham.robots.panda.body import ControllerModel
from reham.robots.panda.motion import Executor
from reham.robots.panda.sim_iface import SimRobot
from reham.robots.panda.harness import Harness
from reham.robots.panda.clock import RealtimeSimRobot
from reham.execution.clock import UnsafeClockWait
from reham.robots.panda.servo import PandaServo
from .servo import _turbo_servo
from .test_reham_dyna_intercept import FlightProbe


def _audited_servo(parts=()):
    """Use the real SimRobot.step boundary with an independently recorded OSC actuator."""
    m = _turbo_servo(parts)
    plant = m.rb
    rb = m.h.rb = m.rb = RealtimeSimRobot.__new__(RealtimeSimRobot)
    rb.eef_pose, rb.q, rb.wrench = plant.eef_pose, plant.q, plant.wrench
    rb.measured_opening = plant.measured_opening
    rb.finger_opening = lambda: .014 if rb.grip_cmd > 0 else .08
    rb.joint_vel = lambda: np.zeros(9)
    rb.steps = 0
    rb.control_wall_s = rb._fraction = 0.
    rb._request, rb._extra, rb.realtime_factor = None, Counter(), 1.
    rb.posture, rb.last_goal, rb.grip_cmd = np.zeros(7), rb.eef_pose(), -1.
    rb.ctrl = SimpleNamespace(update_initial_joints=lambda q: None)
    rb.on_step = None
    commands = []
    def apply(action):
        commands.append((action.copy(), rb.posture.copy()))
        plant.position[:] = action[:3]
        plant.steps += 1
        return {}, 0., False, {}
    rb.env = SimpleNamespace(step=apply)
    rb.model = m.h.rm
    m.h.checker = m._contact_checker()
    m.h.motion = m
    return m, commands


def test_full_grasp_lift_place_queue_step_audit(monkeypatch):
    from reham.robots.panda.motion import Executor
    from reham.agent.actions import compile_dsl
    from .rig_session import run_rig

    m, commands = _audited_servo()
    rb, h = m.rb, m.h
    h.ledger, h.timing, h.max_wall_s = [], {}, 300
    h.astra = SimpleNamespace(calls=[])
    h.elapsed = lambda: rb.steps * .05
    h.capture = lambda cam: SimpleNamespace(step=rb.steps)
    h.log = m.observe = m.set_obstacles = lambda *a, **kw: None
    h.turbo_parts = {"dsl"}
    m.grasp_name = m.close_pose = None
    ops = ["T 0,0,.04", "C 0,0,.02", "close", "C d 0,0,.04", "C d 0,0,-.03", "open"]
    replies = iter(compile_dsl(dict(s=status, why="test", ops=ops_, boxes=None, meas=[]),
                               views={}, frame_id=rb.steps)
                   for status, ops_ in [("exec", ops), ("done", [])])
    # Deterministic certified path in place of stochastic search; use the public timed executor.
    def transit(goals, name, **kw):
        i, R, p = goals[0]
        q = rb.q()[:7]
        timed = SimpleNamespace(t=np.array([0.,.05]), p=np.stack([rb.eef_pose()[1],p]),
                                R=np.stack([R,R]), q=np.stack([q,q]), tube=np.full(2,.08))
        cm = SimpleNamespace(command=lambda *a: np.zeros(6), coupling=lambda q: (None,None),
                             posture=lambda q,v,a:q, dt=.05)
        result = Executor(rb, h.rm).run_timed(timed, cm)
        return result.status == "done", result.status, {"candidate":i}
    m._transit = transit
    # The gate is initialized by the production motion constructor in a live episode.
    from reham.robots.panda.step_gate import gate_for, terminal_settle
    gate_for(rb).motion = m
    status = run_rig(h, m, replies)
    assert status == "finished" and len(h.ledger) == 6
    assert all(entry["status"] == "succeeded" for entry in h.ledger)
    h._events = StringIO()
    h.close_execution = lambda: Harness.close_execution(h)
    observed, postchecked = [], []
    rb.after_step = lambda: observed.append((rb.steps, h._events.closed))
    rb.step_post = lambda phase, cmd: postchecked.append((rb.steps, h._events.closed))
    assert terminal_settle(h, status) == ("finished", 10)
    assert [i for i, closed in observed if not closed] == list(range(rb.steps-9,rb.steps+1))
    assert postchecked == observed and h._events.closed
    receipts = rb.step_audit
    assert len(receipts) == rb.steps == len(commands)
    for step, ((action, posture), row) in enumerate(zip(commands, receipts), 1):
        assert row["step_id"] == step and row["pre_status"] == row["post_status"] == "ok"
        assert row["phase"] == row["policy_name"]
        np.testing.assert_allclose(row["cmd_p"], action[:3])
        from reham.geometry import mat_to_rotvec
        np.testing.assert_allclose(mat_to_rotvec(np.array(row["cmd_R"])), action[3:6])
        np.testing.assert_allclose(row["cmd_posture"], posture)
        assert row["cmd_grip"] == action[6]
    for entry, phase in zip(h.ledger, ["trajectory","contact","gripper","contact","contact","gripper"]):
        segment = [r for r in receipts if r["segment_id"] == entry["segment_id"] and r["phase"] == phase]
        assert segment and all(r["queue"] == 1 and r["candidate_index"] == 0 for r in segment)
    assert [r["phase"] for r in receipts[-10:]] == ["terminal_settle"] * 10
    rb.step(*rb.last_goal)
    assert rb.step_audit[-1]["step_id"] == rb.steps and rb.step_audit[-1]["policy_name"] is None


def test_hold_predicts_actual_last_goal_motion():
    m, commands = _audited_servo()
    rb = m.rb
    R, p = rb.eef_pose()
    rb.last_goal = R, p + [0., 0., .008]
    rb.posture[3] = .2
    seen = []
    def block(phase, cmd, predicted):
        seen.append((phase,cmd,predicted.copy()))
        if predicted[0] > rb.q()[0] + .005:
            return "moving_into_wall", {"joint":0}
    rb.step_pre = block
    try:
        from reham.robots.panda.step_gate import gate_for
    except ImportError:
        pass
    else:
        gate_for(rb).motion = m
    with pytest.raises(UnsafeClockWait, match="moving_into_wall"):
        rb._hold_tick("planning")
    assert rb.steps == len(commands) == 0 and len(seen) == 1
    phase, cmd, predicted = seen[0]
    assert phase == "clock_wait" and predicted[0] == pytest.approx(rb.q()[0] + .008)
    np.testing.assert_array_equal(cmd.posture, rb.posture)
    np.testing.assert_array_equal(cmd.p, rb.last_goal[1])


@pytest.mark.parametrize("parts", [()], ids=["native"])
def test_zero_step_open_rejection_preserves_payload(parts):
    m, commands = _audited_servo(parts)
    rb, h = m.rb, m.h
    h.held = 42
    attachment = h.checker.attached = SimpleNamespace(pts_site=np.array([[.01,0.,0.]]))
    m.gripper_command, m.grasp_name, m.close_pose = "close", "load", rb.eef_pose()
    rb.grip_cmd = 1.
    def detach():
        h.held = h.checker.attached = m.gap_floor = None
    m._detach = detach
    seen = []
    def admission(phase, cmd, predicted):
        seen.append((phase,h.held,h.checker.attached,cmd.grip))
        if phase == "gripper":
            return "blocked_open", {}
        return "payload_collision", {"surface":"load"}
    rb.step_pre = admission
    candidates = [dict(skill="set_gripper", gripper="open", xyz_m=None),
                  dict(skill="move_relative", gripper="keep", xyz_m=[0.,0.,.02])]
    for c in candidates:
        c.update(profile="contact", quaternion_wxyz=None)
    result = execute_segment(m, dict(id="alternatives", object="load", candidates=candidates))
    assert result["reason"] == "payload_collision" and result["actions"] == len(commands) == 0
    assert seen == [("gripper",42,attachment,-1.), ("contact",42,attachment,1.)]
    assert h.held == 42 and h.checker.attached is attachment


def test_tenth_terminal_tick_post_failure_excludes_stable_success():
    m, commands = _audited_servo()
    h, rb = m.h, m.rb
    h._events, h.timing = StringIO(), {}
    h.log = lambda event, **kw: h._events.write(event + "\n")
    h.astra = SimpleNamespace(stats=lambda: {})
    h._run = lambda: "finished"
    h.close_execution = lambda: Harness.close_execution(h)
    status = Harness.run(h)
    assert not h._events.closed, "the real event stream must stay open until terminal postchecks complete"
    from reham.robots.panda.step_gate import gate_for, terminal_settle
    gate_for(rb).motion = m
    post = []
    def check(phase, cmd):
        post.append((phase, rb.steps))
        h.log("measured")
        if rb.steps == 10:
            return "dynamic_obstacle_clearance", {"body":"payload"}
    rb.step_post = check
    status, passed = terminal_settle(h, status)
    assert status == "dynamic_obstacle_clearance" and passed == 9
    assert rb.steps == len(commands) == len(post) == 10
    assert rb.step_audit[-1]["post_status"] == status and h._events.closed


class _CartesianArm:
    """Locally Cartesian six-axis wrist and one redundant joint, with known limits."""
    limits = np.tile([-1., 1.], (9, 1))

    def jacobian(self, qs):
        return np.broadcast_to(np.eye(6, 7), (len(qs), 6, 7))

    def mass_matrix(self, q):
        return np.eye(7)

    def full_q(self, qs, finger=.04):
        return np.c_[qs[:, :7], np.full(len(qs), finger), np.full(len(qs), -finger)]

    def site_pose(self, qs):
        from scipy.spatial.transform import Rotation
        return Rotation.from_rotvec(qs[:, 3:6]).as_matrix(), qs[:, :3].copy()

    def solve_ik(self, R, p, q, **kw):
        return np.array([np.r_[p, q[3:7]]])


class _ServoStand(SimRobot):
    """Control steps traverse the actual SimRobot.step boundary. Record the 2 ms plant trace."""
    def __init__(self, gap=.5, inward=0., jammed=True):
        self.model = _CartesianArm()
        self.cm = ControllerModel(self.model)
        self.state = np.r_[1. - gap, np.zeros(6), .04, -.04]
        self.speed = np.r_[inward, np.zeros(6)]
        self.jammed = jammed
        self.substeps = []
        self.steps, self.on_step = 0, None
        self.grip_cmd, self.sensorless = -1., True
        self.posture = self.q()[:7]
        self.ctrl = SimpleNamespace(update_initial_joints=lambda q: None)
        self.last_goal = self.eef_pose()
        self.env = SimpleNamespace(step=self._advance)

    def eef_pose(self):
        r, p = self.model.site_pose(self.state[None])
        return r[0], p[0]

    def q(self):
        return self.state.copy()

    def joint_vel(self):
        return self.speed.copy()

    def finger_opening(self):
        return .08

    def _advance(self, action):
        for _ in range(25):
            if not self.jammed:
                # A speed-limited actuator has a measured maximum 4 rad/s² braking authority.
                acc = np.clip(self.cm.kp * (action[0] - self.state[0])
                              - self.cm.kd * self.speed[0], -4., 4.)
                self.state[0] += .002 * self.speed[0] + .5 * acc * .002**2
                self.speed[0] += .002 * acc
            self.substeps.append((self.steps + 1, 1. - self.state[0], self.speed[0], .1 + self.state[1]))
        return {}, 0., False, {}


def _single_terminal_pose(rb, distance=.03):
    R, p = rb.eef_pose()
    return SimpleNamespace(t=np.array([0.]), R=R[None], p=(p + [0., distance, 0.])[None],
                           q=rb.q()[None, :7], tube=np.array([.08]))


def test_settle_aborts_on_first_guard_violation():
    rb = _ServoStand()
    ex = Executor(rb, rb.model)
    checked = []

    def check(q):
        checked.append(rb.steps)
        if rb.steps == 1:
            return {"group": "finger", "clearance": -.002}

    result = ex.run_timed(_single_terminal_pose(rb), cm=rb.cm, guard=SimpleNamespace(check=check), max_extra=4)
    assert result.status == "guard_stop"
    assert result.info["group"] == "finger" and 1 in checked
    assert rb.steps == 1 and result.steps == 1
    assert rb.step_audit[0]["phase"] == "settle"


def test_settle_returns_timeout_from_public_queue(monkeypatch):
    from reham.robots.panda import tracemotion

    rb = _ServoStand()
    ex = Executor(rb, rb.model)
    timed = _single_terminal_pose(rb)
    h = SimpleNamespace(rb=rb, rm=rb.model, cm=rb.cm, ex=ex, held=None, last_move=None,
                        log=lambda *a, **kw: None, _rec=lambda *a: None, _tick=lambda *a: None,
                        carve_robot=lambda *a: None, detector=SimpleNamespace(guard=lambda *a, **kw: None, last={}))
    tm = h.tm = tracemotion.TraceMotion(h)
    snap = SimpleNamespace(version=1)
    tm._snapshot = lambda tag: snap
    monkeypatch.setattr("reham.execution.trace.StepGuard", lambda *a, **kw: None)
    def certified(ends, tag, **kw):
        tm.last_end = ends[0]
        request = SimpleNamespace(request_id="jammed", meta={"tag": tag}, ends=ends)
        response = SimpleNamespace(timed=timed, stats={}, end_index=0, standoff=0., valid_while={"scene_version": 1})
        return tm.execute(request, response, snap, rb.grip_cmd, .04)
    tm.move = certified
    m = h.motion = PandaServo.__new__(PandaServo)
    m.h, m.rb, m._obstacle_stop = h, rb, None
    m.gripper_command, m.gaps = "open", deque()
    m._refresh, m._attach = lambda: None, lambda name: True
    segment = dict(id="lift", object=None, checkpoint="none", candidates=[
        dict(skill="move_to_pose", profile="transit", xyz_m=timed.p[0].tolist(), quaternion_wxyz=None, gripper="keep")])
    result = execute_segment(m, segment)
    assert not result["ok"] and result["reason"] == "settle_timeout"
    assert result["actions"] == rb.steps == 40
    assert result["detail"]["final_err"] == pytest.approx(.03)
    assert result["detail"]["settled"] is False


@pytest.mark.parametrize("gap,expected", [(.005, "stopped"), (-.0001, "no_feasible_brake")])
def test_brake_safe_deceleration_and_latched_no_feasible_brake(gap, expected):
    rb = _ServoStand(gap=gap, inward=.1, jammed=False)
    ex = Executor(rb, rb.model)
    # Trigger a flight cancellation before committing the next waypoint. Braking may proceed in free space.
    trigger = iter([{"reason": "flight_cancelled"}])
    ex.dynamic_flight_guard = lambda *args: next(trigger, None)
    timed = _single_terminal_pose(rb)
    result = ex.run_timed(timed, cm=rb.cm, guard=SimpleNamespace(check=lambda q: None))
    assert result.info.get("brake_state") == expected
    if expected == "stopped":
        assert result.status == "dynamic_stop"
        assert rb.steps > 0 and len(rb.substeps) == 25 * rb.steps
        assert .001 <= min(row[1] for row in rb.substeps) < gap
        assert abs(rb.substeps[-1][2]) < .05
        assert min(row[3] for row in rb.substeps) == pytest.approx(.1)
        assert {r["phase"] for r in rb.step_audit} == {"brake"}
    else:
        assert result.status == "no_feasible_brake" and rb.latched_terminal
        assert rb.steps == 0 and rb.substeps == []


def test_slow_inward_joint_needs_stopping_distance():
    rb = _ServoStand(gap=.00102, inward=.04, jammed=False)
    result = Executor(rb, rb.model)._stop(rb.cm)
    assert result["brake_state"] == "no_feasible_brake"
    assert rb.latched_terminal and rb.steps == 0


def test_no_feasible_brake_skips_failure_retreat_and_runner_tail(monkeypatch):
    from .material_rig import PandaRuntime

    rb = _ServoStand()
    rb.latched_terminal = True
    rb.brake_state = "no_feasible_brake"
    h = SimpleNamespace(rb=rb, log=lambda *a, **kw: None)
    dyn = SimpleNamespace()
    dyn.h, dyn.parts, dyn.entities = h, {"moving_contact"}, [object()]
    dyn.frame, dyn.tracker = None, None
    dyn.is_safe_to_wait_world = lambda: False
    retreats = []
    def retreat(*args, **kwargs):
        retreats.append(args)
        return False, "blocked", {}
    monkeypatch.setattr(PandaServo, "_contact", retreat)
    PandaRuntime.record_segment(dyn, SimpleNamespace(), {"object": None, "candidates": [{"profile": "transit"}]},
                       {"ok": False, "reason": "no_feasible_brake", "actions": 0, "latched_terminal": True})
    assert retreats == []
    from reham.robots.panda.step_gate import terminal_settle
    h.close_execution = lambda: None
    status, ticks = terminal_settle(h, "no_feasible_brake")
    assert status == "no_feasible_brake" and ticks == rb.steps == 0


@pytest.mark.parametrize("post_failure", [False, True])
def test_clock_escape_single_step_and_post_failure_propagation(monkeypatch, post_failure):
    from .test_reham_dyna_contact import servo

    motion, _ = servo()
    native = PandaServo._contact
    attempts = []
    # The first two failures are zero-step prechecks. The accepted 40 mm lift
    # uses the real native servo, with its independent measured wrist force.
    def contact(self, candidate, R, p, name, **kwargs):
        if candidate["skill"] == "wait":
            return False, "joint_limit", {"joint": 1}
        attempts.append((self.rb.steps, p.copy()))
        if len(attempts) == 1:
            return False, "obstacle_clearance", {"body": "arm"}
        return native(self, candidate, R, p, name, **kwargs)

    monkeypatch.setattr(PandaServo, "_contact", contact)
    if post_failure:
        motion.rb.jump_at = 1
    goal = motion.rb.eef_pose()
    ok, why, detail = motion.clock_wait_tick(*goal)
    assert motion.rb.steps == 1
    assert len(attempts) == 2 and all(step == 0 for step, _ in attempts)
    np.testing.assert_allclose(attempts[1][1] - goal[1], [0., 0., .04])
    if post_failure:
        assert (ok, why, detail) == (False, "wrist_force_jump", {"delta_force_N": 26.})
    else:
        assert ok and why == "clock_escape_lift"


def _crossing_wait_runtime(robot_travel, obstacle_speed):
    from reham.geometry import make_T
    from .material_rig import PandaRuntime
    from reham.execution.intercept import InterceptScheduler
    from .test_reham_dyna_contact import servo

    motion, _ = servo()
    rb = motion.rb
    rb.grip_cmd = -1.
    rb.last_goal = np.eye(3), rb.position + [0., 0., robot_travel]
    rb.joint_vel = lambda: np.zeros(7)
    rb.hold = lambda n: [rb.step(*rb.last_goal, rb.grip_cmd, rb.posture) for _ in range(n)]
    # Skin-to-cloud clearance for this arm sphere is radius + 12 mm.
    # The slow plane lies just inside this tube at the midpoint, outside
    # at both ends; freezing the arm would miss it entirely.
    mid = .024
    center = np.array([rb.q()[0] + robot_travel * mid / .05 - obstacle_speed * mid,
                       .0127 if robot_travel else 0., 0.])
    obstacle = SimpleNamespace(anchor_id="independent", state="SE3_POSE", ever_moved=True,
        center=center.copy(), points=center[None], current_time=0., measured_transform=np.eye(4),
        angular_velocity=np.zeros(3), linear_velocity=np.array([obstacle_speed, 0., 0.]),
        transform_at=lambda t: make_T(np.eye(3), [obstacle_speed*t, 0., 0.]))
    ck = SimpleNamespace(pg=np.array([0]), pr=np.array([.001]), attached=None,
                        world_points=lambda Q, finger: (np.asarray(Q)[:, None, :3], None))
    motion.h.rb, motion.h.checker, motion.h.dyna_parts = rb, ck, {"cert4d"}
    rt = motion.runtime = PandaRuntime(motion.h)
    rt.motion, rt.scheduler = motion, InterceptScheduler(rt)
    rt.tracker = SimpleNamespace(anchors={obstacle.anchor_id: obstacle})
    rt.last_head = SimpleNamespace(step=rb.steps)
    # Bind the same callbacks as the dynamic motion factory on this CPU servo.
    rb.step_pre = lambda *args: rt.step_pre(*args)
    rb.step_post = lambda *args: rt.step_post(*args)
    if hasattr(rt, "step_pre"):
        from reham.robots.panda.step_gate import gate_for
        gate_for(rb, motion.h.cm).motion = motion
    return rt, obstacle


@pytest.mark.parametrize("robot_travel, obstacle_speed", [(0., 1.), (.008, .001)])
def test_wait_guard_intra_tick_crossing(robot_travel, obstacle_speed):
    from reham.execution.intercept import _Retry
    rt, _ = _crossing_wait_runtime(robot_travel, obstacle_speed)
    rb, sc = rt.h.rb, rt.scheduler
    q0 = rb.q()[:7]
    q1 = q0.copy()
    q1[0] += robot_travel
    assert sc.check_dynamic_q(q0, .04, 0.) is None
    assert sc.check_dynamic_q(q1, .04, .05) is None
    hit = sc.check_dynamic_q(q0 + (q1-q0)*(.024/.05), .04, .024)
    assert hit and hit["clearance"] < hit["need"]
    with pytest.raises(_Retry) as exc:
        sc._safe_wait(1, .04)
    assert exc.value.reason == "dynamic_wait_blocked"
    assert rb.steps == 0


def test_wait_guard_stale_obs_independent_object_starts_moving():
    rt, obstacle = _crossing_wait_runtime(0., 1.)
    rb = rt.h.rb
    rt.request_open = True
    rt.clock_observing = obstacle.ever_moved = False
    rb.steps = 4
    seen = []
    def sync(force=False):
        seen.append(rb.steps)
        rt.last_head = SimpleNamespace(step=rb.steps)
        obstacle.ever_moved = True
        obstacle.current_time = rt.now
        obstacle.transform_at = lambda t: np.eye(4) if t == rt.now else _translate(t-rt.now)
    def _translate(dt):
        T = np.eye(4)
        T[0, 3] = dt
        return T

    rt.sync = sync
    # At t=200 ms the previous observation is valid at the start, stale at
    # tick end. No post-step hook can rescue a rejected proposal here.
    before = rb.steps
    result = rt.clock_hold("planning")
    assert seen == [before] and rb.steps == before
    assert result and result[:2] == (False, "dynamic_obstacle_clearance")
    assert result[2]["anchor"] == "independent"
    # The periodic sampler must keep running during requests, even with no
    # moving near-field anchor selected.
    rb.steps = 8
    rt.after_step()
    assert seen == [before, 8]


def test_standoff_intersection_and_next_entry_counterexamples():
    """A rejected slide and a valid scalar end go through the same TRACE request."""
    from dataclasses import replace
    from traceplan.service import TraceService
    from traceplan.synthetic import make_request, standard_scenes, trivial_arm_check

    scene = standard_scenes()["S1"]
    end = scene["ends"][0]
    empty = replace(end, approach=end.R[:, 2], standoff=(0., .009))
    valid = replace(end, approach=end.R[:, 2], standoff=0.)
    req = make_request(scene, ends=[empty, valid], budget_ms=30_000)
    resp = TraceService({"device": "cpu", "clip_standoff": False}).plan(req, scene["snap"], trivial_arm_check)
    assert resp.result == "certified" and resp.end_index == 1
    assert {"end": 0, "why": "empty_standoff_range"} in resp.stats["ends_dropped"]


def _entry_command(xyz=None, *, profile="contact", rotation=None, skill="move_to_pose"):
    return dict(xyz_m=xyz, profile=profile, skill=skill, quaternion_wxyz=rotation)


def _handoff_rig(offset=None, accept=lambda s: True):
    """Exercise native pose conversion, end proposal and measured handoff with deterministic IK."""
    from reham.geometry import rotvec_to_mat
    from reham.agent.protocol import AgentProtocol

    N = SimpleNamespace
    m = object.__new__(PandaServo)
    bridge = m.bridge = object.__new__(AgentProtocol)
    bridge.hand_to_site = rotvec_to_mat([.25, -.3, .35])
    R = np.eye(3)
    p = np.zeros(3)
    q = np.r_[np.zeros(7), .04, -.04]
    m.rb = N(q=lambda: q, steps=0, grip_cmd=-1., eef_pose=lambda: (R, p),
             joint_vel=lambda: np.zeros(9))
    m._attach = lambda _: True
    m._refresh = lambda: None
    m._obstacle_stop = None
    m.gripper_command = "open"
    tm = N(_snapshot=lambda _: N(entities={}))
    batches = []

    def move(ends, *args, **kw):
        batches.append(list(ends))
        for index, e in enumerate(ends):
            s = max(.020, e.standoff[0]) if isinstance(e.standoff, tuple) else e.standoff
            if not accept(s):
                continue
            R[:] = e.R
            endpoint = np.array(e.p) - s * e.approach
            p[:] = endpoint if offset is None else endpoint + offset
            req = N(ends=ends, request_id="handoff1")
            resp = N(end_index=index, standoff=s, end_R=e.R, end_p=endpoint)
            tm.last_end = e
            tm.last_executed = (req, resp, e)
            m.rb.steps += 1
            return N(status="done")
        return None
    tm.move = move
    rm = N(limits=np.tile([-3., 3.], (9, 1)), solve_ik=lambda *a, **kw: np.zeros((1, 7)))
    m.h = N(rb=m.rb, tm=tm, rm=rm, held=None, last_move={}, motion=m, turbo_parts=set())
    return m, batches


@pytest.mark.parametrize("scenario", ["positive_lower_bound", "hard_only", "relative_flip",
                                      "mixed_profiles", "checkpoint", "no_successor", "measured_entry"])
def test_transit_next_entry_from_certified_end_and_measured_pose(scenario):
    from reham.geometry import mat_to_quat_wxyz, quat_wxyz_to_mat, rotvec_to_mat

    m, batches = _handoff_rig(offset=np.array([-.006, 0, 0]) if scenario == "measured_entry" else None)
    flip = mat_to_quat_wxyz(rotvec_to_mat([0., 0., np.pi]) @ m.bridge.hand_to_site.T)
    cases = {
        "positive_lower_bound": ([_entry_command([0., 0., -.085])], [0], "executable"),
        "hard_only": ([_entry_command([.078, 0., 0.])], [0], "executable"),
        "relative_flip": ([_entry_command([0., 0., .01], rotation=flip, skill="move_relative")], [], "infeasible"),
        "mixed_profiles": ([_entry_command([0., 0., .2]), _entry_command([0., 0., .2], profile="transit")],
                           [1], "executable"),
        "checkpoint": ([_entry_command([0., 0., -.085])], [], "pending_observation"),
        "no_successor": ([], [], "not_applicable"),
        "measured_entry": ([_entry_command([.078, 0., 0.])], [], "infeasible"),
    }
    candidates, expected, status = cases[scenario]
    seg = dict(id="s0", object=None, checkpoint="observe" if scenario == "checkpoint" else "none",
               candidates=[_entry_command([0., 0., 0.], profile="transit")])
    nxt = dict(id="s1", object=None, candidates=candidates, checkpoint="none") if candidates else None
    result = execute_segment(m, seg, next_segment=nxt)
    assert result["ok"]
    assert result["next_entry"]["status"] == status
    assert result["next_entry"]["eligible_candidate_indices"] == expected
    if scenario not in ("checkpoint", "no_successor"):
        checks = result["next_entry"]["candidates"]
        assert [row["index"] for row in checks] == list(range(len(candidates)))
        for row, c in zip(checks, candidates):
            assert row["envelope_ok"] == (m.candidate_pose(c, *m.rb.eef_pose()) is not None)
    for ends in batches:
        assert all(np.allclose(e.R, np.eye(3)) for e in ends)
    s = result["standoff_m"]
    assert result["arrival_state"] == ("at_standoff" if s else "at_target")
    if scenario == "positive_lower_bound":
        assert .010 - 1e-9 <= s <= .030 + 1e-9
        assert np.isclose(s, .020) or np.isclose(s, .030)
    if scenario in ("hard_only", "checkpoint", "no_successor"):
        assert s == 0
    for field in ("requested_pose_wxyz", "realized_pose_wxyz"):
        value = np.asarray(result[field])
        np.testing.assert_allclose(quat_wxyz_to_mat(value[-4:]), m.bridge.hand_to_site.T, atol=1e-9)


def test_timed_transit_forwards_successor_through_scheduler():
    from reham.execution.clock import planning_clock
    from reham.execution.intercept import InterceptScheduler

    N = SimpleNamespace
    rb = N(control_wall_s=0., realtime_factor=1., compensate=lambda *a: 0, sim_time=0.)
    h = N(tm=FlightProbe(), rb=rb, log=lambda *a, **kw: None)
    rt = N(h=h, frame=None, entities=[], parts=set(), following=[])
    scheduler = InterceptScheduler(rt)
    nxt = {"id": "contact", "candidates": [_entry_command([.01, 0., 0.])]}
    def native(goals, name, *, next_segment=None):
        return next_segment
    def scheduled(goals, name, **kw):
        return scheduler.transit(native, goals, name, **kw)
    m = N(rb=rb, h=h, _transit=scheduled)
    with planning_clock(m):
        assert m._transit([], None, next_segment=nxt) is nxt
    assert m._transit is scheduled


def test_dynamic_entry_keeps_native_preview_contract_and_candidate_indices():
    from .test_reham_dyna_contact_window import rig as window_rig

    a, scheduler = window_rig(tilt=0.)
    m, _ = _handoff_rig()
    rt = scheduler.rt
    rt.now, rt.following = 0., []
    rt.reference = {"part": (np.eye(4), np.zeros(3))}
    rt.parts.update({"moving_contact", "twist"})
    rt.frame.ever_moved = True
    rt.h.rb = m.rb
    rt.h._finger = lambda: .02
    original = scheduler.check_dynamic_q
    def reject_right(q, f, t, **kwargs):
        if q[0] > .002:
            return {"reason": "dynamic_collision", "group": "arm", "anchor": "neighbor"}
        return original(q, f, t, **kwargs)
    scheduler.check_dynamic_q = reject_right
    q = np.zeros(7)
    R, p = m.rb.eef_pose()
    blocked = _entry_command([.01, 0., 0.], skill="move_relative")
    unpreviewed = _entry_command([0., 0., .01])  # world endpoint ends the moving contact frame
    clear = _entry_command([0., 0., .01], skill="move_relative")
    nxt = {"candidates": [blocked, unpreviewed, clear]}
    def preview(c):
        return scheduler._contact_path(q, R, p, 0., [{"candidates": [c]}], .02, "part")
    assert preview(blocked)["reason"] == "dynamic_collision"
    assert preview(unpreviewed) is None
    assert preview(clear) is None
    entry = scheduler.next_entry(m, nxt, R, p, {"handoff_ok": True})
    assert entry["status"] == "pending_contact" and entry["pending_contact_indices"] == [0, 2]
    assert entry["eligible_candidate_indices"] == []
    assert [(r["index"], r["envelope_ok"], r["preview_status"]) for r in entry["candidates"]] == [
        (0, True, "pending_contact"), (1, True, "not_previewed"), (2, True, "pending_contact")]
    assert scheduler.next_entry(m, nxt, R, p, {"handoff_ok": False})["status"] == "infeasible"
    paid = []
    rt.h.rb.compensate = lambda seconds, phase: paid.append((seconds, phase))
    rt.lost, rt.standoff = {}, None
    rt.orientation_lost = lambda: False
    rt.h.scene = SimpleNamespace(version=1)
    rt.h.tm = SimpleNamespace(cfg={"q_tol": .02})
    rt.h.log = lambda *a, **kw: None
    def authorized(i):
        branch = dict(nxt, candidates=[nxt["candidates"][i]], _candidate_indices=[i])
        return scheduler.check_contact_alternative(branch, [])
    assert authorized(0)["window_detail"]["reason"] == "dynamic_collision"
    assert authorized(1)["reason"] == "contact_not_previewed"
    assert authorized(2) is None
    assert len(paid) == 3 and all(t > 0 and why == "contact_certificate" for t, why in paid)


def test_fixed_standoff_retry_cannot_overwrite_outside_hard_interval():
    """A scheduler retry asks for 5 mm after a grasp witness; only s=0 is legal."""
    from reham.execution.intercept import InterceptScheduler, _Retry
    from .test_reham_dyna_contact_window import rig as window_rig
    from traceplan.contract import EndCandidate

    a, sch = window_rig(tilt=0.)
    m, _ = _handoff_rig()
    h, rt = sch.h, sch.rt
    a.linear_velocity = np.array([.0, .05, .0])
    rt.parts.add("twist")
    rt.now, rt.following, rt.reference = 0., [], {"part": (np.eye(4), np.zeros(3))}
    rt.target_pose = lambda t: (np.eye(3), np.zeros(3))
    rt.h.motion = m
    h.held, h.log, h.rb = None, lambda *a, **kw: None, m.rb
    h.rb.compensate = lambda *a: 0
    h.tm = FlightProbe(execute=lambda *a: None)
    submitted = []
    def observe(ends, *args, **kw):
        submitted.extend(float(e.standoff) for e in ends)
        return None
    h.tm.move = observe
    sch._alternate_phase = lambda *a: None
    sch._next_standoff = lambda *a: .005
    calls = []
    def transit(goals, name, **kw):
        calls.append(True)
        if len(calls) == 1:
            raise _Retry("interaction_window", actual_standoff_m=0., group="finger", anchor="part")
        i, R, p = goals[0]
        h.tm.propose([EndCandidate(R, p, approach=R[:, 2], standoff=0.)], "v3_transit")
        return False, "no_legal_retry", {}
    nxt = {"candidates": [_entry_command([0., 0., .080])]}
    sch.transit(transit, [(0, np.eye(3), np.zeros(3))], None, following=[nxt], next_segment=nxt)
    assert calls and not any(s > 1e-9 for s in submitted)


@pytest.mark.parametrize("reason, attempted_standoffs", [
    ("trace_conflict", [[0.], [(.020, .020)]]),
    ("settle_timeout", [[0.]]),
])
def test_only_planning_conflict_can_retry_hard_standoff(reason, attempted_standoffs):
    from reham.robots.panda.harness import StageFailure

    motion, _ = _handoff_rig()
    native_move = motion.h.tm.move
    attempts = []

    def reject_first_tier(ends, *args, **kwargs):
        attempts.append([e.standoff for e in ends])
        if len(attempts) == 1:
            raise StageFailure(reason)
        return native_move(ends, *args, **kwargs)

    motion.h.tm.move = reject_first_tier
    seg = dict(id="s0", object=None, candidates=[_entry_command([0., 0., 0.], profile="transit")])
    following = dict(id="s1", object=None, candidates=[_entry_command([.075, 0., 0.])])
    result = execute_segment(motion, seg, next_segment=following)
    assert attempts == attempted_standoffs
    if reason == "trace_conflict":
        assert result["ok"] and result["next_entry"]["eligible_candidate_indices"] == [0]
        assert result["standoff_m"] == pytest.approx(.020)
    else:
        assert not result["ok"] and result["reason"] == reason


@pytest.mark.parametrize("phase", ["clock_wait", "safe_wait", "terminal_settle"])
def test_wait_after_real_brake_holds_measured_stop(phase):
    from copy import deepcopy
    from .material_rig import PandaRuntime
    from reham.execution.intercept import InterceptScheduler
    from reham.robots.panda.step_gate import gate_for, terminal_settle

    rb = _ServoStand(gap=.3, inward=.1, jammed=False)
    stopped = Executor(rb, rb.model)._stop(rb.cm)
    assert stopped["brake_state"] == "stopped"
    assert stopped["brake_ticks"] == rb.steps == 1
    R, p = rb.eef_pose()
    posture = rb.q()[:7]
    brake = deepcopy(rb.step_audit)
    assert np.linalg.norm(rb.last_goal[1] - p) > .005

    # A zero-step refusal must retain the measured hold reference and the original
    # brake receipt. The prospective command is still checked on the retry.
    rb.step_pre = lambda *a: ("blocked_wait", {})
    rejected = gate_for(rb).hold_one("clock_wait")
    assert not rejected.executed and rejected.reason == "blocked_wait"
    assert rb.steps == 1 and rb.step_audit == brake
    rb.step_pre = None
    h = SimpleNamespace(rb=rb, close_execution=lambda: None)
    if phase == "clock_wait":
        for _ in range(19):
            assert PandaRuntime._world_hold(SimpleNamespace(h=h, gate=gate_for(rb)))[0]
    elif phase == "safe_wait":
        scheduler = InterceptScheduler.__new__(InterceptScheduler)
        scheduler.h, scheduler.rt = h, SimpleNamespace(now=0.)
        scheduler.check_tick = scheduler.check_dynamic_q = lambda *a, **kw: None
        scheduler._safe_wait(19, .04)
    else:
        assert terminal_settle(h, "finished") == ("finished", 10)
    assert rb.step_audit[:1] == brake
    for receipt in rb.step_audit[1:]:
        assert receipt["phase"] == phase and receipt["pre_status"] == receipt["post_status"] == "ok"
        np.testing.assert_array_equal(receipt["cmd_p"], p)
        np.testing.assert_array_equal(receipt["cmd_R"], R)
        np.testing.assert_array_equal(receipt["cmd_posture"], posture)
    assert np.linalg.norm(rb.eef_pose()[1] - p) < .001
