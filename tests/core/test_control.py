"""Adversarial tests at the sole native command admission boundary."""
from types import SimpleNamespace

import numpy as np
import pytest

from reham.execution.steps import StepCommitGate, StepLedger, issue_step
from reham.execution.payload import PayloadReleaseMachine


class Drive(StepCommitGate):
    def _wire(self, cmd):
        return cmd.wire

    def _predict(self, cmd):
        return np.full(7, cmd.wire[0])

    def _send(self, cmd, phase):
        issue_step(self.robot, cmd.wire, self.robot.transport, phase)


def rig():
    rb = SimpleNamespace(steps=0, step_ledger=StepLedger(), q=lambda: np.zeros(9),
                         episode_id="test", step_queue=2, step_segment_id="S1",
                         step_candidate_index=4, transport=lambda: None)
    return rb, Drive(rb), SimpleNamespace(wire=np.array([.1, .2]), grip=1.)


def test_bound_transport_rejects_bypass_and_duplicate_owners():
    rb, gate, cmd = rig()
    rb.step_ledger.bind(gate)
    sent = []
    rb.transport = lambda: sent.append(True)
    with pytest.raises(RuntimeError, match="admission"):
        issue_step(rb, cmd.wire, rb.transport, "contact")
    with pytest.raises(RuntimeError, match="owner"):
        Drive(rb).commit_one(cmd, "gripper")
    with pytest.raises(RuntimeError, match="owner"):
        rb.step_ledger.bind(Drive(rb))
    assert sent == [] and rb.step_ledger.receipts == []
    assert gate.commit_one(cmd, "contact").ok
    assert sent == [True] and len(rb.step_ledger.receipts) == 1


@pytest.mark.parametrize("cause", ["ok", "after_step", "refused", "nested"])
def test_wait_accounts_for_physical_escape_and_clears_attribution_on_exit(cause):
    from collections import Counter
    from reham.execution.clock import CheckedWaitClock, UnsafeClockWait

    rb, gate, cmd = rig()
    rb.step_ledger.bind(gate)
    rb._request, rb._extra = None, Counter()

    def hold(reason):
        if cause == "nested":
            CheckedWaitClock._hold_tick(rb, "planning")
        if cause == "refused":
            return False, "unsafe_to_wait", {}
        assert gate.commit_one(cmd, "escape").ok
        if cause == "after_step":
            raise RuntimeError("postcheck interrupted")
        return True, "clock_escape_lift", {}

    rb.clock_hold = hold
    if cause == "ok":
        CheckedWaitClock._hold_tick(rb, "model")
    else:
        with pytest.raises(UnsafeClockWait if cause == "refused" else RuntimeError):
            CheckedWaitClock._hold_tick(rb, "model")
    issued = int(cause in ("ok", "after_step"))
    assert rb.steps == rb._extra["model"] == issued and rb._extra["planning"] == 0
    assert gate.commit_one(cmd, "escape").ok
    rows = rb.step_ledger.receipts
    assert [r.clock_reason for r in rows] == ["model"] * issued + [None]
    assert all(r.phase == "escape" for r in rows)


def test_hooks_are_single_use_and_checked_against_the_wire():
    rb, gate, cmd = rig()
    rb.step_pre = lambda phase, cmd, q: cmd.wire.fill(.5)
    result = gate.commit_one(cmd, "contact")
    assert result.reason == "stale_step_prediction" and not result.executed
    assert not rb.steps and rb.step_ledger.receipts == []
    rb.step_pre = lambda *args: ("blocked", {})
    assert not gate.commit_one(cmd, "brake").executed
    rb.max_steps = 0
    assert gate.commit_one(cmd, "clock_wait").reason == "step_budget"
    assert not rb.steps and not rb.step_ledger.receipts


@pytest.mark.parametrize("role", ["attached", "measured_load"])
@pytest.mark.parametrize("where", ["pts_site", "guard_extra_site", "oid"])
def test_geometry_and_material_identity_are_part_of_the_entry(role, where):
    from reham.execution.control import retry_entry, retry_valid
    rb, _, _ = rig()
    release, checker = PayloadReleaseMachine(), SimpleNamespace()
    load = SimpleNamespace(pts_site=np.zeros((4, 3)), guard_extra_site=np.ones((1, 3)), oid=3)
    setattr(release if role == "measured_load" else checker, role, load)
    motion = SimpleNamespace(h=SimpleNamespace(checker=checker), release_machine=release, rb=rb)
    entry = retry_entry(motion)
    assert retry_valid(motion, entry, "obstacle_clearance", {})
    if where == "oid":
        load.oid = 4
    else:
        getattr(load, where)[0, 2] += .001
    assert not retry_valid(motion, entry, "obstacle_clearance", {})


def test_one_observation_after_execution_even_on_measured_stop():
    rb, gate, cmd = rig()
    ticks = []
    rb.after_step = lambda: ticks.append(rb.steps)
    rb.step_post = lambda phase, cmd: ("obstacle_clearance", {"body": "palm"})
    result = gate.commit_one(cmd, "review_hold")
    assert result.executed and not result.ok and ticks == [1]
    event, = rb.step_ledger.receipts
    assert (event.episode, event.queue, event.segment, event.candidate) == ("test", 2, "S1", 4)
    assert event.acknowledged and event.post_status == result.reason
    np.testing.assert_allclose(event.predicted, .1)
    assert rb._active_admission is rb._step_ticket is None


@pytest.mark.parametrize("actual", [0, 1])
def test_unacknowledged_terminal_step_is_never_retried(actual):
    rb, gate, cmd = rig()
    def interrupt():
        raise EOFError()
    rb.transport = interrupt
    with pytest.raises(EOFError):
        gate.commit_one(cmd, "gripper")
    event, = rb.step_ledger.receipts
    assert event.executed is None and event.interrupted and not event.acknowledged
    with pytest.raises(RuntimeError, match="acknowledgement"):
        gate.commit_one(cmd, "gripper")
    assert len(rb.step_ledger.receipts) == 1
    rb.step_ledger.reconcile_terminal(actual)
    assert event.executed == bool(actual)
    assert not event.acknowledged and not rb.steps


def test_opening_requires_unmasked_measured_separation():
    state = PayloadReleaseMachine()
    state.attach()
    pose = np.eye(3), np.array([0., 0., .2])
    state.begin_open(.018, *pose)
    state.finish_open()
    material = np.array([[0., 0., 0.], [.01, 0., 0.], [-.01, 0., 0.]])
    depth = np.array([[np.nan, np.nan, np.nan]])
    frame = SimpleNamespace(depth=depth, robot_mask=np.zeros_like(depth, bool),
                            project=lambda xyz: (np.column_stack((np.arange(3), np.zeros(3))), xyz[:,2]))
    def confirms(width=.072):
        return state.confirms_static([frame], material, *pose, width, stable=True)
    assert not confirms()
    depth.fill(.2)
    assert not confirms()
    depth.fill(.4)
    frame.robot_mask.fill(True)
    assert not confirms()
    frame.robot_mask.fill(False)
    assert not confirms(.02) and confirms()
    assert state.pending and state.confirm()
    assert state.state == "RELEASED"


@pytest.mark.parametrize("mode", ["measured_pose", "posture", "joint_vel", "prediction"])
def test_pre_hook_cannot_change_state_or_nullspace_and_still_issue(mode):
    rb, gate, cmd = rig()
    measured = np.zeros(9)
    velocity = np.zeros(9)
    rb.q = lambda: measured
    rb.joint_vel = lambda: velocity
    cmd.posture = np.zeros(7)
    def stale(phase, command, predicted):
        if mode == "posture":
            command.posture[-1] += .004
        elif mode == "prediction":
            predicted[0] -= .02
        elif mode == "joint_vel":
            velocity[4] += .1
        else:
            measured[3] += .001
    rb.step_pre = stale
    result = gate.commit_one(cmd, "trajectory")
    assert result.reason == "stale_step_prediction"
    assert not result.executed and not rb.step_ledger.receipts


def test_refreshed_clearance_cannot_waive_a_new_obstacle_or_reuse_the_old_gap():
    from reham.execution.recovery import SegmentClearance
    measured = np.r_[np.zeros(7), .03, -.03]
    rb = SimpleNamespace(steps=1, q=lambda: measured)
    first = SimpleNamespace(step=0)
    motion = SimpleNamespace(rb=rb, frames=(first,), h=SimpleNamespace(held=None))
    motion._contact_checker = lambda: first.step
    motion._refresh = lambda: setattr(first, "step", rb.steps)
    def clear(step, exclude, q, finger):
        row = (.020 if not step else .002, np.zeros(3), .005)
        return {"palm": row, "finger": (finger, row[1], .002)} if step else {"palm": row}
    motion._contact_clearances = clear
    motion._contact_obstacle = lambda *args: "obstacle_clearance"
    monitor = SegmentClearance(motion)
    assert monitor.check(None, measured[:7], measured[:7])[0] == "obstacle_clearance"
    assert monitor.initial["palm"][0] == .020 and "finger" not in monitor.initial
    measured[7:] = [.039, -.039]
    motion._contact_obstacle = lambda *args: None
    monitor.check(None, measured[:7], measured[:7], measured[:7])
    assert monitor.previous["finger"][0] == .039


@pytest.mark.parametrize("view", ["clear", "left_covered", "occupied", "stale", "unstable", "narrow"])
def test_static_pad_separation_needs_fresh_bilateral_free_space(view):
    from scipy.spatial import cKDTree
    release = PayloadReleaseMachine()
    release.attach()
    R, site = np.eye(3), np.array([0., 0., .5])
    release.commit("open", 10)
    release.begin_open(.044, R, site)
    release.finish_open()
    local = np.array([[x, y, 0.] for x in np.linspace(-.022, .022, 15)
                      for y in np.linspace(-.01, .01, 7)])
    release.opening_surface = (10, cKDTree(site + local))
    frame = SimpleNamespace(step=9 if view == "stale" else 10, depth=np.full((100, 100), .7),
                            robot_mask=np.zeros((100, 100), bool), meta={},
                            project=lambda xyz: (50. + 1000. * xyz[:,:2], xyz[:,2]))
    if view == "left_covered":
        frame.robot_mask[:,:50] = True
    if view == "occupied":
        frame.depth[:,80:] = .50
    width = .057 if view == "narrow" else .082
    accepted, _ = release.pad_separation([frame], local, R, site, width, view != "unstable",
                                         {"pad_y": .011, "pad_z": (-.019, .019)})
    assert accepted == (view == "clear")
    assert release.pending


@pytest.mark.parametrize("obstruction", ["none", "unobserved", "object", "stale", "dynamic"])
def test_visual_release_keeps_attached_geometry_without_two_measured_gaps(obstruction):
    from reham.perception.frames import Frame

    # A pinhole camera sees the top of a block 4 cm wide, with deeper returns
    # beyond each pad. There is no hand motion yet, just a stable open encoder.
    center, focal = 64., 500.
    K = np.array([[focal, 0., center], [0., focal, center], [0., 0., 1.]])
    frame = Frame("wrist", np.zeros((128, 128, 3), np.uint8), np.full((128, 128), .65), K,
                  np.eye(4), np.zeros((128, 128), bool), 9 if obstruction == "stale" else 10, np.zeros(9))
    frame.depth[48:80,44:84] = .5
    site, R = np.array([0., 0., .5]), np.eye(3)
    local = frame.backproject(frame.depth == .5, stride=3)[0] - site
    if obstruction == "unobserved":
        frame.robot_mask[:,88:] = True
    elif obstruction == "object":
        frame.depth[:,88:] = .5
    elif obstruction == "dynamic":
        frame.meta["dynamic_mask"] = frame.depth == .5

    release = PayloadReleaseMachine()
    release.attach()
    release.commit("open", 10)
    release.begin_open(.04, R, site)
    release.finish_open()
    release.observe_surface([frame], local)
    separated, evidence = release.pad_separation([frame], local, R, site, .082, True,
                                                  {"pad_y": .011, "pad_z": (-.019, .019)})
    assert not release.confirms_static([frame], local, R, site, .082, stable=True)
    assert separated == (obstruction == "none")
    if obstruction == "object":
        assert evidence["positive"]["occupied"] > 0
    assert release.pending


def test_coast_comparison_never_credits_noise_or_an_unseen_body():
    from reham.execution.recovery import coast_baseline

    def row(v):
        return (v, np.zeros(3), .005)
    last = {"arm": row(-.002), "palm": row(-.004)}
    drift = {"arm": row(-.003), "palm": row(-.003), "finger": row(-.005)}
    trial = {"arm": row(-.00295), "palm": row(-.002), "finger": row(-.004)}
    baseline = coast_baseline(trial, drift, last)
    assert baseline["arm"] is last["arm"]       # 50 micrometres is noise
    assert baseline["palm"] is last["palm"]     # drift already improves on measured
    assert baseline["finger"] is trial["finger"]
    trial["arm"] = row(-.0027)
    assert coast_baseline(trial, drift, last)["arm"] is drift["arm"]
