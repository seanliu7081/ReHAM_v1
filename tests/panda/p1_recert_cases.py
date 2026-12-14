"""Measured standoffs exercise F3, one local recertification and replay after a refusal."""
from reham.execution.control import execute_segment

import numpy as np
import pytest

from reham.geometry import mat_to_quat_wxyz, rotvec_to_mat
from .test_exec_guard_and_handoff import _entry_command, _handoff_rig


def _standoff_attempt(lag, case):
    # Coarse global planning can certify the 20 mm standoff. From there, the
    # exact target only has a feasible short route in the positive control.
    arrived = False
    def feasible(distance):
        nonlocal arrived
        if abs(distance - .020) < 1e-9:
            arrived = True
            return True
        return arrived and distance == 0 and case == "solvable"
    motion, batches = _handoff_rig(accept=feasible)
    # A measured axial undershoot beyond 105 mm total exceeds the
    # bounded F3 extension. A fresh exact-end route can recover the span.
    measured = motion.rb.eef_pose
    def pose():
        R, p = measured()
        if lag and np.isclose(p[2], -.020):
            return R, p - [0., 0., .011]
        return R, p
    motion.rb.eef_pose = pose
    seg = dict(id="transit", object=None, candidates=[_entry_command([0., 0., 0.], profile="transit")])
    absolute = _entry_command([0., 0., .075])
    if case == "relative":
        absolute = _entry_command([0., 0., .085], skill="move_relative")
    elif case == "rotation":
        rot = rotvec_to_mat([.7, 0., 0.]) @ motion.bridge.hand_to_site.T
        absolute = _entry_command([0., 0., .075], rotation=mat_to_quat_wxyz(rot))
    elif case == "unresolved":
        absolute = _entry_command()
        absolute["anchor_id"] = "missing"
    successor = dict(id="contact", object=None, candidates=[absolute])
    result = execute_segment(motion, seg, next_segment=successor)
    return result, batches


@pytest.mark.parametrize("lag", [False, True], ids=["within_relay", "outside_relay"])
@pytest.mark.parametrize("case", ["solvable", "blocked", "relative", "rotation", "unresolved"])
def test_local_standoff_recert_only_when_absolute_successor_can_fit(lag, case):
    result, batches = _standoff_attempt(lag, case)
    assert result["ok"]
    absolute = case in {"solvable", "blocked"}
    expected_attempts = int(lag and absolute)
    success = bool(expected_attempts and case == "solvable")
    assert (result["next_entry"]["status"] == "executable") == (success or (absolute and not lag))
    receipt = result.get("local_standoff_recert", {})
    assert receipt.get("attempts", 0) == expected_attempts
    assert receipt.get("motion_steps", 0) == int(success)
    if expected_attempts:
        assert batches[-1] and all(end.standoff == 0 for end in batches[-1])
    assert result["actions"] == 1 + int(success)


def _fixed_queue_recert_pair(short_route, lag=True):
    """The replay returns one recovery queue on a pause, or finish after the contact succeeds."""
    from time import monotonic
    from types import SimpleNamespace
    from .rig_session import run_rig
    from reham.robots.panda.step_gate import gate_for, ProposedCommand
    from reham.agent.protocol import AgentProtocol
    from reham.agent.actions import compile_dsl
    from .test_exec_guard_and_handoff import _audited_servo

    m, commands = _audited_servo()
    h, rb = m.h, m.rb
    standard_ops = ["T 0,0,.025 keep", "C 0,0,.100 keep"]
    bridge = AgentProtocol.__new__(AgentProtocol)
    bridge.hand_to_site = np.eye(3)
    bridge.active_anchors = {}
    bridge.measured_pose = lambda: [*rb.eef_pose()[1], 1., 0., 0., 0.]
    calls, events = [], []
    def request(frames, context):
        reason = context["feedback"]["reason"]
        calls.append(reason)
        assert len(calls) <= 3
        finish = reason == "batch_complete"
        ops = [] if finish else standard_ops
        return compile_dsl(dict(s="done" if finish else "exec", why="fixed replay", ops=ops,
                                meas=[], boxes=None), frame_id=rb.steps, views={})
    m.bridge = bridge
    h.ledger, h.timing, h.max_wall_s = [], {}, 60.
    h.elapsed = lambda: monotonic() - started
    h.log = lambda event, **kw: events.append(dict(event=event, **kw))
    h.capture = lambda cam: SimpleNamespace(step=rb.steps)
    h.last_move = {}
    h.rm.solve_ik = lambda *a, **kw: np.zeros((1, 7))
    m.observe = m.set_obstacles = m._refresh = lambda *a: None
    m._attach = lambda name: True
    tm = h.tm = SimpleNamespace(_snapshot=lambda tag: SimpleNamespace(entities={}))
    if lag:
        apply = rb.env.step
        def initial_lag(command):
            # Record actual command through the same gate. Only the plant's
            # response to the first trajectory step undershoots by 11 mm.
            observed = command.copy()
            if not rb.steps:
                observed[2] -= .011
            return apply(observed)
        rb.env.step = initial_lag
    at_standoff = False
    def plan_and_step(ends, tag, **kwargs):
        nonlocal at_standoff
        if tag == "local_standoff":
            assert kwargs["single_request"]
            if not short_route:
                return None
        for end in ends:
            distance = float(end.standoff[0] if isinstance(end.standoff, tuple) else end.standoff)
            if not np.isclose(distance, .020) and not (at_standoff and distance == 0.):
                continue
            p = end.p - distance * end.approach
            proposed = ProposedCommand(end.R, p, rb.posture, rb.grip_cmd)
            tick = gate_for(rb).commit_one(proposed, "trajectory", q_pred=rb.q()[:7])
            assert tick.ok
            at_standoff = True
            tm.last_executed = (None, SimpleNamespace(standoff=distance), end)
            return SimpleNamespace(status="done")
    tm.move = plan_and_step
    started = monotonic()
    status = run_rig(h, m, request)
    assert len(h.astra.calls) == len(calls)
    elapsed = monotonic() - started
    segments = [e for e in events if e["event"] == "v3_segment_end"]
    receipt = segments[0]["result"].get("local_standoff_recert", {})
    assert status == "finished" and np.linalg.norm(rb.eef_pose()[1] - [0., 0., .100]) <= .002
    assert rb.steps == len(commands) == len(rb.step_audit)
    unguarded = sum(r["pre_status"] != "ok" or r["post_status"] != "ok" for r in rb.step_audit)
    assert unguarded == 0
    continued = any(e["queue"] == 1 and e["index"] == 1 and e["result"]["ok"] and
                    e["result"]["actions"] > 0 for e in segments)
    return dict(short_route=short_route, calls=len(calls), fixed_reply_feedback=calls, wall_s=elapsed,
                triggers=int(bool(receipt)), attempts=receipt.get("attempts", 0),
                corrected_motion_steps=receipt.get("motion_steps", 0), continued=int(continued),
                actual_steps=rb.steps, unguarded_steps=unguarded, live_model_calls=0)


def test_fixed_queue_local_recert_saves_one_fixed_reply():
    direct = _fixed_queue_recert_pair(False, lag=False)
    blocked = _fixed_queue_recert_pair(False)
    recovered = _fixed_queue_recert_pair(True)
    assert direct["calls"] == 2 and direct["attempts"] == 0 and direct["continued"] == 1
    assert blocked["calls"] == 3 and blocked["attempts"] == 1 and blocked["continued"] == 0
    assert blocked["fixed_reply_feedback"][1] == "next_entry_infeasible"
    assert recovered["calls"] == 2
    assert (recovered["attempts"], recovered["continued"], recovered["corrected_motion_steps"]) == (1, 1, 1)
