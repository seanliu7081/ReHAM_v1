"""Shared episode and execution behavior, independent of either simulator."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.agent.llm import AstraError
from reham.agent.loop import run_episode
from reham.agent.budget import EpisodeBudget
from reham.agent.policy import DEFAULT_POLICY
from reham.execution.payload import PayloadReleaseMachine
from reham.execution.batch import ActionBatch, TransitObstacleMap
from reham.execution.clock import UnsafeClockWait
from reham.execution.engine import GraspHistory
from reham.execution.steps import issue_step
from reham.perception.frames import Frame, FrameSet
from reham.agent.actions import compile_dsl, ProtocolRepairError


def batch(*ops, meas=(), status="exec"):
    return compile_dsl(dict(s=status, ops=list(ops), meas=list(meas), boxes=None, why="test"),
                       frame_id=0, views={"external": (512, 512), "wrist": (512, 512)})


class Port:
    """Script observations and single segment outcomes around the real episode loop."""
    views = ("external", "wrist")

    def __init__(self, replies, results=()):
        self.replies, self.results = iter(replies), iter(results)
        self.contexts, self.sent, self.events = [], [], []
        rb = NS(steps=0, finger_opening=lambda: .022, eef_pose=lambda: (np.eye(3), np.array([0., 0., .1])))
        h = NS(rb=rb, max_wall_s=None, elapsed=lambda: .2, ledger=[], timing={},
               astra=NS(calls=[]), finished=False, log=lambda event, **kw: self.events.append(event))
        self.h, self.policy = h, DEFAULT_POLICY
        self.protocol = NS(active_anchors={}, measured_pose=lambda: [0, 0, .1, 1, 0, 0, 0])
        self.motion = NS(gripper_command="keep", set_obstacles=lambda value: None,
                         release_machine=PayloadReleaseMachine(), clear_view_retract=lambda *a: None,
                         settle_hold=lambda n: (n, None), holds_object=lambda: False)
        self.budget = EpisodeBudget(h, .05)
        self.world = NS(h=h, dt_s=.05, tracks={}, execute=self.run_segment, record_segment=lambda *a: None)

    def capture(self):
        K = np.array([[10., 0., 4.], [0., 10., 4.], [0., 0., 1.]])
        return FrameSet(self.views, [
            Frame(name, np.zeros((8, 8, 3), np.uint8), np.full((8, 8), .1), K, np.eye(4),
                  np.zeros((8, 8), bool), self.h.rb.steps, np.zeros(9), dt_s=.05) for name in self.views])

    def observe(self, frames):
        assert frames.step == self.h.rb.steps

    def decide(self, frames, context, captured):
        self.contexts.append(context)
        self.h.astra.calls.append({})
        ans = next(self.replies)
        if isinstance(ans, Exception):
            raise ans
        ans = dict(ans, frame_id=frames.step)
        parsed = ActionBatch.parse(ans, frames.step)
        measured = self.measure(frames, parsed.measurements, captured) if parsed.measurements else None
        return ans, parsed, measured

    def measure(self, frames, requests, captured):
        assert frames.step == requests[0]["frame_id"]
        return dict(results=[dict(id=requests[0]["id"], status="ok")], status="ok",
                    captured_at_s=captured, elapsed_s=.03)

    def run_segment(self, motion, segment, anchors, measurements, remaining):
        self.sent.append((segment, measurements))
        result = dict(ok=True, reason="reached", actions=1, candidate=0)
        result.update(next(self.results))
        self.h.rb.steps += result["actions"]
        return result


def test_inline_measure_and_checkpoint_preserve_pending_intents():
    a = batch("close obj=part @held", "T @p+0,0,.04 down30", meas=["p: wrist 10,20"])
    p = Port([a, batch(status="done")], [{}])
    assert run_episode(p, p.capture()) == "finished"
    assert p.h.finished and len(p.sent) == 1
    assert p.sent[0][1] == [dict(id="p", status="ok")]
    assert p.events.index("v3_measure") < p.events.index("v3_segment_start")
    c = p.contexts[1]
    assert c["feedback"]["reason"] == "visual_checkpoint"
    assert c["feedback"]["evidence"]["object"] == "part"
    pending, = c["queue_remaining"]
    action, = pending["candidates"]
    assert action["anchor_id"] == "p" and action["offset_xyz_m"] == [0, 0, .04]
    assert "_eligible_indices" not in pending
    assert p.h.timing["measure"] == .03


def test_original_index_survives_successor_filter():
    a = batch("T 0,0,.3", "C 0,0,.2 | C 0,0,.25")
    p = Port([a, batch(status="done")], [
        dict(next_entry=dict(status="executable", eligible_candidate_indices=[1])), dict(candidate=1)])
    assert run_episode(p, p.capture()) == "finished"
    assert p.sent[1][0]["_eligible_indices"] == [1]
    assert len(p.sent[1][0]["candidates"]) == 2
    assert "_eligible_indices" not in a["segments"][1]


def test_pending_contact_uses_original_wire_indices_and_does_not_modify_answer():
    a = batch("T 0,0,.3", "C 0,0,.2 | C d 0,0,.02 | T 0,0,.1", "wait 1")
    entry = dict(status="pending_contact", eligible_candidate_indices=[2],
                 pending_contact_indices=[1], contact_anchor="tray")
    p = Port([a, batch(status="done")], [dict(next_entry=entry), dict(candidate=1), {}])
    assert run_episode(p, p.capture()) == "finished"
    selected = p.sent[1][0]
    assert selected["_eligible_indices"] == [1, 2]
    assert selected["_pending_contact"] == {1: "tray"}
    assert len(selected["candidates"]) == 3
    for seg in [a["segments"][1], p.sent[2][0]]:
        assert "_eligible_indices" not in seg and "_pending_contact" not in seg


def test_review_counts_guarded_retreat_after_zero_step_refusal():
    from reham.agent.finish import Finish
    from reham.execution.engine import ExecutionEngine
    from reham.execution.material import MaterialRuntime

    p = Port([], [dict(ok=False, reason="expired_prediction", actions=0)])
    rb, world = p.h.rb, p.world
    world.frame, world.tracker, world.entities = None, None, {"part"}
    world.is_safe_to_wait_world = lambda: rb.steps > 0
    world.record_segment = lambda *args: MaterialRuntime.record_segment(world, *args)

    def retreat(command, *args):
        issue_step(rb, [0.], lambda: None, phase=command["_step_phase"])
        rb.step_ledger.receipts[-1].post_status = "ok"
        return True, "reached", {}

    p.motion.stationary_contact = retreat
    finish = Finish(reviewed=True)
    engine = ExecutionEngine(p, finish)
    status, feedback = engine.execute(ActionBatch.parse(batch("wait 1"), 0), 1, [], [])
    assert status is None and feedback["reason"] == "expired_prediction"
    assert feedback["evidence"]["attempted_steps"] == 0
    assert feedback["evidence"]["recovery_steps"] == p.h.ledger[-1]["actions"] == 1
    assert not finish.reviewed and finish.relevant_step == 1 and finish.settle_required


@pytest.mark.parametrize("advanced", [0, 3])
def test_unsafe_wait_ends_the_segment_and_preserves_the_first_rejection(advanced):
    p = Port([batch("T 0,0,.3", "C d 0,0,-.02")])
    events = []
    p.h.log = lambda event, **kw: events.append((event, kw))

    def interrupted(*args):
        p.h.rb.steps += advanced
        p.h.rb.step_candidate_index = 0
        raise UnsafeClockWait("planning", "obstacle_clearance", {"minimum": .005})

    p.world.execute = interrupted
    with pytest.raises(UnsafeClockWait, match="obstacle_clearance"):
        run_episode(p, p.capture())
    start, end = [row for kind, row in events if kind.startswith("v3_segment_")]
    assert {k: end[k] for k in start} == start
    assert end["result"] == dict(ok=False, actions=advanced, candidate=0, pending_step=None,
                                 reason="obstacle_clearance", clock_reason="planning")
    assert len(p.contexts) == 1 and not p.h.finished


def test_measurement_turn_has_no_actuation_and_repair_bounded():
    measure = batch(status="meas", meas=["p: external 4,7"])
    p = Port([measure, ProtocolRepairError("bad"), ProtocolRepairError("bad")])
    assert run_episode(p, p.capture()) == "blocked"
    assert not p.h.ledger and not p.sent
    assert p.contexts[1]["feedback"]["request_ids"] == ["p"]
    assert p.contexts[2]["feedback"]["kind"] == "protocol_error"
    assert len(p.contexts) == 3


@pytest.mark.parametrize("code, status", [("budget", "call_budget"), ("transport", "model_error")])
def test_model_error_finishes_without_simulator_steps(code, status):
    p = Port([AstraError("failed", code=code)])
    assert run_episode(p, p.capture()) == status
    assert p.h.rb.steps == 0 and p.h.model_error.code == code


def test_stop_before_successor_or_model_request():
    p = Port([batch("close", "open")], [dict(ok=False, reason="no_feasible_brake", actions=0)])
    assert run_episode(p, p.capture()) == "no_feasible_brake"
    assert len(p.sent) == 1 and len(p.contexts) == 1


@pytest.mark.parametrize("actions,ok", [(0, False), (3, False), (3, True)])
def test_semantic_release_requires_confirmed_motion(actions, ok):
    g = GraspHistory(last_grasp="box")
    g.update({}, dict(skill="set_gripper", gripper="open"),
             dict(ok=ok, reason="arrived" if ok else "stalled", actions=actions))
    assert g.release_settled is ok
    assert (g.last_release if ok else g.last_grasp) == "box"
    assert (g.last_grasp if ok else g.last_release) is None


def test_same_frame_and_obstacle_version_are_required():
    with pytest.raises(ValueError):
        FrameSet(["a", "b"], [NS(step=1), NS(step=2)])
    with pytest.raises(ValueError):
        ActionBatch.parse(dict(status="execute", segments=[], measurements=[], obstacle_map=None), 0)
    m = TransitObstacleMap()
    m.update(dict(avoid_boxes=[{"x": 1}], clearance_m=.02), 17)
    m.snapshot()["avoid_boxes"].clear()
    m.update(None, 18)
    assert m.snapshot()["avoid_boxes"] and m.updated_at_step == 17 and m.revision == 1


@pytest.mark.parametrize("host_step", [0, 1])
def test_interrupted_step_is_reconciled_after_host_reset(host_step):
    rb = NS(steps=0, step_queue=5, step_candidate_index=2)
    def terminate():
        raise EOFError
    with pytest.raises(EOFError):
        issue_step(rb, [1.], terminate)
    with pytest.raises(RuntimeError):
        issue_step(rb, [1.], lambda: 1)
    assert rb.steps == 0 and rb.step_ledger.pending.candidate == 2
    rb.step_ledger.reconcile_terminal(host_step)
    assert rb.step_ledger.summary() == dict(issued=1, executed=host_step, acknowledged=0, unresolved=0)


def test_invalid_command_rejected_before_publish():
    rb = NS(steps=0)
    with pytest.raises(ValueError):
        issue_step(rb, [float("nan")], lambda: pytest.fail("must not reach actuator"))
    assert issue_step(rb, [0.], lambda: "frame") == "frame"
    assert rb.steps == 1
