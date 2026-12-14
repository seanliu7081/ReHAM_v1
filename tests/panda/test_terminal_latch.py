"""A stopped review must remain distinguishable from a refused evaluator hold."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from reham.benchmarks.mujoco.episodes import settle
from reham.execution.steps import TickResult
from reham.offline.terminal import terminal_window
from reham.robots.panda.sim_iface import SimRobot


def _harness():
    rb = SimRobot.__new__(SimRobot)
    rb.steps = 1038
    rb.step_gate = SimpleNamespace(hold_one=Mock())
    events = []
    h = SimpleNamespace(rb=rb, close_execution=Mock(),
                        log=lambda event, **data: events.append(dict(step=rb.steps, event=event, **data)))
    return h, events


def _settle(h, policy_status):
    active = h.rb.steps
    h.log("policy_end", status=policy_status, finished=False)
    reason, passed = settle(h, policy_status)
    h.close_execution.assert_called_once_with()
    return dict(policy_active_steps=active, sim_steps=h.rb.steps, terminal_observation_steps=h.rb.steps-active,
                settle_steps=passed, status=reason, policy_finished=False, success=False, strict_dynamic_success=False)


@pytest.mark.parametrize("review_executed", [False, True])
def test_review_refusal_before_settle_is_a_prior_latch_not_a_host_attempt(review_executed):
    h, events = _harness()
    rb = h.rb

    def review(phase):
        assert phase == "review_hold"
        rb.steps += int(review_executed)
        return TickResult(review_executed, False, "obstacle_clearance", {"group": "finger"})

    rb.step_gate.hold_one.side_effect = review
    assert rb.step_hold(1) == 0 and rb.latched_terminal
    h.log("finish_unconfirmed", reason="settle_interrupted", held_steps=0)
    summary = _settle(h, "finish_unconfirmed")
    rb.step_gate.hold_one.assert_called_once_with("review_hold")
    assert rb.steps == summary["policy_active_steps"] == 1038 + int(review_executed)
    assert events[-1] == dict(event="terminal_settle_stop", step=rb.steps, passed=0,
                              reason="obstacle_clearance",
                              detail=dict(latched_terminal=True, policy_status="finish_unconfirmed", attempted=False))
    assert terminal_window(summary, events, allow_stop=True) == (0, 0, True, None)
    with pytest.raises(ValueError):
        terminal_window(summary, events[:-1], allow_stop=True)
    with pytest.raises(ValueError):
        terminal_window(summary, events)


@pytest.mark.parametrize("status", ["unsafe_to_wait", "no_feasible_brake"])
@pytest.mark.parametrize("latched", [False, True])
def test_existing_safety_endpoint_remains_the_only_stop_evidence(status, latched):
    h, events = _harness()
    h.rb.latched_terminal, h.rb.brake_state = latched, status
    h.log("clock_safety_stop", reason="dynamic_obstacle_clearance")
    summary = _settle(h, status)
    h.rb.step_gate.hold_one.assert_not_called()
    assert summary["status"] == status
    assert [e["event"] for e in events] == ["clock_safety_stop", "policy_end"]
    assert terminal_window(summary, events, allow_stop=True) == (0, 0, True, None)


@pytest.mark.parametrize("executed", [False, True])
def test_new_settle_refusal_preserves_real_precheck_or_postcheck(executed):
    h, events = _harness()

    def refuse(phase):
        assert phase == "terminal_settle"
        h.rb.steps += int(executed)
        return TickResult(executed, False, "obstacle_clearance", {"group": "finger"})

    h.rb.step_gate.hold_one.side_effect = refuse
    summary = _settle(h, "finish_unconfirmed")
    h.rb.step_gate.hold_one.assert_called_once_with("terminal_settle")
    assert events[-1]["detail"] == {"group": "finger"}
    assert terminal_window(summary, events, allow_stop=True) == (
        int(executed), 0, True, "obstacle_clearance" if executed else None)
