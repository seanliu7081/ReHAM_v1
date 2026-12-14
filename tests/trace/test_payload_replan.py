"""A stopped carry may receive one new certificate for its original material goal."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.execution.intercept import InterceptScheduler, _Retry
from reham.execution.motion import Attached
from reham.execution.payload import PayloadReleaseMachine
from reham.execution.trace import Flight, PayloadLaunch, SearchBudget, TraceSession


def test_solver_budget_never_replenishes_planning_or_zero_step_refusal(monkeypatch):
    wall = NS(now=10.)
    monkeypatch.setattr("reham.execution.trace.time.monotonic", lambda: wall.now)
    search, rb = SearchBudget(1500.), NS(steps=0)
    assert search.begin() == 11.5
    wall.now += .5
    with search.execution(rb):
        wall.now += .2
    assert search.begin() == 11.5
    with search.execution(rb):
        rb.steps += 4
        wall.now += 8.
    assert search.begin() - wall.now == pytest.approx(.8)


def test_phase_holds_only_exclude_executed_ticks_from_shared_solver_budget(monkeypatch):
    wall, rb = NS(now=20.), NS(steps=0)
    monkeypatch.setattr("reham.execution.trace.time.monotonic", lambda: wall.now)
    search = SearchBudget(1000.)
    search.begin()
    wall.now += .3  # Preview and selecting a candidate still cost solver time.

    def hold(phase, **checks):
        assert phase == "safe_wait" and set(checks) == {"pre", "post"}
        if rb.steps == 2:
            wall.now += .1
            return NS(ok=False, reason="intrusion", detail={})
        wall.now += 2.
        rb.steps += 1
        return NS(ok=True)

    rt = NS(h=NS(rb=rb), gate=NS(hold_one=hold))
    with pytest.raises(_Retry, match="dynamic_wait_blocked"):
        InterceptScheduler(rt)._safe_wait(3, .04, search=search)
    assert rb.steps == 2
    assert search.begin() - wall.now == pytest.approx(.6)


@pytest.mark.parametrize("change", ["geometry", "owner", "commit", "pending", "unknown_drive", "lost",
                                    "unbraked", "moving", "terminal", "deadline", "clock", "unchanged",
                                    "wrong_goal", "no_action", "twice", "unsafe_to_wait", "require_reobserve"])
def test_carry_replans_once_only_for_same_goal_and_owner(change):
    tm = TraceSession.__new__(TraceSession)
    tm._flight, tm.budget_ms = Flight(), 1000.
    rb = NS(steps=0, dt_s=.05, joint_vel=lambda: np.zeros(7))
    h = tm.h = NS(rb=rb, tm=tm, objects={}, checker=NS(), log=lambda *a, **kw: None)
    rt = NS(h=h, frame=None, entities=[], now=0., handoff="old", standoff="old")
    scheduler = InterceptScheduler(rt)
    h.held, h.objects[7] = 7, object()
    h.checker.attached = Attached(7, np.ones((4, 3))*.01, 0.)
    release = PayloadReleaseMachine()
    release.commit("close", 2)
    release.attach()
    rb.steps, rb.brake_state = 10, "stopped"
    h.motion = NS(gripper_command="close", release_machine=release)
    calls = []
    goals = [(i, np.eye(3), np.array([0., .04, .06 + i*.02])) for i in (2, 4)]
    def sync(*, force):
        assert force
        if change == "lost":
            release.uncertain(rb.steps)

    rt.sync = sync
    def carry(requested, name):
        calls.append((list(requested), tm._flight.search))
        if len(calls) == 2 and change != "twice":
            return True, "arrived", {"candidate": 4}
        first = rb.steps + 1
        tm.last_carry = PayloadLaunch.capture(h, NS(v3_index=5 if change == "wrong_goal" else 4))
        if change != "no_action":
            rb.steps += 5
        if change != "unchanged":
            h.checker.attached.pts_site[0, 0] += .01
        if change == "owner":
            h.objects[7] = object()
        elif change == "commit":
            release.commit("close", rb.steps)
        elif change == "pending":
            release.begin_open(.03, np.eye(3), np.zeros(3))
        elif change == "unknown_drive":
            rb.step_ledger = NS(pending=object())
        elif change == "moving":
            rb.joint_vel = lambda: np.full(9, .06)
        elif change == "terminal":
            rb.latched_terminal = True
        elif change == "deadline":
            tm._flight.search.deadline_s = -1.
        return False, "dynamic_stop", {"require_reobserve": change == "require_reobserve", "detail": dict(
            unsafe_to_wait=change == "unsafe_to_wait",
            reason="payload_changed", first_step=first, last_step=rb.steps + int(change == "clock"),
            brake_state="unknown" if change == "unbraked" else "stopped")}
    success, reason, detail = scheduler.transit(carry, goals, "part")
    if change in ("geometry", "twice"):
        assert len(calls) == 2 and calls[1][1] is calls[0][1]
        assert len(calls[1][0]) == 1 and calls[1][0][0] is goals[1]
        assert rt.handoff is rt.standoff is None and detail["payload_replanned"]
        assert success == (change == "geometry")
    else:
        assert len(calls) == 1 and not success and reason == "dynamic_stop"
