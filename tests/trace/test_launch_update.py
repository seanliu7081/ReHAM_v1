"""A launch wait must not retire or silently change a certified moving surface."""
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.execution import intercept
from reham.execution.intercept import _Retry, certify_dynamic_timed
from traceplan.contract import EndCandidate, Timed
from test_tick_motion import rig
from test_trace_session import make_session


ELBOW = np.full(3, .25)


def launch_rig(dt, monkeypatch):
    rt, q = rig(dt, crosses=False)
    rb = rt.h.rb
    rb.last_goal, rb.grip_cmd, rb.realtime_factor = rb.eef_pose(), -1., 1.
    rb.step_gate.cm = NS(command_trace=lambda *args: (q[None, :7], None))
    q[7:] = [.021, -.032]
    a = rt.tracks["passing"]
    a.center = ELBOW - [.040, 0., 0.]
    a.points = a.center[None].copy()
    a.linear_velocity[:] = 0.
    n = 10
    timed = Timed(np.arange(n) * dt, np.zeros((n, 3)), np.tile(np.eye(3), (n, 1, 1)),
                  np.zeros((n, 7)), np.zeros(n), np.zeros(n))
    # Preserve the three guarded staging ticks, but make certificate cost
    # deterministic. Fresh checks after these ticks can launch immediately.
    clock = NS(t=0.)
    monkeypatch.setattr(intercept, "monotonic", lambda: clock.t)
    costs = []
    rb.compensate = lambda seconds, phase: costs.append((seconds, phase))
    return rt, rb, timed, a, costs


@pytest.mark.parametrize("dt", [.05, 1 / 15])
@pytest.mark.parametrize("update", ["speed", "surface", "new", "spin"])
def test_same_name_does_not_cover_new_future_intersection(dt, update, monkeypatch):
    rt, rb, timed, a, costs = launch_rig(dt, monkeypatch)
    if update == "surface":
        a.center[0] -= .10
        a.points[:] = a.center
        a.linear_velocity[0] = .08
    assert certify_dynamic_timed(rt.h.checker, timed, 3 * dt, rt.entities, .04) is None

    def observe():
        if rb.steps != 3:
            return
        # The obstacle is still clear of the full first tick. The measured
        # change is in the future intersection of its path with the arm.
        if update == "speed":
            a.current_time = rt.now
            a.linear_velocity[0] = .08
        elif update == "surface":
            # An in-place collision geometry revision of the same exposure.
            a.points[0] = ELBOW - [.050, 0., 0.]
        elif update == "new":
            rt.tracks["second"] = replace(a, anchor_id="second", current_time=rt.now,
                                           linear_velocity=np.array([.08, 0., 0.]))
        else:
            a.current_time = rt.now
            a.center = ELBOW - [.020, 0., 0.]
            a.angular_velocity[2] = np.pi / (8 * dt)

    rb.after_step = observe
    with pytest.raises(_Retry) as stop:
        rt.scheduler._launch_certificate(timed, .04, None)
    assert stop.value.reason == "dynamic_path_blocked"
    assert stop.value.detail["group"] == "arm"
    assert stop.value.detail["anchor"] == ("second" if update == "new" else "passing")
    assert stop.value.detail["time_s"] > rt.now + dt
    assert rb.steps == len(rb.step_ledger.receipts) == 3
    assert all(r.phase == "safe_wait" and r.post_status == "ok" for r in rb.step_ledger.receipts)
    assert costs == [(0., "certificate")] * 2


@pytest.mark.parametrize("change", ["lost", "missing", "replaced", "renamed", "future", "regression", "expired"])
def test_wait_cannot_replace_or_backdate_a_certificate_source(change, monkeypatch):
    rt, rb, timed, a, _ = launch_rig(.05, monkeypatch)
    # Leave enough room for the post-hold lost-reach check itself to pass.
    a.points[0] = a.center = ELBOW - [.1, 0., 0.]
    rb.steps = 10
    a.current_time = rt.now

    def observe():
        if rb.steps != 13:
            return
        if change == "lost":
            a.state = "UNTRACKED"
            rt.lost[a.anchor_id] = a
        elif change == "missing":
            rt.tracks.clear()
        elif change == "replaced":
            rt.tracks[a.anchor_id] = replace(a)
        elif change == "renamed":
            a.anchor_id = "replacement"
        elif change == "future":
            a.current_time = rt.now + .01
        elif change == "regression":
            a.current_time -= .01
        else:
            a.valid_until_s = rt.now + .1

    rb.after_step = observe
    with pytest.raises(_Retry) as stop:
        rt.scheduler._launch_certificate(timed, .04, None)
    assert stop.value.reason == ("expired_prediction" if change == "expired" else "anchor_tracking_lost")
    assert rb.steps == 13


@pytest.mark.parametrize("dt", [.05, 1 / 15])
@pytest.mark.parametrize("speed", [0., -.02])
def test_newer_consistent_evidence_allows_stationary_and_uniform_motion(dt, speed, monkeypatch):
    rt, rb, timed, a, costs = launch_rig(dt, monkeypatch)
    a.linear_velocity[0] = speed
    x0 = a.center.copy()
    # The object is observed on every hold. Same physical prediction,
    # not a reason to insert further waits. Include unequal native jaw slides.
    def observe():
        a.current_time = rt.now
        a.center = x0 + a.linear_velocity * rt.now
        a.points = a.center[None].copy()
        a.measured_transform[:3, 3] = a.linear_velocity * rt.now

    def collision(ck, path, finger):
        np.testing.assert_array_equal(finger, [[.021, -.032]])
        return ck.world_points(path, finger)

    rt.guarded_world_points = collision
    rb.after_step = observe
    assert rt.scheduler._launch_certificate(timed, .04, None) == pytest.approx(3 * dt)
    assert costs == [(0., "certificate")] and rb.steps == 3


def test_newly_lost_surface_is_checked_even_when_live_ids_have_not_changed(monkeypatch):
    rt, rb, timed, a, _ = launch_rig(.05, monkeypatch)
    def observe():
        if rb.steps == 3:
            # The lost patch's expanding reachable set intersects the arm
            # only later on the trajectory, beyond the next control tick.
            point = ELBOW - [.08, 0., 0.]
            rt.lost["other"] = replace(a, anchor_id="other", center=point, points=point[None])
    rb.after_step = observe
    with pytest.raises(_Retry) as stop:
        rt.scheduler._launch_certificate(timed, .04, None)
    assert stop.value.reason == "anchor_tracking_lost" and stop.value.detail["unseen"]["anchor"] == "other"


def test_compensated_overrun_cannot_forget_the_original_obstacle(monkeypatch):
    rt, rb, timed, _, _ = launch_rig(.05, monkeypatch)
    def overrun(seconds, phase):
        # Charge four physical holds for a certificate aiming three ticks ahead.
        rt.scheduler._safe_wait(4, .04)
        rt.tracks.clear()
    rb.compensate = overrun
    with pytest.raises(_Retry, match="anchor_tracking_lost"):
        rt.scheduler._launch_certificate(timed, .04, None)
    assert rb.steps == 4


@pytest.mark.parametrize("dt", [.05, 1 / 15])
def test_static_trace_success_cannot_reach_execution_with_an_obsolete_forecast(dt, monkeypatch):
    rt, rb, timed, a, _ = launch_rig(dt, monkeypatch)
    tm = make_session(dt, 1.)
    tm.h.rb, tm.h.checker, tm.h.ex = rb, rt.h.checker, NS()
    rt.h = rt.scheduler.h = tm.h
    rt.following = []
    tm.h._finger = lambda: .0265
    original = tm._svc.plan
    tm._svc.plan = lambda *args: replace(original(*args), timed=timed)
    events = []
    tm.h.log = lambda event, **data: events.append((event, data))

    def observe():
        if rb.steps == 3:
            a.current_time = rt.now
            a.linear_velocity[0] = .08
    rb.after_step = observe

    def native(goals, name):
        ok = tm.move([EndCandidate(R, p) for _, R, p in goals], name, grip=rb.grip_cmd)
        return bool(ok), "done" if ok else "rejected", {}

    result = rt.scheduler.transit(native, [(0, *rb.eef_pose())], "transit")
    assert not result[0] and not tm.h.commands
    assert any(event == "trace_result" and data["result"] == "certified" for event, data in events)
    assert any(event == "dyna_intercept_retry" and data["reason"] == "dynamic_path_blocked"
               for event, data in events)
    assert not any(event == "dyna_transit_certificate" for event, _ in events)
    assert all(r.phase == "safe_wait" and r.post_status == "ok" for r in rb.step_ledger.receipts)


def test_safe_forecast_revision_charges_each_full_recheck_once(monkeypatch):
    from reham.execution.clock import CheckedWaitClock
    rt, rb, timed, a, _ = launch_rig(.05, monkeypatch)
    times = iter([1., 1.075, 2., 2.075])
    monkeypatch.setattr(intercept, "monotonic", lambda: next(times))
    rb._fraction = 0.
    rb._hold_tick = lambda phase: rt.scheduler._safe_wait(1, .04)
    rb.compensate = lambda seconds, phase: CheckedWaitClock.compensate(rb, seconds, phase)
    def observe():
        if rb.steps == 1:
            a.current_time = rt.now
            a.linear_velocity[0] = -.08
    rb.after_step = observe
    # The new forecast invalidates the first slot while paying for it.
    # No artificial wait for that stale slot. 2 x .075 s = 3 checked ticks.
    assert rt.scheduler._launch_certificate(timed, .04, None) == pytest.approx(.15)
    assert rb.steps == 3 and rb._fraction == pytest.approx(0.)
