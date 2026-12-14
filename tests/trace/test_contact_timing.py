"""A contact branch has one clock owner, including after a staged interception."""
from collections import Counter
from copy import deepcopy
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.execution import intercept
from reham.execution.clock import CheckedWaitClock
from test_rim_exit import cmd, rig as contact_model, track
from test_tick_motion import rig as tick_rig


def setup(monkeypatch, dt):
    """Use the real IK preview, guard, clock, step ledger and handoff with a synthetic arm."""
    rt, q = tick_rig(dt, crosses=False)
    h, motion = rt.h, rt.motion
    rb = h.rb
    q[7:] = [.04, -.04]
    rb.step_gate.cm = NS(command_trace=lambda *a: (q[None, :7], None))
    rb.last_goal, rb.grip_cmd = rb.eef_pose(), -1.
    rb._fraction, rb.realtime_factor, rb._request, rb._extra = 0., 1., None, Counter()
    rb.clock_hold = rt.clock_hold
    rb._hold_tick = CheckedWaitClock._hold_tick.__get__(rb)
    rb.compensate = CheckedWaitClock.compensate.__get__(rb)
    a = rt.frame = rt.tracks["passing"]
    a.linear_velocity[:] = [.015, 0., 0.]
    rt.sync = lambda force=False: setattr(a, "current_time", rt.now)
    model = contact_model(.063).h
    h.motion, h.rm, h.cm, h.checker = motion, model.rm, model.cm, model.checker
    h.cm.dt = dt
    h._finger = lambda: .04
    h.scene = NS(version=1, lo=-np.ones(3), hi=np.ones(3))
    h.tm = NS(cfg={"q_tol": .02}, last_executed=None)
    motion.frames = [NS(step=0)]
    motion._contact_model = h.rm
    motion._self_collision = lambda q: False
    motion.contact_carrier = lambda: None
    motion.candidate_pose = lambda c, R, p: (R, p)
    motion._obstacle_stop = None
    motion.gripper_command = "open"
    clock = NS(now=0., calls=0, logs=[], ticks=2)
    h.log = lambda event, **kw: clock.logs.append((event, kw))
    monkeypatch.setattr(intercept, "monotonic", lambda: clock.now)
    move = dict(cmd("move_relative", xyz_m=[0., 0., .04]), id="lower", object=None)
    following = [dict(cmd("wait", max_steps=2), id="hold", object=None)]
    clock.branch_calls = 3 * (round(.04 / .025 / dt) + 2)
    solve = h.cm._dls

    def spend(*args):
        clock.calls += 1
        clock.now += clock.ticks * dt / clock.branch_calls
        return solve(*args)

    h.cm._dls = spend
    return rt, clock, move, following


def arrival(rt, move, following, *, staged=False):
    a = rt.frame
    rt.following = [move, *following]
    R, p = rt.h.rb.eef_pose()
    gate = dict(handoff_ok=True, anchor_id=a.anchor_id, standoff_rotation=R,
                standoff_target_m=p, nominal_pose_m=p, standoff_m=0.)
    if staged:
        actual = dict(aim_transform=a.transform_at(rt.now), R=R, p=p, nominal=p, standoff=0.)
        ok, why, gate = rt.scheduler._phase_gate(actual, [move, *following], .04)
        assert ok and why == "arrived"
    entry = rt.scheduler.next_entry(rt.motion, move, R, p, gate)
    assert rt.remember_handoff(dict(gate, next_entry=entry))
    pending = dict.fromkeys(entry["pending_contact_indices"], entry["contact_anchor"])
    return dict(move, _candidate_indices=[0], _pending_contact=pending)


@pytest.mark.parametrize("dt", [.05, 1 / 15])
def test_unpaid_first_candidate_is_deferred_then_charged_with_its_whole_chain(monkeypatch, dt):
    rt, clock, move, following = setup(monkeypatch, dt)
    selected = arrival(rt, move, following)
    rb = rt.h.rb
    assert clock.calls == rb.steps == 0
    rb.step_candidate_index = 0
    assert rt._check_contact_alternative(rt.motion, selected, following) is None
    # A first measurement advances the clock. Check the projected launch and
    # account for this second check too, including the following wait.
    assert clock.calls == 2 * clock.branch_calls
    assert rb.steps == len(rb.step_ledger.receipts) == rb._extra["contact_certificate"] == 4
    assert all(r.phase == "clock_wait" and r.candidate == 0 and r.post_status == "ok"
               and r.clock_reason == "contact_certificate" for r in rb.step_ledger.receipts)
    assert not rt.awaiting_handoff and not rt.clock_observing
    assert rt.frame.current_time == rt.now


@pytest.mark.parametrize("dt", [.05, 1 / 15])
def test_paid_phase_gate_is_not_repeated_at_same_measured_entry(monkeypatch, dt):
    rt, clock, move, following = setup(monkeypatch, dt)
    selected = arrival(rt, move, following, staged=True)
    assert rt._contact_refusal(rt.motion, selected, following) is None
    assert rt._check_contact_alternative(rt.motion, selected, following) is None
    assert clock.calls == clock.branch_calls
    assert rt.h.rb._extra == {"interaction_certificate": 2}
    assert clock.logs[-1][0] == "dyna_contact_handoff_certificate"


def test_rejected_lead_candidate_does_not_consume_the_paid_alternative(monkeypatch):
    rt, clock, move, following = setup(monkeypatch, .05)
    clock.ticks = 1
    rt.h.checker.clearance = lambda Q, **kw: {"finger": np.where(Q[:, 0] > .032, .001, .05)}
    rt.scheduler._static_witness = lambda *args: {}
    move["candidates"].insert(0, dict(move["candidates"][0], xyz_m=[.04, 0., 0.]))
    selected = arrival(rt, move, following, staged=True)
    assert selected["_pending_contact"] == {1: "passing"}
    selected.update(_candidate_indices=[1], candidates=move["candidates"][1:])
    assert rt._check_contact_alternative(rt.motion, selected, following) is None
    assert rt.h.rb._extra == {"interaction_certificate": 2}
    assert clock.logs[-1][0] == "dyna_contact_handoff_certificate" and clock.logs[-1][1]["candidate"] == 1


def test_verified_contact_can_use_only_its_own_standoff_relay(monkeypatch):
    from reham.execution.transit import TransitPolicy

    rt, clock, move, following = setup(monkeypatch, .05)
    clock.ticks = 0
    rt.frame.linear_velocity[:] = 0.
    rt.reference["passing"] = np.eye(4), np.array([0., 0., .095])
    rt.motion.candidate_pose = TransitPolicy.candidate_pose.__get__(rt.motion)
    rt.motion._contact = lambda c, R, p, obj: (True, "arrived", {})
    move["candidates"][0].update(skill="move_to_pose", xyz_m=None, quaternion_wxyz=None,
                                 anchor_id="passing", offset_xyz_m=[0., 0., 0.])
    gate = dict(handoff_ok=True, anchor_id="passing", standoff_rotation=np.eye(3),
                standoff_target_m=np.zeros(3), nominal_pose_m=[0., 0., .02], standoff_m=.02,
                next_entry=dict(status="pending_contact", eligible_candidate_indices=[]))
    assert rt.remember_handoff(gate)
    move.update(_pending_contact={0: "passing"}, _eligible_indices=[0])
    assert not rt.handoff.valid_for(rt.motion, 0)
    result = rt.execute(rt.motion, move, {"passing": {}}, [], following)
    assert result["ok"] and result["candidate"] == 0
    assert any(name == "v9_f3_relay" and log["relayed"] == [0] for name, log in clock.logs)


@pytest.mark.parametrize("change", ["step", "joint", "map", "sensor", "obstacle", "candidate", "tail"])
def test_phase_approval_is_bound_to_one_actual_entry_and_one_complete_branch(monkeypatch, change):
    rt, clock, move, following = setup(monkeypatch, .05)
    selected = arrival(rt, move, following, staged=True)
    rb = rt.h.rb
    if change == "step":
        rb.compensate(.05, "other")
    elif change == "joint":
        measured = rb.q()
        measured[4] += .001
        rb.q = lambda: measured.copy()
    elif change == "map":
        rt.h.scene.version += 1
    elif change == "sensor":
        rt.frame.points[0, 0] += .001
    elif change == "obstacle":
        rt.tracks["wall"] = track("wall", [[.015, 0., .09]])
    elif change == "candidate":
        selected.update(_candidate_indices=[2], _pending_contact={2: "passing"})
    elif change == "tail":
        following[0]["candidates"][0]["max_steps"] += 1
    # Isolate branch ownership from time drift induced by the second preview.
    clock.ticks = 0
    refusal = rt._check_contact_alternative(rt.motion, selected, following)
    assert clock.calls > clock.branch_calls
    assert not any(name == "dyna_contact_handoff_certificate" for name, _ in clock.logs)
    if change == "obstacle":
        assert refusal["window_detail"]["anchor"] == "wall"
    else:
        assert refusal is None


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("prior", [False, True])
def test_last_measured_handoff_rejects_a_new_obstacle_on_the_future_path(monkeypatch, staged, prior):
    rt, clock, move, following = setup(monkeypatch, .05)
    wall = track("wall", [[.4, .4, .4]])
    if prior:
        rt.tracks["wall"] = wall
    previous = rt.sync

    def measure(**kw):
        previous(**kw)
        if rt.now > 0.:
            wall.current_time = rt.now
            wall.points[:] = [.015, 0., .09]
            rt.tracks["wall"] = wall

    rt.sync = measure
    selected = arrival(rt, move, following, staged=staged)
    assert rt._contact_refusal(rt.motion, selected, following) is None
    refusal = rt._check_contact_alternative(rt.motion, selected, following)
    assert refusal["reason"] == "interaction_window"
    hit = refusal["window_detail"]
    assert hit["anchor"] == "wall" and hit["step"] == 14 and hit["clearance"] < hit["need"]


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("change", ["append", "rewrite", "hide_source", "hide_target",
                                    "empty_source", "empty_target", "coherent"])
def test_same_name_cannot_hide_new_material_inside_the_paid_path(monkeypatch, staged, change):
    rt, clock, move, following = setup(monkeypatch, .05)
    target = rt.frame
    target.linear_velocity[:] = 0.
    # Sphere centre at step 16. Move a wall 1 mm across the ordinary
    # finger clearance. Keeping the name and alias must not hide the change.
    fingertip = np.array([0., 0., .0654 + .020])
    before, after = fingertip + [0., .0099, 0.], fingertip + [0., .0089, 0.]
    face = target.points.copy()
    if change not in ("append", "rewrite"):
        target.points = np.vstack([face, after])
    target.live_points = target.points.copy()
    alias = track("same", np.vstack([face, before]) if change == "rewrite" else target.points.copy())
    alias.live_points = alias.points.copy()
    rt.tracks[alias.anchor_id] = alias
    rt.aliases[alias.anchor_id] = target.anchor_id
    previous = rt.sync

    def measure(**kwargs):
        previous(**kwargs)
        if not rt.now:
            return
        alias.current_time = rt.now
        if change == "append":
            alias.points = alias.live_points = np.vstack([face, after])
        elif change == "rewrite":
            alias.points[-1] = alias.live_points[-1] = after
        elif change == "hide_source":
            alias.live_points = face.copy()
        elif change == "hide_target":
            target.live_points = face.copy()
        elif change in ("empty_source", "empty_target"):
            owner = alias if change == "empty_source" else target
            owner.live_points = owner.points[:0]
        else:
            # Independent re-sampling on a translating material. No new wall.
            for obj, noise in ((target, .0001), (alias, -.0001)):
                obj.measured_transform[0, 3] = .002
                obj.points = np.vstack([face, after]) + [.002, noise, 0.]
                obj.live_points = obj.points.copy()

    rt.sync = measure
    selected = arrival(rt, move, following, staged=staged)
    assert rt._contact_refusal(rt.motion, selected, following) is None
    refusal = rt._check_contact_alternative(rt.motion, selected, following)
    if change == "coherent":
        assert refusal is None
        assert clock.calls == (1 if staged else 2) * clock.branch_calls
    else:
        assert refusal["reason"] == "interaction_window"
        assert refusal["window_detail"]["anchor"] == "same"
        assert refusal["window_detail"]["clearance"] < .007


def test_charging_the_exposure_check_requires_a_new_measured_gate(monkeypatch):
    rt, clock, move, following = setup(monkeypatch, .05)
    rb = rt.h.rb
    alias = rt.tracks["same"] = track("same", rt.frame.points.copy())
    rt.aliases[alias.anchor_id] = rt.frame.anchor_id
    first = intercept._ContactCoverage.covers
    measured = []
    previous = rt.sync

    def delay_first_check(coverage, scheduler):
        if rb.steps == 2:
            clock.now += .05
        return first(coverage, scheduler)

    def measure(**kwargs):
        previous(**kwargs)
        measured.append(rb.steps)
        alias.current_time = rt.now
        if rb.steps >= 3:
            alias.points = np.vstack([rt.frame.points, [.015, 0., .09]])

    rt.sync = measure
    monkeypatch.setattr(intercept._ContactCoverage, "covers", delay_first_check)
    selected = arrival(rt, move, following, staged=True)
    assert measured == [2, 3]
    assert rb.steps == 3 and rb.step_ledger.receipts[-1].clock_reason == "contact_evidence"
    assert rb.step_ledger.receipts[-1].post_status == "ok"
    refusal = rt._check_contact_alternative(rt.motion, selected, following)
    assert refusal["window_detail"]["anchor"] == "same"


@pytest.mark.parametrize("change", ["velocity", "horizon", "new_wall"])
def test_paid_coverage_keeps_actual_forecast_and_post_exit_margins(monkeypatch, change):
    from test_rim_exit import RADIUS

    rt, _, _, _ = setup(monkeypatch, .05)
    a = rt.frame
    a.linear_velocity[:] = 0.
    a.center = np.array([0., .02, 0.])
    a.points = a.live_points = a.center[None].copy()
    scheduler = rt.scheduler
    tip = np.zeros((1, 3))
    radii, groups = np.array([RADIUS]), np.array([2])
    surface = scheduler._surface(a)
    preview = intercept._ContactCoverage(0.)
    assert surface.check(tip, radii, groups, 0., a.anchor_id, 0., surface, preview=preview) is None
    assert surface.check(tip, radii, groups, .4, None, 0., preview=preview) is None
    assert preview.covers(scheduler)
    if change == "velocity":
        a.linear_velocity[1] = -.04
    elif change == "horizon":
        a.valid_until_s = .39
    else:
        a.points[0, 1] = RADIUS + .0069
    assert not preview.covers(scheduler)


@pytest.mark.parametrize("change", ["lost_handoff", "new_target", "deadline"])
def test_first_candidate_compensation_cannot_switch_to_another_target_or_candidate(monkeypatch, change):
    rt, clock, move, following = setup(monkeypatch, .05)
    selected = arrival(rt, move, following)
    selected["candidates"].append(dict(move["candidates"][0], xyz_m=[0., 0., .01]))
    selected["_pending_contact"][1] = rt.frame.anchor_id
    rb = rt.h.rb

    def change_after_tick():
        if change == "lost_handoff":
            rt.handoff = None
        elif change == "new_target":
            rt.tracks["passing"] = rt.frame = deepcopy(rt.frame)
        else:
            rt.h.deadline = clock.now

    rb.after_step = change_after_tick
    result = rt.execute(rt.motion, selected, {}, [], following)
    assert result["reason"] == {"lost_handoff": "handoff_reobserve", "new_target": "anchor_tracking_lost",
                                "deadline": "timeout"}[change]
    assert not result["ok"] and result["candidate"] == 0
    assert result["actions"] == rb.steps == len(rb.step_ledger.receipts) > 0
    assert all(r.candidate == 0 and r.phase == "clock_wait" for r in rb.step_ledger.receipts)
    assert not rt.awaiting_handoff and not rt.clock_observing
