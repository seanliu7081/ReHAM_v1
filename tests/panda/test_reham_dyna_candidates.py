"""Exercise validated P2.2 wires through the dynamic and native motion dispatchers."""
from types import SimpleNamespace

import numpy as np
import pytest

from reham.geometry import make_T
from .material_rig import PandaRuntime
from reham.execution.intercept import InterceptScheduler
from reham.agent.actions import compile_dsl, directional_candidates
from .test_reham_dyna_contact import servo


class CandidateRuntime(PandaRuntime):
    @property
    def entities(self):
        # These synthetic anchors supply rigid transforms but no observed surfaces.
        return []


def harness():
    m, checks = servo()
    m.h.rb, m.h.dyna_parts = m.rb, {"moving_contact", "cert4d", "reloc", "twist"}
    m.h.checker = SimpleNamespace(attached=None)
    m.h.log = lambda *args, **kw: None
    rt = m.runtime = CandidateRuntime(m.h)
    old = SimpleNamespace(anchor_id="old", state="SE3_POSE", ever_moved=True,
                          measured_transform=np.eye(4), points=np.empty((0, 3)),
                          transform_at=lambda t: make_T(np.eye(3), [0., 0., .06*t]))
    new = SimpleNamespace(**dict(vars(old), anchor_id="new", transform_at=lambda t: np.eye(4)))
    rt.tracker = SimpleNamespace(anchors={"old":old, "new":new},
                                 rotation_evidence=lambda ident: {"angle_rad":.3})
    rt.frame = old
    rt.binding = np.eye(4), m.rb.position.copy(), np.eye(3)
    rt.reference["old"] = rt.binding[:2]
    rt.reference["new"] = np.eye(4), m.rb.position.copy()
    # This rig supplies continuous transforms instead of rendering images.
    # Mark each requested sample at the actual servo step so that an expired
    # exposure cannot make the original candidate spuriously fail.
    def sync(**kw):
        rt.last_head = SimpleNamespace(step=m.rb.steps, dt_s=rt.dt_s)
    rt.sync = sync
    rt.check_dynamic_q = lambda *args, **kw: None
    # The test servo measures site Z on q[0]. Use its measured branch for the
    # real 50 ms IK/clearance preview, independent from the native step guard.
    m.h.motion = m
    def dls(q, R, p, prior, lo, hi):
        q = q.copy()
        q[:, 0] = p[:, 2]
        return q
    m.h.cm._dls = dls
    m.h.rm.site_pose = lambda q: (np.tile(np.eye(3), (len(q),1,1)),
                                   np.column_stack((np.zeros((len(q),2)), q[:,0])))
    m.h.rm.full_q = lambda q, fingers: q
    m.h._finger = lambda: .04
    m.h.scene.version = 1
    m.h.tm = SimpleNamespace(cfg={"q_tol":.02})
    m.h.checker.clearance = lambda *args, **kw: {}
    m.rb.compensate = lambda seconds, phase: 0
    m._self_collision = lambda q=None: None
    old.current_time = new.current_time = 0.
    rt.scheduler = InterceptScheduler(rt)
    rt.scheduler.check_dynamic_q = lambda *args, **kw: None
    return m, rt


def run(m, rt, wire, following=()):
    answer = compile_dsl(dict(s="exec", why="pick", meas=[], boxes=None, ops=[wire, *following]),
                         views={}, frame_id=0, active_anchors={"new":{}, "gone":{}})
    segment = answer["segments"][0]
    rt.directional_candidates = directional_candidates([wire], [segment])
    return rt.execute(m, segment, {"new":{}}, [], answer["segments"][1:])


@pytest.mark.parametrize("other", ["C d 0,0,.01", "C a 0,0,.01",
                                   "T d 0,0,.01", "C @new+0,0,0", "T @new+0,0,0"])
def test_absolute_contact_applies_no_carrier_lead_and_ignores_unselected_alternative(other):
    m, rt = harness()
    rt.handoff = rt.standoff = object()
    result = run(m, rt, "C 0,0,.01 | " + other)
    assert result["ok"] and result["candidate"] == 0
    assert rt.frame is rt.binding is rt.handoff is rt.standoff is None
    assert m.rb.commands and all(magnitude == 0. for _, magnitude in m.rb.commands)
    assert rt.close_step is None and not rt.opening_active


@pytest.mark.parametrize("relative", ["C d 0,0,.012", "C a 0,0,.012"])
def test_zero_step_world_refusal_and_skipped_named_fallback_preserve_entry_material(relative):
    m, rt = harness()
    old = rt.frame
    old.current_time = 0.
    old.reference_points = old.points = np.array([[.0,0.,.02],[0.,.01,.02]])
    rt.tracker.anchors = {"old":old}
    result = run(m, rt, "C 0,0,.3 | " + relative + " | C @gone+0,0,0")
    assert result["ok"] and result["candidate"] == 1 and m.rb.steps > 0
    assert rt.frame is old and m.rb.commands[0][1] > .009


def test_named_refusal_falls_back_to_inherited_direction_and_keeps_original_index():
    m, rt = harness()
    old = rt.frame
    new = rt.tracks["new"]
    new.state = "R3_POSITION"
    result = run(m, rt, "C @new+0,0,0 q=1,0,0,0 | C d 0,0,.012")
    assert result["ok"] and result["candidate"] == 1 and rt.frame is old
    assert m.rb.commands[0][1] > .009 and not rt.current_directional


def test_rejected_directional_relative_does_not_poison_explicit_new_binding():
    m, rt = harness()
    rt.frame.state = "R3_POSITION"
    result = run(m, rt, "C d 0,0,0 q=1,0,0,0 | C @new+0,0,0")
    assert result["ok"] and result["candidate"] == 1 and rt.frame is rt.tracks["new"]
    assert not rt.current_directional and all(v == 0. for _, v in m.rb.commands)


def test_world_transits_preserve_native_group_and_winner_wire_index():
    m, rt = harness()
    batches = []
    def transit(goals, name):
        batches.append(([i for i, _, _ in goals], rt.frame, [p.copy() for _, _, p in goals]))
        return True, "arrived", {"candidate":goals[-1][0]}
    m._transit = transit
    result = run(m, rt, "T @gone+0,0,.03 | T 0,0,.04 | T d 0,0,.02")
    assert result["candidate"] == 2 and rt.frame is None
    assert len(batches) == 1 and batches[0][:2] == ([0,1], None)
    np.testing.assert_allclose(batches[0][2], [[0.,0.,.04], [0.,0.,.03]])


@pytest.mark.parametrize("dt", [.05, 1./15])
@pytest.mark.parametrize("change", [
    "stopped", "restart", "replaced", "lost", "occluded", "early_stop", "budget", "timeout", "guard",
])
def test_plateau_reobservation_keeps_contact_guard_and_refreshes_the_bound_candidate(dt, change):
    from reham.execution.intercept import _Retry
    from reham.world.dynamics import MotionEvidence, requires_prediction

    m, rt = harness()
    rb, a = m.rb, rt.tracks["new"]
    rt.dt_s = rb.dt_s = dt
    rb.steps = round(1.2/dt)
    signal = rt.signals["new"] = MotionEvidence()
    stationary = make_T(np.eye(3), [.004, 0., 0.])
    for t in (0., .2, .4, .6, .8, 1., 1.2):
        signal.sample(t, np.eye(4) if t < .6 else stationary)
    assert signal.confirmation_due_s == pytest.approx(1.8)
    a.current_time = rt.now
    a.measured_transform = stationary.copy()
    a.transform_at = lambda t: a.measured_transform
    rt.h.max_wall_s = None
    if change == "budget":
        rb.terminal_observation_steps = 10
        rb.max_steps = rb.steps + round(.6 / dt) + 10
    if change == "timeout":
        rt.h.deadline = 0.
    waits, plans = [], []

    def hold(n, finger, contact_target=None, **kw):
        assert n == 1 and contact_target is None and rb.step_candidate_index == 1
        if change == "guard":
            raise _Retry("dynamic_wait_blocked", guard_reason="dynamic_obstacle_clearance")
        rb.steps += 1
        waits.append(rt.now)
        if change == "lost":
            signal.missing(rt.now)
        elif change == "replaced":
            rt.tracks["new"] = SimpleNamespace(**vars(a))
        elif change in ("restart", "early_stop"):
            a.current_time = rt.now
            a.measured_transform = make_T(np.eye(3), [.023, 0., 0.])
            signal.sample(rt.now, a.measured_transform)
            if change == "early_stop":
                raise _Retry("dynamic_wait_blocked")

    def observe(force):
        assert force
        if change != "occluded":
            a.current_time = rt.now
            signal.sample(rt.now, a.measured_transform)

    def transit(goals, name):
        plans.append((goals[0][2].copy(), signal.state))
        return True, "arrived", dict(candidate=0)

    rt.scheduler._safe_wait, rt.sync, m._transit = hold, observe, transit
    result = run(m, rt, "T @gone+0,0,.03 | T @new+0,0,.03 | T 0,0,.03")
    assert result["candidate"] == 1 and result["actions"] == len(waits)
    assert requires_prediction(a)  # No evidence of reintegration into a static map in this fixture.
    if change in ("stopped", "restart"):
        assert result["ok"] and len(plans) == 1
        assert len(waits) == (1 if change == "restart" else round(.6/dt))
        assert plans[0][1] == ("moving" if change == "restart" else "stationary")
        assert plans[0][0][0] == pytest.approx(.023 if change == "restart" else .004)
        return
    assert not plans and not result["ok"] and result["require_reobserve"]
    if change in ("timeout", "budget", "guard"):
        assert not waits
    assert result["reason"] == {"budget":"step_budget", "timeout":"timeout", "guard":"dynamic_wait_blocked",
                                "early_stop":"dynamic_wait_blocked"}.get(change, "anchor_tracking_lost")


def test_preflight_rollback_restores_latches_even_when_every_alternative_fails():
    m, rt = harness()
    previous, binding = rt.frame, rt.binding
    rt.handoff = rt.standoff = marker = object()
    result = run(m, rt, "C 0,0,.31 | C @new+0,0,.24")
    assert not result["ok"] and result["actions"] == 0
    assert rt.frame is previous and rt.binding is binding and rt.handoff is rt.standoff is marker
    assert not m.rb.commands


@pytest.mark.parametrize("wire", ["wait 1 | wait 2", "open | open", "close | close"])
def test_each_native_control_family_inherits_entry_carrier(wire):
    m, rt = harness()
    old = rt.frame
    old.current_time = 0.
    old.reference_points = old.points = np.array([[.0,0.,.02],[0.,.01,.02]])
    if wire.startswith("close"):
        m.rb.finger = 0.
    result = run(m, rt, wire)
    assert result["candidate"] == 0 and result["ok"] and rt.frame is old
    assert m.rb.commands[0][1] > .009


def test_failed_open_cannot_detach_a_load_before_accepted_command():
    m, rt = harness()
    rt.frame = rt.binding = None
    m.gripper_command = "close"
    detached = []
    m._detach = lambda: detached.append(m.rb.steps)
    rt.tracker.anchors.clear()
    rejected = []
    def obstacle(*args, **kw):
        if not rejected:
            rejected.append(True)
            return {"guard":"test"}
        return None
    rt.check_dynamic_q = obstacle
    result = run(m, rt, "open | open")
    assert result["ok"] and result["candidate"] == 1 and result["actions"] == m.rb.steps
    assert m.gripper_command == "open" and detached == []


def test_handoff_correction_consumes_alternative_after_any_physical_action():
    m, rt = harness()
    old = rt.frame
    def gate(*args):
        m.rb.steps += 1
        return {"ok":False, "reason":"handoff_reobserve", "actions":0}
    rt.recheck_handoff = gate
    result = run(m, rt, "C d 0,0,0 | C 0,0,.01")
    assert not result["ok"] and result["actions"] == 1 and result["candidate"] == 0
    assert rt.frame is old and not m.rb.commands


def test_selected_explicit_contact_re_resolves_after_measured_handoff_time(monkeypatch):
    m, rt = harness()
    a = rt.tracks["new"]
    desired = rt.reference["new"][1].copy()
    def transit_advance(*args):
        m.rb.steps += 4
        a.measured_transform = make_T(np.eye(3), [.018,0.,0.])
        a.transform_at = lambda t: a.measured_transform
        return None
    rt.recheck_handoff = transit_advance
    calls = []
    def execute(segment):
        calls.append(segment["candidates"][0]["xyz_m"])
        return dict(ok=True, candidate=0, reason="measured", actions=0)
    monkeypatch.setattr("reham.execution.material.execute_segment", lambda motion, segment: execute(segment))
    result = run(m, rt, "C @new+0,0,0 | C d 0,0,.01")
    assert result["ok"] and result["actions"] == 4 and result["candidate"] == 0
    np.testing.assert_allclose(calls[0], desired + [.018,0.,0.])


def test_changed_candidate_and_following_window_are_checked_before_any_contact():
    m, rt = harness()
    future = []
    # A wrist crossing occurs only during the *next* segment, after the
    # alternative's 2 mm move would have completed without a collision.
    def crossing(q, finger, t, **kw):
        future.append((q.copy(), t))
        if q[0] > .034:
            return {"group":"arm", "clearance_m":-.002}
    rt.scheduler.check_dynamic_q = crossing
    result = run(m, rt, "C 0,0,.35 | C d 0,0,.002 | C 0,0,.01", ["C d 0,0,.02"])
    assert result["ok"] and result["candidate"] == 2
    assert future and future[-1][1] > .1 and future[-1][0][0] > .034
    np.testing.assert_array_equal(future[0][0], [.01,0.,0.,0.,0.,0.,0.])
    assert all(magnitude == 0. for _, magnitude in m.rb.commands)
    assert not rt.frame


def test_changed_contact_window_rejects_current_branch_before_first_motor_step():
    m, rt = harness()
    rt.scheduler.check_dynamic_q = lambda *args, **kw: {"group":"payload"}
    result = run(m, rt, "C 0,0,.35 | C d 0,0,.002")
    assert result["reason"] == "interaction_window" and result["actions"] == 0
    assert result["window_detail"]["group"] == "payload" and not m.rb.commands


def test_contact_window_cost_cannot_hide_material_lost_prior_to_fallback():
    m, rt = harness()
    def compensate(elapsed, phase):
        assert phase == "contact_certificate"
        m.rb.steps += 1
        rt.frame.state = "UNTRACKED"
        return 1
    m.rb.compensate = compensate
    result = run(m, rt, "C 0,0,.35 | C d 0,0,.002 | C 0,0,.01")
    assert result["reason"] == "anchor_tracking_lost" and result["candidate"] == 1
    assert result["actions"] == 1 and result["require_reobserve"] and not m.rb.commands


def test_selected_named_heading_is_transported_from_the_image_exactly_once_in_window_and_command(monkeypatch):
    from reham.geometry import quat_wxyz_to_mat, rot_z
    from scipy.spatial.transform import Rotation
    m, rt = harness()
    m.bridge = SimpleNamespace(site_rotation=quat_wxyz_to_mat, hand_to_site=np.eye(3))
    material = make_T(rot_z(.21), np.zeros(3))
    active = rt.tracks["new"]
    active.measured_transform = material
    active.transform_at = lambda t: material
    headings = []
    def solve(q, R, p, *bounds):
        headings.append(R[0].copy())
        q = q.copy()
        q[:,0] = p[:,2]
        q[:,1] = Rotation.from_matrix(R).as_rotvec()[:,2]
        return q
    m.h.cm._dls = solve
    m.h.rm.site_pose = lambda q: (np.array([rot_z(yaw) for yaw in q[:,1]]),
                                   np.column_stack((np.zeros((len(q),2)), q[:,0])))
    sent = []
    def execute(segment):
        sent.append(quat_wxyz_to_mat(segment["candidates"][0]["quaternion_wxyz"]))
        return dict(ok=True, reason="accepted", candidate=0)
    monkeypatch.setattr("reham.execution.material.execute_segment", lambda motion, segment: execute(segment))
    result = run(m, rt, "C 0,0,.35 | C @new+0,0,0 q=1,0,0,0")
    assert result["ok"] and result["candidate"] == 1
    np.testing.assert_allclose(headings[-1], material[:3,:3], atol=1e-12)
    np.testing.assert_allclose(sent[0], material[:3,:3], atol=1e-12)


@pytest.mark.parametrize("change", ["q", "velocity", "aperture", "issued", "observation", "load", "brake"])
def test_outer_retry_requires_an_unchanged_physical_entry(change):
    m, rt = harness()
    rt.frame = rt.binding = None
    velocity = np.zeros(7)
    m.rb.joint_vel = lambda: velocity
    m.rb.step_ledger = SimpleNamespace(receipts=[], pending=None)
    calls = []

    def reject(candidate, R, p, name):
        calls.append(p)
        if change == "q":
            m.rb.position[2] += .0001
        elif change == "velocity":
            velocity[1] += .001
        elif change == "aperture":
            m.rb.finger -= .001
        elif change == "issued":
            m.rb.step_ledger.receipts.append(SimpleNamespace(executed=None))
        elif change == "observation":
            rt._track_epoch += 1
        elif change == "load":
            m.release_machine.uncertain(m.rb.steps)
        else:
            return False, "no_feasible_brake", {}
        return False, "obstacle_clearance", {}

    m._contact = reject
    result = run(m, rt, "C 0,0,.04 | C 0,0,-.01")
    assert not result["ok"] and result["actions"] == 0 and len(calls) == 1
    if change != "brake":
        assert result["require_reobserve"] and result["retry_invalidated"] == "entry_changed"


def test_rejected_candidate_cannot_authorize_reverse_contact_for_its_fallback():
    m, rt = harness()
    rt.frame = rt.binding = None
    vector = np.arange(6, dtype=float)
    prior = (0, -vector)
    m._obstacle_stop = prior
    stops = []
    def contact(candidate, R, p, name):
        stops.append(m._obstacle_stop)
        if len(stops) == 1:
            m._obstacle_stop = (0, vector)
            return False, "obstacle_clearance", {}
        return True, "arrived", {}
    m._contact = contact
    result = run(m, rt, "C 0,0,.04 | C 0,0,-.01")
    assert result["ok"] and result["candidate"] == 1
    assert len(stops) == 2 and all(stop is prior for stop in stops)
