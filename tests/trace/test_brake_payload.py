"""A changed load invalidates flight while every brake still has to clear that load."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.execution.guard import StepGuard
from reham.execution.levels import ZONE, drive_limits
from reham.execution.motion import Attached
from reham.execution.trace_body import payload_spheres
from reham.execution.trajectory import TimedExecutor
from traceplan.contract import Spheres


def fixture(table_z=.0, table_xy=None):
    state = np.zeros(9)
    origin = np.array([0., 0., .1])
    rm = NS(points=NS(group=np.array([0])), limits=np.tile([-1., 1.], (9,1)))
    rm.full_q = lambda q: np.atleast_2d(q)
    rm.site_pose = lambda q: (np.tile(np.eye(3), (len(q),1,1)), q[:, :3] + origin)
    rm.points_world = lambda q,groups: np.tile([[-.20,0.,.20]], (len(q),1,1))
    rb = NS(q=lambda: state.copy(), steps=0, latched_terminal=False)
    payload = Attached(1, np.zeros((1,3)), 0.)
    checker = NS(pr=np.array([.003]), attached=payload)
    h = NS(rm=rm, checker=checker, rb=rb)
    fingers = Spheres(np.array([[-.05,0.,.0]]), np.array([.008]), np.array([1]))
    req = NS(bodies=fingers + payload_spheres(payload), start_q=state[:7].copy())
    timed = NS(q=np.zeros((2,7)),R=np.tile(np.eye(3), (2,1,1)), p=np.tile(origin,(2,1)))
    snap = NS(exact=lambda x,*args: .100 - x[:,0], table_z=table_z, meta=dict(table_xy=table_xy))
    ladder = drive_limits(.05, tube0=.004, tube_k=.022, tube_w=.003)[0]
    return StepGuard(h, snap, req, timed, ladder, ZONE), h, state


@pytest.mark.parametrize("where", ["pts_site", "guard_extra_site"])
def test_brake_keeps_the_launch_and_mutated_or_replaced_load(where):
    guard, h, q = fixture()
    before = guard.brake_reference(q)
    assert not len(before.extra)
    payload = h.checker.attached
    point = np.array([[.080,0.,0.]])
    if where == "pts_site":
        payload.pts_site[:] = point
    else:
        payload.guard_extra_site = point
    q[0] = .007
    assert guard.check(q) is None
    hit = guard.check(q, brake_reference=before)
    assert hit["source"] == "brake_observed_payload" and hit["group"] == "payload"
    assert hit["clearance"] == pytest.approx(.004)
    assert hit["need"] == pytest.approx(.005)
    assert len(before.extra) == 1
    # Losing, shrinking or replacing a model while braking never retires an earlier surface.
    h.checker.attached = Attached(1, np.array([[-.08,0.,0.]]), 0.)
    assert guard.check(q, brake_reference=before)
    assert len(before.extra) == 2
    h.checker.attached = None
    assert guard.check(q, brake_reference=before)
    q[0] = -.01
    assert not guard.check(q, brake_reference=before)


def test_brake_keeps_the_launch_surface_after_the_payload_moves():
    guard, h, q = fixture()
    h.checker.attached.pts_site[0,0] = -.1
    before = guard.brake_reference(q)
    q[0] = .09
    hit = guard.check(q, brake_reference=before)
    assert hit["group"] == "payload" and "source" not in hit


@pytest.mark.parametrize("source", ["visual", "registered"])
def test_brake_keeps_supplemental_geometry_measured_after_launch(source):
    guard, h, q = fixture()
    rt = NS()
    h.motion = NS(runtime=rt)
    ref = guard.brake_reference(q)
    points = np.array([[.082, 0., 0.]])
    if source == "visual":
        h.checker.attached = None
        rt.payload_local = points
    else:
        rt.registered_collision_surface = lambda: points
    q[0] = .007
    hit = guard.check(q, brake_reference=ref)
    assert hit["source"] == "brake_observed_payload" and hit["clearance"] == pytest.approx(.004)
    points[0, 0] = -.082
    assert guard.check(q, brake_reference=ref) and len(ref.extra) == 2


@pytest.mark.parametrize("inside", [True, False])
def test_brake_table_limit_uses_finite_support(inside):
    x = .025 if inside else .08
    guard, h, q = fixture(table_xy=(.015,.035,-.01,.01))
    # The same 2 mm descent is too close only above the measured support.
    h.checker.attached.guard_extra_site = np.array([[x,0.,-.087]])
    before = guard.brake_reference(q)
    q[2] = -.002
    hit = guard.check(q, brake_reference=before)
    if inside:
        assert hit["group"] == "plane_payload" and hit["need"] == pytest.approx(.003)
    else:
        assert hit is None


def test_brake_can_move_away_from_an_already_tight_new_return_but_never_into_it():
    guard, h, q = fixture()
    h.checker.attached.guard_extra_site = np.array([[.090,0.,0.]])
    ref = guard.brake_reference(q)
    q[0] = -.001
    assert guard.check(q, brake_reference=ref) is None
    q[0] = .0001
    hit = guard.check(q, brake_reference=ref)
    assert hit["group"] == "payload" and hit["need"] == pytest.approx(.001)


@pytest.mark.parametrize("mode", ["valid", "interior", "after_ack", "measured"])
def test_brake_checks_intermediate_states_and_rechecks_live_surface_after_ack(mode):
    guard, h, state = fixture()
    velocity = np.r_[.06, np.zeros(6)]
    h.rb.joint_vel = lambda: velocity.copy()
    if mode != "after_ack":
        h.checker.attached.guard_extra_site = np.array([[.080,0.,0.]])

    class Brake(TimedExecutor):
        def _gate(self, cm):
            return NS(commit_one=self.issue, mark_stopped=lambda: None)

        def _brakes(self, gate, cm, q, v, limits):
            path = np.tile(state[:7], (3,1))
            path[1:,0] = [.009 if mode == "interior" else .003, .004]
            yield None, path, np.array([v,v*.5,v*0])

        def issue(self, cmd, phase, *, q_pred, post):
            assert phase == "brake"
            velocity[:] = 0.
            state[:7] = q_pred
            h.rb.steps += 1
            if mode == "measured":
                state[0] = .008
            if mode == "after_ack":
                h.checker.attached.guard_extra_site = np.array([[.084,0.,0.]])
            return NS(executed=True, ok=post() is None)

    result = Brake(h.rb, h.rm)._stop(NS(), guard)
    assert result["brake_added_spheres"] == 1
    assert result["brake_ticks"] == int(mode != "interior")
    if mode == "valid":
        assert result["brake_state"] == "stopped" and result["brake_min_trial_margin_m"] > 0
    else:
        assert result["brake_state"] == "no_feasible_brake" and h.rb.latched_terminal
        assert result["brake_min_trial_margin_m"] < 0
