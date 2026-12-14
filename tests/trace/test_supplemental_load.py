"""The load checked during a paid plan must still be the load at launch."""
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.execution.intercept import InterceptScheduler, _LaunchEvidence, _Retry
from reham.execution.levels import drive_limits, safety_terms
from reham.execution.motion import Attached
from reham.execution.trace_body import load_snapshot, payload_spheres
from test_contact_timing import arrival, setup, track
from test_trace_session import EndCandidate, P, R, make_session


def load_case(monkeypatch, source):
    rt, clock, move, following = setup(monkeypatch, .05)
    rt.frame.linear_velocity[:] = 0.
    rt.h.checker.point_clearance = lambda points, *a, **kw: np.ones(len(points))
    rt.tracks["wall"] = track("wall", [[.08, 0., .1]])
    if source == "registered":
        rt.grip_material = rt.grasp_pose.material = object()
        owner, attr = rt.grasp_pose, "conservative_local"
    else:
        owner, attr = rt, "payload_local"
    cloud = np.array([[.08, 0., .0485], [.083, .01, .022]])
    setattr(owner, attr, cloud)
    return rt, clock, move, following, owner, attr


@pytest.mark.parametrize("source", ["visual", "registered"])
@pytest.mark.parametrize("staged", [True, False])
@pytest.mark.parametrize("change", ["in_place", "copy", "reorder"])
def test_wait_observes_the_exact_supplemental_geometry(monkeypatch, source, staged, change):
    rt, clock, move, following, owner, attr = load_case(monkeypatch, source)
    old = getattr(owner, attr)
    previous = rt.sync

    def measure(**kw):
        previous(**kw)
        if rt.now > 0.:
            if change == "in_place":
                # A 1 mm correction brings the last sample 0.5 mm inside
                # the required separation from an independent wall.
                old[0, 2] = .0495
            else:
                setattr(owner, attr, (old[::-1] if change == "reorder" else old).copy())

    rt.sync = measure
    if staged and change == "in_place":
        rotation, site = rt.h.rb.eef_pose()
        actual = dict(aim_transform=rt.frame.transform_at(rt.now), R=rotation, p=site, nominal=site, standoff=0.)
        ok, why, hit = rt.scheduler._phase_gate(actual, [move, *following], .04)
        assert not ok and why == "interaction_window"
    else:
        selected = arrival(rt, move, following, staged=staged)
        refusal = rt._check_contact_alternative(rt.motion, selected, following)
        if change != "in_place":
            assert refusal is None
            assert clock.calls == (1 if staged else 2) * clock.branch_calls
            return
        assert refusal["reason"] == "handoff_reobserve" and refusal["stale_certificate"]
        # The manual branch's final exposure invalidated the measured relay.
        # Recertifying the same motion identifies the same collision.
        hit, status = rt.scheduler._contact_path_status(
            rt.h.rb.q()[:7], *rt.h.rb.eef_pose(), rt.now, [move, *following], .04, rt.frame.anchor_id, 0.)
        assert status == "preview_failed"
    assert (hit["group"], hit["anchor"], hit["step"]) == ("payload", "wall", 32)
    assert (hit["clearance"], hit["need"]) == pytest.approx((.0065, .007))


@pytest.mark.parametrize("source", ["visual", "registered"])
def test_paid_launch_and_in_flight_monitor_use_the_same_measured_load(monkeypatch, source):
    rt, _, _, _, owner, attr = load_case(monkeypatch, source)
    evidence = _LaunchEvidence(rt, None, rt.now, rt.now + .1)
    scheduler = rt.scheduler
    scheduler._target = None
    scheduler._flight_payload = load_snapshot(rt.h)
    assert evidence.load == scheduler._flight_payload
    points = getattr(owner, attr)
    points[1, 0] += .000001
    with pytest.raises(_Retry) as stale:
        evidence.covers(_LaunchEvidence(rt, None, rt.now, rt.now + .1))
    assert stale.value.reason == "payload_changed"
    q = rt.h.rb.q()
    assert scheduler._watch(q, q[:7], 0, False) == {"reason": "payload_changed"}


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("source", ["visual", "registered"])
def test_trace_launch_sees_only_surfaces_that_supplement_the_attachment(native, source):
    tm = make_session()
    h = tm.h
    rt = NS(payload_local=np.array([[.01, .02, .03]]), registered=np.array([[.04, .05, .06]]))
    rt.registered_collision_surface = lambda: rt.registered
    h.motion = NS(runtime=rt)
    if native:
        h.checker.attached = NS(pts_site=np.ones((1, 3)))

    @contextmanager
    def observe(*args):
        cloud = rt.payload_local if source == "visual" else rt.registered
        cloud[0, 1] += .001
        yield

    with tm.flight(certificate=observe):
        result = tm.move([EndCandidate(R, P)], "goal")
    if native and source == "visual":
        assert result and len(h.commands) == 1
    else:
        assert result is None and not h.commands and h.last_move["status"] == "void_certificate"


def static_request(*, native=True):
    tm = make_session()
    h = tm.h
    h.ex, h.scene, h.rm.root_p = NS(), NS(table_z=0.), np.zeros(3)
    rt = NS(h=h, now=0., entities=[], frame=None, tracks={}, has_unseen=False)
    h.motion = NS(runtime=rt)
    points = np.array([[.06, .02, .0]])
    if native:
        h.checker.attached = Attached(None, np.zeros((1, 3)), 0.)
        rt.registered_collision_surface = lambda: points
    else:
        rt.payload_local = points
    ladder, empty, loaded = drive_limits(.05, tube0=.004, tube_k=.022, tube_w=.003)
    tm.geometry = replace(tm.geometry, payload_spheres=payload_spheres, ladder=ladder, limits=empty,
                          loaded_limits=loaded, safety_terms=partial(safety_terms, reach=.85))
    req = tm.request(h.snap, [EndCandidate(R, P)], "carry", .04, None, None, False, "trace")
    return rt, req, points


@pytest.mark.parametrize("native", [True, False])
def test_registered_or_unassociated_load_gets_real_payload_terms_without_map_exemption(native):
    rt, req, points = static_request(native=native)
    spheres = req.bodies.select("payload")
    assert len(spheres.radii) == 1 + native
    np.testing.assert_array_equal(spheres.centers[-1], points[0])
    assert spheres.radii[-1] == pytest.approx(.007)
    assert req.meta["phase"] == "carry" and req.limits["v_max"] == .20
    terms = [t for t in req.terms if t.args.get("body") == "payload"]
    assert len(terms) == 3 and all(t.args.get("field", {}).get("exclude", []) == [] for t in terms)
    assert req.holding is None and rt.h.held is None


@pytest.mark.parametrize("change", ["extent", "owner", "native", "lost", "unknown", "moving"])
def test_static_reuse_requires_containment_in_original_spheres_and_no_new_motion(change):
    rt, req, points = static_request()
    h = rt.h
    scheduler = InterceptScheduler(rt)
    certificate, _ = scheduler._monitor_static(None)
    with certificate(req, None, h.snap, None, None):
        watch = h.ex.dynamic_flight_guard
        # Both changes fit inside the already planned reserve. A dynamic
        # sweep against individual sample points would have to be redone.
        evidence = _LaunchEvidence(rt, None, 0., .1)
        for delta in (.0015, .0014):
            points[0, 0] += delta
            assert watch(None, None, 0, False) is None
        with pytest.raises(_Retry) as stale:
            evidence.covers(_LaunchEvidence(rt, None, 0., .1))
        assert stale.value.reason == "payload_changed"
        if change == "extent":
            points[0, 0] += .0002  # Now 0.1 mm outside the original envelope.
        elif change == "owner":
            h.checker.attached.oid = 3
        elif change == "native":
            h.checker.attached.pts_site[0, 0] += .0001
        elif change == "lost":
            rt.registered_collision_surface = lambda: None
        elif change == "moving":
            rt.entities = [object()]
        else:
            rt.has_unseen = True
        reason = "motion_evidence_changed" if change in ("moving", "unknown") else "payload_changed"
        assert watch(None, None, 1, False) == {"reason": reason}
    assert h.ex.dynamic_flight_guard is None
