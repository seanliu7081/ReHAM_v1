"""Differential checks against the exact post-rim interval certificate."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.execution import intercept
from test_contact_timing import setup
from test_rim_exit import track


def withdrawal(monkeypatch, dt, n=2):
    rt, *_ = setup(monkeypatch, dt)
    timed = NS(t=dt * np.arange(n), q=np.zeros((n, 7)), p=np.zeros((n, 3)), tube=np.zeros(n))
    coverage = intercept._ContactCoverage(rt.now)
    coverage.withdrawal = timed, 0., .04
    full = intercept.certify_dynamic_timed
    calls = []

    def fallback(*args, **kwargs):
        calls.append(full(*args, **kwargs))
        return calls[-1]

    monkeypatch.setattr(intercept, "certify_dynamic_timed", fallback)

    def compare():
        path, offset, finger = coverage.withdrawal
        hit = full(rt.h.checker, path, rt.now + offset, rt.entities, finger,
                   collision_points=rt.guarded_world_points)
        calls.clear()
        assert coverage.covers(rt.scheduler) == (hit is None)
        return hit

    return rt, coverage, timed, calls, compare


@pytest.mark.parametrize("dt", [.05, 1 / 15])
@pytest.mark.parametrize("lateral", [0., .0104])
def test_new_velocity_needs_full_sweep_even_with_clear_endpoints(monkeypatch, dt, lateral):
    rt, _, _, calls, compare = withdrawal(monkeypatch, dt)
    a = rt.frame = rt.tracks["passing"] = track("passing", [[lateral, -.02, .0654]])
    assert compare() is None and not calls
    a.linear_velocity[1] = .04 / dt
    hit = compare()
    assert len(calls) == 1
    if lateral:
        assert hit is None  # only the full sweep proves this near miss
    else:
        assert hit["interval_start"] == 0 and hit["group"] == "finger"


@pytest.mark.parametrize("source", ["registered", "visual"])
def test_new_unnamed_load_cannot_reuse_an_empty_hand_sweep(monkeypatch, source):
    rt, _, _, calls, compare = withdrawal(monkeypatch, .05)
    rt.frame = rt.tracks["passing"] = track("passing", [[.08, 0., .08]])
    assert compare() is None and not calls
    load = np.array([[.08, .0115, .08]])
    if source == "registered":
        rt.registered_collision_surface = lambda: load
    else:
        rt.payload_local = load
    assert rt.h.checker.attached is None
    assert compare() is None and not calls
    load[0, 1] -= .001
    assert compare()["group"] == "payload" and len(calls) == 1


@pytest.mark.parametrize("carried", [False, True])
def test_joint_curvature_and_payload_lever_arm_bound_midpoint(monkeypatch, carried):
    rt, _, path, calls, compare = withdrawal(monkeypatch, .05)
    rt.frame = rt.tracks["passing"] = track("passing", [[0., 0., 0.]])
    ck = rt.h.checker
    ck.rm.sweep_reach = .01 if carried else .1
    path.q[:, 0] = [-.08, .08]
    if carried:
        path.p[:, 1] = .30

    def positions(q, finger):
        # Identical endpoints obscure a collision midway round the arc.
        radius, gap = (.25, .0104) if carried else (.10, .00935)
        pos = np.zeros((len(q), 1, 3))
        pos[:, 0, 0] = gap + .5 * radius * q[:, 0]**2
        far = np.ones_like(pos)
        return (np.repeat(far, 2, axis=1), pos) if carried else (np.concatenate((pos, far), axis=1), None)

    ck.world_points = positions
    hit = compare()
    assert len(calls) == 1 and hit["interval_start"] == 0
    assert hit["group"] == ("payload" if carried else "finger")


def test_ordinary_margins_and_expiry_after_rim(monkeypatch):
    rt, cov, path, calls, compare = withdrawal(monkeypatch, .05)
    a = rt.frame = rt.tracks["passing"] = track("passing", [[0., .0119, .0654]])
    rt.h.checker.pg[0] = 1
    # The 3 mm palm allowance on the carrier ended at rim exit.
    assert compare()["group"] == "palm" and len(calls) == 1
    a.points[0, 1] += .001
    assert compare() is None and not calls
    path.tube[0] = .001
    assert compare()["group"] == "palm" and len(calls) == 1
    path.tube[:] = 0.
    a.valid_until_s = .06
    cov.withdrawal = path, .02, .04
    assert compare()["group"] == "expired_prediction" and len(calls) == 1


@pytest.mark.parametrize("dt", [.05, 1 / 15])
def test_comoving_aliases_and_rotating_cloud_match_exact_sweep(monkeypatch, dt):
    rt, _, path, calls, compare = withdrawal(monkeypatch, dt, n=14)
    rng = np.random.default_rng(48573)
    a = rt.frame = rt.tracks["passing"] = track("passing", [[0., .06, .0654]])
    b = rt.tracks["other"] = track("other", [[0., .06, .0654], [.02, .06, .0654]])
    rt.aliases["other"] = a.anchor_id
    rt.payload_local = np.array([[.023, .01, .0654]])
    fast = hits = 0
    for _ in range(48):
        # Change both measured geometry and forecasts in place. Include
        # intervals straddling the reference checker's 12-row FK batches.
        path.q[:, :3] = np.cumsum(rng.normal(0., .0008, (len(path.t), 3)), axis=0)
        path.p[:] = path.q[:, :3]
        b.points[:] = rng.uniform([-.01, .004, .061], [.05, .09, .07], size=(2, 3))
        b.linear_velocity[:] = rng.uniform(-.02, .02, size=3)
        b.angular_velocity[:] = rng.uniform(-.3, .3, size=3)
        result = compare()
        fast += not calls
        hits += result is not None
    assert fast and hits
