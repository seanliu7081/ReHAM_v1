"""Compare timed broad-phase pruning to the complete point and swept queries."""
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from reham.execution import intercept as iv
from reham.world.tracker import SE3_POSE, TrackedAnchor


def obstacle(xyz, name="part"):
    xyz = np.asarray(xyz, float)
    return TrackedAnchor(name, state=SE3_POSE, center=xyz, points=xyz[None])


def path(times, slot=0, *, x=0., offset=0., tube=0., entities=None, reach=0., curve=None):
    times = np.asarray(times, float)
    timed = NS(t=times, tube=np.broadcast_to(tube, times.shape),
               p=np.zeros((len(times), 3)), q=np.zeros((len(times), 7)))
    timed.q[:, 0] = x
    checker = NS(pr=np.array([.002, .003, .002, .003]), pg=np.array([0, 1, 2, 2]),
                 rm=NS(sweep_reach=reach))
    finger = np.array([[.019, -.033]])

    def samples(ck, q, encoders):
        assert np.array_equal(encoders, finger)
        pts = np.full((len(q), 5, 3), 2.)
        pts[:, slot, 0] = q[:, 0] if curve is None else curve(q[:, 0])
        pts[:, slot, 1:] = offset, 0.
        return pts[:, :4], pts[:, 4:]

    return dict(checker=checker, timed=timed, launch=0., finger=finger, collision_points=samples,
                entities=entities or [obstacle([0., 0., 0.])])


def compare(monkeypatch, options):
    # Disable only the rejection proof. Both calls use the same real KD trees,
    # exact swept queries, mid-interval FK and contact exemptions. Compare the
    # entire first witness, not just the acceptance bit.
    with monkeypatch.context() as m:
        m.setattr(iv, "_box_gap", lambda *args: -np.inf)
        exhaustive = iv.certify_dynamic_timed(**options)
    actual = iv.certify_dynamic_timed(**options)
    assert actual == exhaustive
    return actual


@pytest.mark.parametrize("slot,group,threshold", [
    (0, "arm", .014), (1, "palm", .013), (2, "finger", .009),
    (3, "finger", .010), (4, "payload", .011),
])
@pytest.mark.parametrize("margin", [-.0001, .0001])
def test_single_sample_at_point_one_mm_from_boundary(monkeypatch, slot, group, threshold, margin):
    tube = .002
    hit = compare(monkeypatch, path([.05], slot, offset=threshold+tube+margin, tube=tube))
    if margin > 0.:
        assert hit is None
    else:
        assert hit["group"] == group and hit["path_index"] == 0
        assert hit["clearance"] - hit["need"] == pytest.approx(margin)


@pytest.mark.parametrize("slot,group", [(0, "arm"), (1, "palm"), (2, "finger"),
                                         (3, "finger"), (4, "payload")])
@pytest.mark.parametrize("dt", [.05, 1 / 15, .031])
def test_only_intersection_straddles_fk_batches(monkeypatch, slot, group, dt):
    times = np.r_[np.arange(12) * .05, .55 + dt]
    scene = [obstacle([.43, .2, .4], "far"), obstacle([0., 0., 0.], "moving")]
    opts = path(times, slot, x=np.r_[np.full(12, -.055), .055], entities=scene)
    hit = compare(monkeypatch, opts)
    assert hit["interval_start"] == 11 and hit["path_index"] == 12
    assert hit["time_s"] == pytest.approx(.55 + dt/2)
    assert hit["anchor"] == "moving" and hit["group"] == group


@pytest.mark.parametrize("dt", [.05, .083])
@pytest.mark.parametrize("margin", [-.0001, .0001])
def test_widest_adjacent_tube_covers_a_narrower_endpoint(monkeypatch, dt, margin):
    # The narrower endpoint clears its own query. It is inside the previous
    # tube at the end of the sweep only for the negative margin.
    opts = path([0., .05, .05+dt], x=[.05, .05, .018+margin], tube=[0., .004, 0.])
    hit = compare(monkeypatch, opts)
    if margin > 0.:
        assert hit is None
    else:
        assert hit["interval_start"] == 1 and hit["time_s"] == pytest.approx(.05+dt)
        assert hit["clearance"] - hit["need"] == pytest.approx(margin)


def test_rotating_surface_crosses_a_fixed_jaw_between_clear_endpoints(monkeypatch):
    arm = obstacle([0., -.075, 0.])
    arm.center = np.zeros(3)
    arm.measured_transform[:3, :3] = Rotation.from_rotvec([.1, .23, -.51]).as_matrix()
    arm.measured_transform[:3, 3] = [.25, -.31, .76]
    arm.angular_velocity = np.array([0., 0., np.pi / .05])
    opts = path([0., .05], 3, x=.075, entities=[arm])
    hit = compare(monkeypatch, opts)
    assert hit["group"] == "finger" and hit["time_s"] == pytest.approx(.025)
    assert hit["obstacle_predicted_m"] == pytest.approx([.075, 0., 0.])


def test_curved_body_with_identical_endpoints_still_refines(monkeypatch):
    opts = path([0., .05], x=[-.2, .2], reach=1., curve=lambda q: 1.-np.cos(q))
    hit = compare(monkeypatch, opts)
    assert hit["group"] == "arm" and hit["time_s"] == pytest.approx(.025)


def test_target_finger_exemption_never_removes_neighbour(monkeypatch):
    target = obstacle([0., 0., 0.], "goal")
    opts = path([0., .05], 2, entities=[target])
    opts.update(target="goal", target_anchor=target)
    assert compare(monkeypatch, opts) is None
    opts["entities"].append(obstacle([0., .0089, 0.], "wall"))
    hit = compare(monkeypatch, opts)
    assert hit["group"] == "finger" and hit["anchor"] == "wall"


def test_unusable_gap_never_suppresses_an_independent_witness(monkeypatch):
    opts = path([0., .05], 4, x=[-.05, .05])
    samples = opts["collision_points"]

    def partial(*args):
        robot, load = samples(*args)
        robot[:, 1, 0] = np.nan
        return robot, load

    opts["collision_points"] = partial
    hit = compare(monkeypatch, opts)
    assert hit["group"] == "payload" and hit["interval_start"] == 0
    opts["timed"].t[0] = np.nan
    assert compare(monkeypatch, opts)["group"] == "invalid_time_grid"


def test_far_loaded_transit_avoids_repeating_empty_tree_queries(monkeypatch):
    opts = path(np.arange(55) * .05)
    ck = opts["checker"]
    ck.pr = np.full(4227, .004)
    ck.pg = np.arange(4227) % 3
    seen = []

    def samples(ck, q, encoders):
        seen.extend(q[:, 0])
        return np.full((len(q), 4227, 3), .5), np.full((len(q), 156, 3), .35)

    opts["timed"].q[:, 0] = np.arange(55)
    opts["collision_points"] = samples
    counts = []
    for method in ("check", "swept_hit"):
        original = getattr(iv._Surface, method)
        def count(*args, fn=original, **kwargs):
            counts.append(fn.__name__)
            return fn(*args, **kwargs)
        monkeypatch.setattr(iv._Surface, method, count)
    assert compare(monkeypatch, opts) is None
    assert seen == list(range(55)) * 2
    # All narrow-phase calls came from the exhaustive pass.
    assert counts.count("check") == 55 and counts.count("swept_hit") == 54
