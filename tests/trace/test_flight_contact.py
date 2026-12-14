"""The live flight and the timed certificate must grant the same terminal contact."""
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.execution.contact_window import ContactWindow
from reham.execution.intercept import InterceptScheduler, _Surface, certify_dynamic_timed
from reham.execution.material import MaterialRuntime
from reham.world.tracker import SE3_POSE, TrackedAnchor
from traceplan.contract import Timed
from test_trace_session import ELBOW, P, R, make_session


def flight(hz, case):
    dt, n = 1 / hz, 8
    tm = make_session(dt)
    h = tm.h
    h.ex = NS()
    # One 2 mm finger sphere. The material is 12 mm clear at launch and
    # remeasured 1 mm clear in flight, with no anchor jump or lost track.
    h.checker.pg[:] = 2
    h.rm.site_pose = lambda q: (R[None], P + q[:, :3])
    start = ELBOW + [.014, 0., 0.]
    anchor = TrackedAnchor("load", state=SE3_POSE, center=start, points=start[None], ever_moved=True)
    rt = NS(h=h, now=0., frame=anchor, tracks={"load": anchor}, entities=[anchor], last_jump=None,
            has_unseen=False, guarded_world_points=lambda ck, q, f: ck.world_points(q, f),
            following=None, target_pose=lambda t: (R, P))
    scheduler = InterceptScheduler(rt)
    k = n - (3 if hz == 20 else 2)
    if case == "early":
        k -= 1
    if case in ("hold", "settle", "settle_outside"):
        k = n - 1
    settling = case.startswith("settle")
    positions = np.tile(P, (n, 1))
    if case in ("entry_outside", "exit_outside"):
        positions[k + int(case == "exit_outside"), 0] += .031
    timed = Timed(np.arange(n) * dt, positions, np.tile(R, (n, 1, 1)),
                  np.zeros((n, 7)), np.full(n, .002), np.zeros(n))
    result = {}

    def execute(goals, name):
        req = NS(start_q=h.rb.q(), request_id="flight")
        with tm._flight.certificate(req, NS(timed=timed, standoff=0.), None, -1., .04):
            watch = h.ex.dynamic_flight_guard
            q = h.rb.q()
            for j in range(k + int(settling)):
                rt.now, h.rb.steps = j * dt, j
                assert watch(q, q[:7], j, False) is None
            h.rb.steps = k + int(settling)
            rt.now = h.rb.steps * dt
            anchor.current_time = rt.now
            anchor.center = ELBOW + [.003, 0., 0.]
            anchor.points = anchor.center[None]
            if case in ("other", "released"):
                other = replace(anchor, anchor_id="other", independent_release=case == "released")
                if case == "other":
                    other.points = (ELBOW - [.004, 0., 0.])[None]
                rt.tracks["other"] = other
                rt.entities.append(other)
            elif case == "replaced":
                rt.frame = rt.tracks["load"] = rt.entities[0] = replace(anchor)
            elif case == "expired":
                anchor.valid_until_s = rt.now + .5 * dt
            elif case in ("measured", "settle_outside"):
                h.rb.eef_pose = lambda: (R, P + [.031, 0., 0.])
            q_next = q[:7].copy()
            if case == "predicted":
                q_next[0] = .031
            result["live"] = watch(q, q_next, k, settling)
            if not settling:
                # Independently construct the actual remaining grid, including
                # the final command, then recertify with the new exposure.
                suffix = NS(t=np.arange(n - k + 1) * dt, q=np.zeros((n - k + 1, 7)),
                            p=np.vstack((positions[k:], positions[-1])), tube=np.full(n - k + 1, .002))
                result["certificate"] = certify_dynamic_timed(
                    h.checker, suffix, rt.now, rt.entities, .04, target="load", target_anchor=rt.frame)
            if not result["live"]:
                h.rb.steps += 1
                if case == "drift":
                    h.rb.eef_pose = lambda: (R, P + [.031, 0., 0.])
                if case == "changed_after_tick":
                    rt.tracks["load"] = replace(anchor)
                result["post"] = scheduler.measured_target
                result["step"] = h.rb.steps
        return False, "checked", {}

    assert scheduler.transit(execute, [(0, R, P)], "load")[1] == "checked"
    assert scheduler.measured_target == (None, None)
    return result


@pytest.mark.parametrize("hz,case", [
    (hz, case)
    for hz in (15, 20)
    for case in ("early", "entry_outside", "exit_outside", "other", "released")
    # At 15 Hz the first allowed interval ends at the goal itself.
    if hz == 20 or case != "exit_outside"
])
def test_new_finger_hazard_is_rejected_on_the_same_interval_as_recertification(hz, case):
    result = flight(hz, case)
    assert result["live"]["reason"] == "dynamic_guard"
    for hit in (result["live"], result["certificate"]):
        assert hit["group"] == "finger"
        assert hit["anchor"] == ("other" if case in ("other", "released") else "load")
        assert hit["clearance"] < hit["need"]


@pytest.mark.parametrize("hz", [15, 20])
@pytest.mark.parametrize("case", ["first_allowed", "hold", "settle", "drift", "changed_after_tick"])
def test_actual_terminal_interval_and_hold_keep_only_the_bound_contact(hz, case):
    result = flight(hz, case)
    assert result["live"] is None and result.get("certificate") is None
    target = None if case in ("drift", "changed_after_tick") else "load"
    assert result["post"] == (result["step"], target)


@pytest.mark.parametrize("case", ["measured", "predicted", "settle_outside", "expired", "replaced"])
def test_contact_cannot_outlast_its_measured_domain(case):
    hit = flight(20, case)["live"]
    if case == "expired":
        assert hit["reason"] == "expired_prediction"
    elif case == "replaced":
        assert hit["reason"] == "anchor_tracking_lost"
    else:
        assert hit["group"] == "finger" and hit["clearance"] < hit["need"]


def associated(*, wall=None, group=2, tip=(.010, 0., .001), reverse=False):
    """A named surface and an anonymous detector overlap in 121 of 128 pixels."""
    checker = NS(pr=np.array([.002]), pg=np.array([group]), attached=None,
                 point_clearance=lambda world, *a, **kw: np.ones(len(world)), scene=NS(table_z=None))
    h = NS(log=lambda *a, **kw: None, motion=NS(), rb=NS(steps=0, dt_s=.05), checker=checker)
    rt = MaterialRuntime(h, dt_s=.05, views=("a", "b"), camera_pair=("a", "b"))
    x, y = np.mgrid[-.010:.010:11j, -.010:.010:11j]
    face = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]

    def track(name, extra):
        mask = np.zeros((24, 24), bool)
        mask[:11, :11] = True
        points = face.copy()
        if extra is not None:
            mask[:7, 11] = True
            points = np.vstack((points, [[extra, s, 0.] for s in np.linspace(-.006, .006, 7)]))
        return TrackedAnchor(name, state=SE3_POSE, ever_moved=True, points=points, live_points=points,
                             center=points.mean(0), mask=mask, _frame=NS(name="a"))

    a, b = track("goal", None), track("__motion_0", wall)
    rt.frame = a
    rt.tracker = NS(anchors={v.anchor_id: v for v in ((b, a) if reverse else (a, b))})
    rt.guarded_world_points = lambda ck, q, f: (np.tile(tip, (len(q), 1, 1)), None)
    rt.associate_materials()
    assert rt.aliases == {b.anchor_id: a.anchor_id}
    rt.scheduler = InterceptScheduler(rt)
    return rt, b


def check_pair(rt, target="goal"):
    timed = NS(t=np.array([0., .05]), p=np.zeros((2, 3)), q=np.zeros((2, 7)), tube=np.zeros(2))
    return (
        rt.scheduler.check_tick(np.zeros(9), np.zeros(7), -1., target=target),
        certify_dynamic_timed(rt.h.checker, timed, rt.now, rt.entities, .04, target=target,
                              target_anchor=rt.tracks.get(target), aliases=rt.aliases,
                              collision_points=rt.guarded_world_points),
    )


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("tip,wall", [(.022, .022), (.010, .016)])
def test_association_keeps_second_wall_even_behind_a_closer_legal_sample(reverse, tip, wall):
    rt, other = associated(wall=wall, tip=(tip, 0., .001), reverse=reverse)
    for hit in check_pair(rt):
        assert hit["group"] == "finger" and hit["anchor"] == other.anchor_id
        np.testing.assert_allclose(hit["obstacle_observed_m"], [wall, 0., 0.])
    # Binding or hand-driving the primary track cannot take the other wall with it.
    rt.hand_driven_id = "goal"
    assert rt.entities == [other]
    assert check_pair(rt)[0]["anchor"] == other.anchor_id


@pytest.mark.parametrize("group,z", [(2, .001), (1, .008)])
def test_true_duplicate_respects_only_the_authorized_end_contact(group, z):
    rt, other = associated(group=group, tip=(.010, 0., z))
    assert check_pair(rt) == (None, None)
    for hit in check_pair(rt, target=None):
        assert hit["group"] == ("finger" if group == 2 else "palm")
    q = np.zeros((2, 7))
    hit = rt.scheduler._withdrawal_sweep(q, q[:, :3], np.full(2, .04), 0., 1)
    assert hit["reason"] == "dynamic_collision"
    if group == 1:
        rt.aliases.clear()
        assert check_pair(rt)[0]["anchor"] == other.anchor_id


@pytest.mark.parametrize("change", ["velocity", "rotation", "time", "independent", "expired",
                                    "hidden", "uncovered", "empty_source", "empty_target"])
def test_semantic_alias_never_overrides_a_conflicting_observation(change):
    rt, other = associated()
    assert check_pair(rt) == (None, None)
    if change == "velocity":
        other.linear_velocity[1] = .012
    elif change == "rotation":
        other.angular_velocity[2] = 2.
    elif change == "time":
        rt.h.rb.steps = 1
        rt.frame.current_time = .05
    elif change == "independent":
        other.independent_release = True
    elif change == "expired":
        other.valid_until_s = .02
    elif change == "hidden":
        other.live_points = other.points[other.points[:, 0] < 0.]
    elif change in ("empty_source", "empty_target"):
        owner = other if change == "empty_source" else rt.frame
        owner.live_points = owner.points[:0]
    else:
        rt.frame.points = rt.frame.points[rt.frame.points[:, 0] < 0.]
    for hit in check_pair(rt):
        assert hit["anchor"] == other.anchor_id
        assert hit["group"] == ("expired_prediction" if change == "expired" else "finger")


def test_two_clear_samples_do_not_hide_an_intervening_alias_wall():
    rt, other = associated(wall=.022, tip=(.022, 0., .001))
    # The full second surface travels across the finger while the target
    # remains just outside the ordinary 9 mm center-to-point guard.
    other.points[:, 1] -= .025
    other.center[1] -= .025
    other.linear_velocity[1] = 1.
    for t in (0., .05):
        assert rt.scheduler.check_dynamic_q(np.zeros(7), .04, t, contact_target="goal") is None
    for hit in check_pair(rt):
        assert hit["anchor"] == other.anchor_id and 0. < hit["time_s"] < .05
        assert hit["obstacle_observed_m"][0] == pytest.approx(.022)


@pytest.mark.parametrize("wall,z", [(None, .006), (.016, .008)])
def test_duplicate_palm_requires_target_clearance_and_full_clearance_to_other_samples(wall, z):
    rt, other = associated(wall=wall, group=1, tip=(.010, 0., z))
    for hit in check_pair(rt):
        assert hit["group"] == "palm" and hit["clearance"] < hit["need"]
        if wall is not None:
            assert hit["anchor"] == other.anchor_id
            assert hit["obstacle_observed_m"][0] == pytest.approx(wall)


@pytest.mark.parametrize("case", ["source", "destination", "low", "wall", "independent", "no_alias"])
def test_preview_load_only_shares_authorized_material_and_the_observed_floor(case):
    rt, other = associated(wall=.016 if case == "wall" else None)
    if case == "no_alias":
        rt.aliases.clear()
    if case == "independent":
        other.independent_release = True
    window = ContactWindow(rt.scheduler, rt.frame)
    if case in ("destination", "low"):
        window.local = np.array([[0., 0., .0075]])
        if case == "low":
            other.points[:, 2] += .002  # paired observation, but below physical clearance
    else:
        window.closing(np.eye(3), np.zeros(3), 0.)
    hit = window.check(np.eye(3), np.zeros(3), np.zeros(7), .02, 0., 0.)
    if case in ("source", "destination"):
        assert hit is None
    else:
        assert hit["anchor"] == other.anchor_id and hit["group"] == "payload"
        if case == "wall":
            assert hit["obstacle_observed_m"][0] == pytest.approx(.016)


@pytest.mark.parametrize("change", ["source", "target", "source_view", "target_view", "exposure",
                                    "different_target", "release", "velocity", "rotation", "forecast"])
def test_pair_cache_matches_fresh_queries_after_mutation_and_occlusion(change):
    rt, other = associated(wall=.016)
    goal = rt.frame
    for a in (other, goal):
        a.live_points = a.points.copy()
    if change == "forecast":
        other.linear_velocity[0] = .009
    source, target = _Surface(other), _Surface(goal)
    original = source._shared_material(target, 0.)
    assert original.sum() == 121 and not original[-7:].any()
    pair = source._pair
    assert np.array_equal(source._shared_material(target, .05), original)
    assert pair is source._pair
    if change == "source":
        other.points[:33, 2] += .01
    elif change == "target":
        goal.points[:33, 2] += .01
    elif change == "source_view":
        other.live_points[:33, 2] += .01
    elif change == "target_view":
        goal.live_points[:33, 2] += .01
    elif change == "exposure":
        goal.current_time = other.current_time = .1
    elif change == "different_target":
        target = _Surface(replace(goal))
    elif change == "release":
        other.independent_release = True
    elif change == "velocity":
        other.linear_velocity[:] = [0., .012, 0.]
    elif change == "rotation":
        other.angular_velocity[2] = 2.
    for t in (.1, .25, .4):
        actual = source._shared_material(target, t)
        expected = _Surface(other)._shared_material(_Surface(target.entity), t)
        assert np.array_equal(actual, expected)
        if actual is not None:
            assert not actual[-7:].any()
    # Only correspondences can persist when forecasts change. The resulting
    # contact masks must follow the updated velocity, angular rate and time.
    if change in ("velocity", "rotation", "forecast"):
        assert pair is source._pair
    elif change != "release":
        assert pair is not source._pair
    if change not in ("different_target", "exposure"):
        assert not np.array_equal(actual, original)


def test_same_array_rewrite_changes_obstacle_witness_before_next_broad_phase():
    rt, other = associated(tip=(.024, 0., .001))
    q = np.zeros(7)
    check = rt.scheduler.check_dynamic_q
    assert check(q, .04, 0., contact_target="goal") is None
    other.points[0] = [.024, 0., 0.]
    hit = check(q, .04, 0., contact_target="goal")
    assert hit["anchor"] == other.anchor_id
    np.testing.assert_allclose(hit["obstacle_observed_m"], other.points[0])


def close_and_lift(rt, other, *, case):
    a, rb = rt.frame, rt.h.rb
    lift = np.array([0., 0., .020])
    rb.eef_pose = lambda: (np.eye(3), np.zeros(3))
    a._frame.step = other._frame.step = 0
    a._capture, other._capture = a._frame, other._frame
    rt.reference = {a.anchor_id: None}
    if case == "named":
        rt.reference[other.anchor_id] = None
    if case != "named":
        a.ever_moved = False
        rt._prepare_grip()
    segment = dict(candidates=[dict(profile="contact", skill="set_gripper", gripper="close")])
    motion = NS(holds_object=lambda: True, gap_floor=None)
    rt.record_segment(motion, segment, dict(ok=True, candidate=0, reason="stable_gap"))
    np.testing.assert_array_equal(rt.grip_template, a.points)
    rb.steps = 4
    rb.eef_pose = lambda: (np.eye(3), lift)
    for track in (a, other):
        if track is other and case in ("stationary", "named"):
            continue
        track.current_time = rt.now
        track.ever_moved = True
        track.measured_transform[:3, 3] = lift
        track.points[:] += lift
        track.center += lift
    if case == "live_wall":
        other.live_points = np.vstack((other.points, [.022, 0., .020]))
    if case == "released":
        other.independent_release = True
    if case == "partial":
        rt.grip_partial.add(other.anchor_id)
    if case == "changed":
        other.linear_velocity[1] = .02
    rt.release_grasp_anchor(a.anchor_id)
    assert a.anchor_id not in rt.tracks


@pytest.mark.parametrize("case", ["named", "stationary", "wall", "live_wall", "released", "partial",
                                  "changed", "duplicate"])
def test_lift_does_not_retire_a_second_surface_on_mask_identity(case):
    wall = .022 if case in ("named", "stationary", "wall") else None
    tip = (.022, 0., .021 if case == "wall" else .001)
    rt, other = associated(wall=wall, tip=tip)
    close_and_lift(rt, other, case=case)
    if case == "duplicate":
        assert other.anchor_id not in rt.tracks and other.anchor_id in rt.carried_ids
        return
    assert rt.tracks[other.anchor_id] is other and other.anchor_id not in rt.grasped
    assert other.anchor_id not in rt.carried_ids
    if wall is not None:
        assert np.max(rt.payload_local[:, 0]) < wall
        for hit in check_pair(rt, target=None):
            assert hit["anchor"] == other.anchor_id
            assert hit["obstacle_observed_m"][0] == pytest.approx(wall)


def test_stationary_close_and_majority_payload_overlap_cannot_claim_adjacent_wall():
    rt, other = associated(wall=.022)
    for track in rt.tracks.values():
        track._frame.step = 0
        track.ever_moved = False
    rt._prepare_grip()
    assert set(rt.source_grip) == {"goal"}
    other.ever_moved = True
    rt.h.rb.eef_pose = lambda: (np.eye(3), np.zeros(3))
    rt.payload_local = rt.frame.points.copy()
    rt.prune_payload_tracks()
    assert rt.tracks[other.anchor_id] is other
    assert len(other.points) == 128
