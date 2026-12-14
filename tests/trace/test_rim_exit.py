"""Exit from a moving material frame, at the fitted handoff height."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.execution.contact import MovingFrameSegment, RimExit, open_latch
from reham.execution.intercept import InterceptScheduler, certify_dynamic_timed
from reham.world.tracker import SE3_POSE, TrackedAnchor


RADIUS = .0024
# Measured at the first ordinary finger sweep after the eighth retreat tick.
GAP = .006169051997271089


def track(name="carrier", pts=((0., 0., 0.), (.04, 0., 0.)), velocity=(0., 0., 0.)):
    cloud = np.asarray(pts, float)
    return TrackedAnchor(name, state=SE3_POSE, ever_moved=True, center=cloud.mean(0), points=cloud,
                         live_points=cloud, linear_velocity=np.array(velocity, float))


def rig(gaps, *, velocity=0., extra=()):
    a = track(velocity=[velocity, 0., 0.])
    pads = a.points + np.column_stack([np.zeros((2, 2)), RADIUS + np.broadcast_to(gaps, 2)])
    group = np.array([2, 2])
    radius = np.full(2, RADIUS)

    def positions(q, **kw):
        return np.atleast_2d(q)[:, None, :3] + pads

    rm = NS(limits=np.tile([-3., 3.], (9, 1)), points=NS(radius=radius, group=group, local=[pads]),
            points_world=positions, local_p=np.zeros((1, 3)), sweep_reach=.1,
            full_q=lambda q, f: np.c_[q, np.broadcast_to(f, len(q)), -np.broadcast_to(f, len(q))],
            site_pose=lambda q: (np.tile(np.eye(3), (len(q), 1, 1)), q[:, :3]))
    q = np.r_[np.zeros(7), .04, -.04]
    rb = NS(dt_s=.05, steps=0, q=lambda: q.copy(), finger_bounds=lambda grip, dt: np.stack([q[7:], q[7:]]))
    ck = NS(rm=rm, attached=None, pg=group, pr=radius, scene=NS(table_z=None),
            world_points=lambda Q, f: (positions(Q), None), clearance=lambda Q, **kw: {},
            near=NS(distance=lambda p, *a, **k: np.ones(len(p))))
    cm = NS(dt=rb.dt_s, _dls=lambda q, R, p, last, lo, hi: np.c_[p, q[:, 3:]])
    h = NS(rb=rb, rm=rm, cm=cm, checker=ck, log=lambda *args, **kw: None)
    rt = NS(h=h, frame=a, tracks={a.anchor_id:a}, entities=[a, *extra], now=0.,
            tracker=NS(anchors={a.anchor_id:a}), last_head=NS(step=0),
            observation_due=lambda before_next: False,
            step_pre=lambda *args: None, step_post=lambda *args: None,
            fresh_for_tick=lambda: None, has_unseen=False, guarded_world_points=lambda ck,Q,f:ck.world_points(Q,f))
    rb.step_pre, rb.step_post = rt.step_pre, rt.step_post
    h.motion = NS(rb=rb, runtime=rt, h=h, _contact_model=rm, _self_collision=lambda q:False,
                  contact_carrier=lambda:None)
    rt.scheduler = InterceptScheduler(rt)
    rt.check_dynamic_q = rt.scheduler.check_dynamic_q
    return rt


def cmd(skill, **kw):
    return {"candidates": [dict(profile="contact", skill=skill, **kw)]}


def preview(rt, height, *, distance=.07, arrival=0.):
    # A relative move is relative to the realized endpoint, including any standoff.
    q = np.zeros(7)
    q[2] = height
    chain = [cmd("move_relative", xyz_m=[0., 0., -.05]), cmd("set_gripper", gripper="open"),
             cmd("move_relative", xyz_m=[0., 0., distance])]
    return rt.scheduler._contact_path(q, np.eye(3), q[:3], arrival, chain, .02, "carrier", height)


def test_geometric_exit_alone_does_not_justify_unbinding_at_measured_gap():
    # After eight 1.25 mm withdrawal increments, the old 5 mm rim criterion
    # passed. The very next 1/52 interval hit the ordinary 7.058 mm threshold.
    velocity = (.007057748087540942 - .007) * 52 / .05
    rt = rig(GAP + .05 - .01, velocity=velocity)
    hit = preview(rt, 0.)
    assert hit["transition"] == "rim_exit" and hit["step"] == 40 + 8 + 8
    assert hit["clearance"] == pytest.approx(GAP) and hit["need"] == pytest.approx(.007)

    rt = rig(GAP, velocity=velocity)
    motion = rt.h.motion
    motion._dyna_release = open_latch(rt.frame)
    ctx = MovingFrameSegment(motion)
    q = motion.rb.q()
    hit = ctx.check_command(q, q, -1., .05, rt.h.checker)
    assert hit[0] == "dynamic_obstacle_clearance" and hit[1]["transition"] == "rim_exit"
    assert ctx.frame is rt.frame
    dt = .05 / 52
    _, swept = ctx.rim.check(rt.scheduler, rt.frame.points + [velocity*dt, 0., GAP+RADIUS],
                             rt.h.checker.pr, dt, half_dt=dt)
    assert swept["need"] == pytest.approx(.007057748087540942)


@pytest.mark.parametrize("height", [0., .03])
def test_withdrawal_remains_checked_in_world_after_first_free_tick(height):
    rt = rig(.063, velocity=.06)
    rows = []
    original = rt.scheduler.check_dynamic_q

    def traced(q, finger, t, *, contact_target):
        rows.append((q.copy(), contact_target))
        return original(q, finger, t, contact_target=contact_target)

    rt.scheduler.check_dynamic_q = traced
    assert preview(rt, height) is None
    assert len(rows) == 1 + 40 + 8 + 56
    free = [q for q, target in rows if target is None]
    assert len(free) >= 56 and np.ptp(np.asarray(free)[:, 0]) < 1.e-12
    assert free[-1][2] == pytest.approx(.02 + height)
    # A late static obstruction must still veto the same post-exit path.
    rt.h.checker.clearance = lambda Q, **kw: {"finger": np.where(Q[:,2] >= height+.01, .001, .05)}
    rt.scheduler._static_witness = lambda *args: {}
    hit = preview(rt, height)
    assert hit["reason"] == "static_collision" and hit["step"] >= 96


def test_free_withdrawal_checks_hazard_crossing_between_two_clear_endpoints():
    # The independent body crosses the first pad at t=3.025, z=31.025 mm.
    obstacle = track("other", [[0., -3.025, .031025]], velocity=[0., 1., 0.])
    rt = rig(.063, extra=[obstacle])
    hit = preview(rt, 0.)
    assert hit["anchor"] == "other" and hit["reason"] == "dynamic_collision"
    assert 3. < hit["time_s"] < 3.05


def test_one_jaw_still_in_contact_cannot_exempt_the_other_or_reacquire_clearance():
    rt = rig([.004, GAP])
    a, ck = rt.frame, rt.h.checker
    exit = RimExit(open_latch(a), a)
    p = ck.rm.points_world(rt.h.rb.q())[0]
    _, hit = exit.check(rt.scheduler, p, ck.pr, 0.)
    assert hit["clearance"] == pytest.approx(GAP)
    p[1, 2] += .002
    assert exit.check(rt.scheduler, p, ck.pr, 0., commit=True) == (False, None)
    p[1, 2] = RADIUS + .001
    assert exit.check(rt.scheduler, p, ck.pr, .05)[1]["transition"] == "rim_exit"


@pytest.mark.parametrize("different_id", [False, True])
def test_independent_body_at_same_material_point_is_not_the_opening_target(different_id):
    other = track("other" if different_id else "carrier")
    other.independent_release = True
    rt = rig(.004, extra=[other])
    q = np.zeros((2, 7))
    hit = rt.scheduler.check_dynamic_q(q[0], .04, 0., contact_target="carrier")
    assert hit["anchor"] == other.anchor_id and hit["group"] == "finger"
    timed = NS(q=q, p=q[:, :3], t=np.array([0., .05]), tube=np.zeros(2))
    hit = certify_dynamic_timed(rt.h.checker, timed, 0., rt.entities, .04, target="carrier",
                                target_anchor=rt.frame, collision_points=rt.guarded_world_points)
    assert hit["anchor"] == other.anchor_id and hit["group"] == "finger"


def test_stationary_wait_cannot_retain_an_expired_or_replaced_source():
    rt = rig(.004)
    a = rt.frame
    rt.h.motion._dyna_release = open_latch(a)
    a.valid_until_s = .05
    ctx = MovingFrameSegment(rt.h.motion)
    q = rt.h.rb.q()
    assert ctx.check_command(q, q, -1., .05, rt.h.checker) is None
    rt.now = .05
    issue = ctx.check_command(q, q, -1., .05, rt.h.checker)
    assert issue[1]["group"] == "expired_prediction"
    rt.now = 0.
    rt.tracks[a.anchor_id] = track()
    assert ctx.check_command(q, q, -1., .05, rt.h.checker)[1]["group"] == "untracked_dynamic"


@pytest.mark.parametrize("height", [0., .03])
def test_bounded_preview_never_projects_the_carrier_beyond_its_horizon(height):
    rt = rig(.063, velocity=.06)
    a = rt.frame
    a.prediction_horizon_s = 4.
    transform = a.transform_at
    times = []

    def bounded(t):
        assert t <= 4. + 1.e-9
        times.append(t)
        return transform(t)

    a.transform_at = bounded
    assert preview(rt, height) is None
    assert max(times) == pytest.approx(4.) and rt.scheduler._preview_actions == 80
    assert preview(rt, height, arrival=4.01)["group"] == "expired_prediction"


@pytest.mark.parametrize("missing", ["tracker", "last_head", "fresh_for_tick", "step_pre", "step_post", "stale"])
def test_no_preview_prefix_without_active_refresh_and_physical_gates(missing):
    rt = rig(.063, velocity=.06)
    rt.frame.prediction_horizon_s = 4.
    if missing == "stale":
        rt.observation_due = lambda before_next: True
    elif missing.startswith("step_"):
        setattr(rt.h.rb, missing, None)
    else:
        setattr(rt, missing, None)
    hit = preview(rt, .03)
    assert hit["step"] == 81 and hit["group"] == "expired_prediction"


@pytest.mark.parametrize("end,accepted", [(2.4, False), (2.449999, False), (2.45, True)])
def test_boundary_requires_one_ordinary_interval_after_departure(end, accepted):
    rt = rig(.063, velocity=.06)
    rt.frame.valid_until_s = end
    hit = preview(rt, .03)
    if accepted:
        assert hit is None and rt.scheduler._preview_actions == 49
    else:
        assert hit["step"] == 49 and hit["group"] == "expired_prediction"


@pytest.mark.parametrize("skill", ["wait", "no_direction", "reentry", "bound"])
def test_prefix_not_granted_for_stationary_or_inward_commands(skill):
    rt = rig(.003 if skill == "bound" else .02)
    rt.frame.valid_until_s = .45
    latter = (cmd("wait", max_steps=5) if skill == "wait" else
              cmd("move_relative", xyz_m=[0., 0., 0. if skill == "no_direction" else
                                           -.01 if skill == "reentry" else .01]))
    hit = rt.scheduler._contact_path(np.zeros(7), np.eye(3), np.zeros(3), 0.,
                                     [cmd("set_gripper", gripper="open"), latter], .02, "carrier")
    assert hit["step"] == 10 and hit["group"] == "expired_prediction"


def test_actual_high_exit_stops_advection_and_forbids_a_return_to_the_same_rim():
    rt = rig(.02, velocity=.06)
    m = rt.h.motion
    m._dyna_release = open_latch(rt.frame)
    rt.near_clock_anchor = rt.frame.anchor_id
    ctx = MovingFrameSegment(m)
    ctx.advance(np.eye(3), np.zeros(3), np.zeros(3), np.zeros(3))
    assert ctx.frame is rt.frame is rt.near_clock_anchor is None and m._dyna_release is None
    np.testing.assert_array_equal(ctx.compose(np.zeros(6), np.eye(3), np.zeros(3)), np.zeros(6))
    q = m.rb.q()
    q[0], q[2] = .003, -.016
    assert ctx.check(q[:7], .04, .05)["group"] == "finger"


def test_same_name_replacement_even_sharing_cloud_cannot_inherit_finger_allowance():
    rt = rig(.003)
    impostor = track()
    impostor.points = rt.frame.points
    rt.entities.insert(0, impostor)
    hit = rt.scheduler.check_dynamic_q(np.zeros(7), .04, 0., contact_target="carrier")
    assert hit["anchor"] == "carrier" and hit["group"] == "finger"


def test_stale_measured_lead_rejected_before_projecting_carrier():
    from reham.execution.contact import ContactLost

    rt = rig(.003, velocity=.06)
    rt.h.cm.tau_lead = .08
    rt.frame.valid_until_s = .1
    ctx = MovingFrameSegment(rt.h.motion)
    with pytest.raises(ContactLost, match="expired_prediction"):
        ctx.advance(np.eye(3), np.zeros(3), np.zeros(3), np.zeros(3))


@pytest.mark.parametrize("gap,velocity,blocked", [(.0041, 0., False), (.0048, 0., True), (.0041, .08, True)])
def test_sweep_padding_cannot_expand_the_contact_domain(gap, velocity, blocked):
    rt = rig(gap, velocity=velocity)
    rm = rt.h.rm
    exit = RimExit(open_latch(rt.frame), rt.frame)
    pos = rm.points_world(rt.h.rb.q())[0]
    radii = rm.points.radius
    # A volume that still overlaps the legal contact domain may also contain
    # a forbidden pose beyond it. Include both bin radius and carrier motion.
    assert exit.check(rt.scheduler, pos, radii, 0., commit=True) == (False, None)
    _, hit = exit.check(rt.scheduler, np.tile(pos, (2, 1)), np.tile(radii+.0006, 2),
                        0., half_dt=.01, native_radii=radii)
    assert (hit is not None) == blocked


def test_failed_preview_does_not_mark_a_measured_jaw_as_already_free():
    rt = rig([.004, .01])
    latch = rt.h.motion._dyna_release = open_latch(rt.frame)
    hit = rt.scheduler._contact_path(np.zeros(7), np.eye(3), np.zeros(3), 0.,
                                     [cmd("move_relative", xyz_m=[0., 0., .01])], .04, "carrier")
    assert hit["transition"] == "rim_exit" and "cleared" not in latch


def raised_load_rig():
    # Two jaws 40 mm apart straddle a load whose top is 25 mm above the
    # carrier. At 60 mm/s it can reach a stationary jaw in 1/3 second.
    rt = rig(.063, velocity=.06)
    rt.payload_local = np.array([[.020, 0., .075]])
    rt.h.checker.point_clearance = lambda x, *args, **kw: np.ones(len(x))
    return rt


def test_preview_ends_permissions_at_rim_but_follows_load_until_clear():
    rt = raised_load_rig()
    samples = []
    original = rt.scheduler.check_dynamic_q

    def record(q, finger, t, *, contact_target):
        samples.append((q.copy(), contact_target))
        return original(q, finger, t, contact_target=contact_target)

    rt.scheduler.check_dynamic_q = record
    assert preview(rt, 0.) is None
    assert samples[47][1] == "carrier"
    assert all(target is None for q, target in samples[48:])
    # During the upward motion the carrier still translates 3 mm per tick.
    q = np.array([row[0] for row in samples])
    np.testing.assert_allclose(np.diff(q[48:65, 0]), .003, atol=1.e-9)
    np.testing.assert_allclose(q[64:, 0], q[64, 0], atol=1.e-9)
    assert q[63, 2] + .063 < .025 + .007 <= q[64, 2] + .063


@pytest.mark.parametrize("case", ["rising", "approaching", "touching", "stale", "unguarded"])
def test_rolling_retreat_requires_two_separating_clear_poses_in_the_load_frame(case):
    rt = raised_load_rig()
    horizon = 2.65 if case == "approaching" else 3.
    rt.frame.prediction_horizon_s = horizon
    if case == "touching":
        rt.payload_local[0, 0] = .004
    elif case == "stale":
        rt.observation_due = lambda before_next: True
    elif case == "unguarded":
        rt.h.rb.step_post = None
    events = {}
    rt.h.log = lambda name, **details: events.update({name: details})
    hit = preview(rt, 0.)
    if case == "rising":
        assert hit is None
        evidence = events["interaction_preview_horizon"]
        assert evidence["contact_end_tick"] == 48
        assert evidence["frame_exit_tick"] is None
        assert evidence["preview_until_s"] == pytest.approx(horizon, abs=1.e-12)
    else:
        assert hit["group"] == "expired_prediction"
        assert hit["step"] == round(horizon/.05) + 1
        assert "interaction_preview_horizon" not in events


def test_actual_jaws_follow_raised_load_under_ordinary_margins_and_cannot_reenter():
    from reham.execution.material import MaterialRuntime

    rt = rig(.012, velocity=.06)
    m = rt.h.motion
    m._dyna_release = open_latch(rt.frame, np.array([[.020, 0., .025]]))
    rt.motion, rt.near_clock_anchor = m, "carrier"
    ctx = m._moving_frame_segment = MovingFrameSegment(m)
    ctx.advance(np.eye(3), np.zeros(3), np.zeros(3), np.zeros(3))
    assert ctx.frame is rt.frame and ctx.frame is not None
    assert ctx.rim.contact_ended and ctx.rim.follow_load and ctx.world_moving
    for phase in ("clock_wait", "contact", "retreat"):
        assert MaterialRuntime._tick_target(rt, phase) is None
    q = m.rb.q()
    q[0], q[2] = .003, -.009
    assert ctx.check(q[:7], .04, .05)["transition"] == "rim_exit"
    q[0], q[2] = 0., .022
    m.rb.q = lambda: q.copy()
    ctx.after_tick("move_relative")
    assert ctx.frame is rt.frame is m._dyna_release is rt.near_clock_anchor is None


def test_swept_fingers_use_the_same_sampling_as_the_per_sphere_contact_latch():
    rt = rig(.003)
    m = rt.h.motion
    m._dyna_release = open_latch(rt.frame)
    # Resampling the arm changes the RNG stream before the fingers. Native
    # and contact meshes may have unrelated counts even at equal spacing.
    rt.h.rm = NS(points=NS(radius=np.full(3, .0024), group=np.full(3, 2)),
                 points_world=lambda *args, **kw: pytest.fail("used unrelated finger indices"))
    ctx = MovingFrameSegment(m)
    q = m.rb.q()
    assert ctx.check_command(q, q, -1., .05, rt.h.checker) is None
    q[2] = .003
    hit = ctx.check_command(q, q, -1., .05, rt.h.checker)
    assert hit[1]["transition"] == "rim_exit"


@pytest.mark.parametrize("bad", [np.ones((4, 2)), np.array([[0., np.nan, 1.]])])
def test_unusable_release_geometry_cannot_change_the_carrier_latch(bad):
    from reham.execution.contact import ContactLost

    with pytest.raises(ContactLost, match="invalid_release_geometry"):
        open_latch(track(), bad)
