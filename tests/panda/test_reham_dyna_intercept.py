"""Boundary checks for the moving-geometry certificate and pre-contact handoff."""

from types import SimpleNamespace

import numpy as np
import pytest

from reham.execution.intercept import _Surface, handoff_error
from reham.world.tracker import TrackedAnchor, SE3_POSE
from reham.geometry import rot_z
from reham.execution.trace import Flight, TraceSession


class FlightProbe(TraceSession):
    """An explicit scheduler port for tests that supply an already solved trajectory."""
    def __init__(self, **attrs):
        self._flight = Flight()
        self.budget_ms = 10000.
        vars(self).update(attrs)

    def submit(self, *args):
        with self._flight.certificate(*args):
            return self.execute(*args)

    def propose(self, ends, *args):
        prepared = self._flight.prepare(ends)
        if prepared:
            return self.move(prepared, *args)



def test_standoff_gate_checks_each_of_the_three_measured_quantities():
    rb = SimpleNamespace(eef_pose=lambda: (np.eye(3), np.zeros(3)), joint_vel=lambda: np.zeros(7))
    assert handoff_error(rb, np.eye(3), np.zeros(3))["handoff_ok"]
    assert not handoff_error(rb, np.eye(3), np.array([0.011, 0, 0]))["handoff_ok"]
    assert not handoff_error(rb, rot_z(0.051), np.zeros(3))["handoff_ok"]
    rb.joint_vel = lambda: np.full(7, 0.06)
    assert not handoff_error(rb, np.eye(3), np.zeros(3))["handoff_ok"]


def test_finger_contact_exception_is_for_the_bound_entity_only():
    track = TrackedAnchor("tray", state=SE3_POSE, points=np.array([[0.0, 0.0, 0.0]]))
    surface = _Surface(track)
    pts, radii, groups = np.array([[0.0, 0.0, 0.0105]]), np.array([0.003]), np.array([2])
    assert surface.check(pts, radii, groups, 0.0, "other", 0.0) is None
    pts[0, 2] = 0.005
    assert surface.check(pts, radii, groups, 0.0, "other", 0.0)["group"] == "finger"
    assert surface.check(pts, radii, groups, 0.0, "tray", 0.0) is None
    assert surface.check(pts, radii, np.array([0]), 0.0, "tray", 0.0)["group"] == "arm"


# Keep the former single-arrival ablation only as an offline negative control.
def _arrival_surface(entity, arrival):
    """Save the observation and its single predicted arrival transform before execution."""
    pose = entity.transform_at(arrival).copy()
    observed = getattr(entity, "live_points", None)
    return _Surface(SimpleNamespace(
        anchor_id=entity.anchor_id, current_time=entity.current_time, points=entity.points.copy(),
        independent_release=getattr(entity, "independent_release", False),
        live_points=(entity.points if observed is None else observed).copy(),
        measured_transform=entity.measured_transform.copy(), center=entity.center.copy(),
        linear_velocity=np.zeros(3), angular_velocity=np.zeros(3),
        transform_at=lambda _: pose))


def test_arrival_only_guard_keeps_one_obstacle_pose_through_execution():
    track = TrackedAnchor("tray", state=SE3_POSE, points=np.array([[0., 0., 0.]]))
    track.linear_velocity = np.array([.1, 0., 0.])
    snapshot = _arrival_surface(track, 1.0)
    # The live certificate must see the moving obstacle at different times.
    live = _Surface(track)
    assert snapshot.surface_speed == 0. and live.surface_speed == pytest.approx(.1)
    arm = np.array([0])
    for time in (0., .5, 1.5):
        assert live.check(np.array([[time*.1, 0., 0.]]), np.array([.002]), arm, time, None, 0.)
        assert live.check(np.array([[.1, 0., 0.]]), np.array([.002]), arm, time, None, 0.) is None
    # A subsequent visual update changes the live track, not the stored arrival geometry.
    track.points[:] = 1.
    track.linear_velocity[:] = 0.
    def guard(point, t):
        return snapshot.check(np.array([point]), np.array([.002]), np.array([0]), t, None, 0.)
    for t in (0., .5, 1.5):
        assert guard([.1, 0., 0.], t)["group"] == "arm"
        assert guard([0., 0., 0.], t) is None


def test_estimated_surface_translation_and_rotation_apply_in_world_coordinates():
    track = TrackedAnchor(
        "tray",
        state=SE3_POSE,
        points=np.array([[0.1, 0.0, 0.0]]),
        center=np.zeros(3),
        angular_velocity=np.array([0.0, 0.0, np.pi / 2]),
    )
    surface = _Surface(track)
    tip = np.array([[0.0, 0.1, 0.0]])
    radii, groups = np.zeros(1), np.zeros(1, dtype=int)
    assert surface.check(tip, radii, groups, 0.0, None, 0.0) is None
    assert surface.check(tip, radii, groups, 1.0, None, 0.0)["anchor"] == "tray"


def test_finger_alias_rechecks_unshared_wall_and_requires_observed_co_motion():
    wood = TrackedAnchor("wood", state=SE3_POSE, points=np.array([[0.0, 0.0, 0.0]]))
    carrier = TrackedAnchor("carrier", state=SE3_POSE, points=np.array([[0.0, 0.0, 0.0], [0.012, 0.0, 0.0]]))
    target, combined = _Surface(wood), _Surface(carrier)
    groups, radii = np.array([2]), np.array([0.002])
    assert combined.check(np.zeros((1, 3)), radii, groups, 0.0, "wood", 0.0, target)["group"] == "finger"
    wood.live_points, carrier.live_points = wood.points.copy(), carrier.points.copy()
    assert combined.check(np.zeros((1, 3)), radii, groups, 0.0, "wood", 0.0, target) is None
    hit = combined.check(np.array([[0.005, 0.0, 0.0]]), radii, groups, 0.0, "wood", 0.0, target)
    np.testing.assert_array_equal(hit["obstacle_observed_m"], [0.012, 0, 0])
    assert combined.check(np.zeros((1, 3)), radii, np.array([1]), 0.0, "wood", 0.0, target)["group"] == "palm"
    wood.linear_velocity[0] = 0.02
    assert combined.check(np.zeros((1, 3)), radii, groups, 0.0, "wood", 0.0, target)["group"] == "finger"


def test_comoving_horizontal_support_deck_uses_4mm_plane_margin_while_vertical_wall_keeps_7mm():
    xs, ys = np.meshgrid(np.linspace(-0.08, 0.08, 17), np.linspace(-0.08, 0.08, 17))
    deck_pts = np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, 0.926)])
    bxs, bys, bzs = np.meshgrid(
        np.linspace(-0.015, 0.015, 5), np.linspace(-0.015, 0.015, 5), np.linspace(0.926, 0.956, 5)
    )
    block_pts = np.column_stack([bxs.ravel(), bys.ravel(), bzs.ravel()])
    vel = np.array([0.0, 0.058, 0.0])
    block = TrackedAnchor("blocktop", state=SE3_POSE, points=block_pts, center=block_pts.mean(0), linear_velocity=vel.copy())
    belt = TrackedAnchor("__motion_0", state=SE3_POSE, points=deck_pts, center=deck_pts.mean(0), linear_velocity=vel.copy())
    s_block, s_belt = _Surface(block), _Surface(belt)
    radii, groups = np.array([0.0024]), np.array([2])
    # 1.86 mm vertical finger-to-deck clearance (like live belt_pick Queue 2) passes (>= 1.2 mm):
    finger_ok = np.array([[0.04, 0.0, 0.926 + 0.0024 + 0.00186]])
    block.live_points = block_pts.copy()
    assert s_belt.check(finger_ok, radii, groups, 0.0, "blocktop", 0.0, s_block)["need"] == pytest.approx(.007)
    belt.live_points = deck_pts.copy()
    assert s_belt.check(finger_ok, radii, groups, 0.0, "blocktop", 0.0, s_block) is None
    # < 1.2 mm vertical finger-to-deck clearance is still rejected:
    finger_low = np.array([[0.04, 0.0, 0.926 + 0.0024 + 0.0006]])
    hit_low = s_belt.check(finger_low, radii, groups, 0.0, "blocktop", 0.0, s_block)
    assert hit_low is not None and hit_low["need"] == pytest.approx(0.0012)
    # A raised vertical box wall on the same carrier still enforces the full 7.0 mm margin:
    wz = np.linspace(0.928, 0.960, 9)
    wy = np.linspace(-0.04, 0.04, 9)
    wy_g, wz_g = np.meshgrid(wy, wz)
    wall_pts = np.column_stack([np.full(wy_g.size, 0.0464), wy_g.ravel(), wz_g.ravel()])
    box_carrier = TrackedAnchor(
        "box", state=SE3_POSE, points=np.vstack([deck_pts, wall_pts]), center=deck_pts.mean(0), linear_velocity=vel.copy()
    )
    box_carrier.live_points = box_carrier.points.copy()
    s_box = _Surface(box_carrier)
    assert s_box.check(finger_ok, radii, groups, 0.0, "blocktop", 0.0, s_block)["group"] == "finger"


def test_rejected_close_window_can_request_only_native_standoffs_for_nontarget_surface():
    from reham.execution.intercept import InterceptScheduler

    hit = dict(group="finger", anchor="carrier", reason="dynamic_collision")
    select = InterceptScheduler._next_standoff
    assert select(hit, 0.0, "wood") == 0.005
    assert select(hit, 0.005, "wood") == 0.010
    assert select(hit, 0.030, "wood") is None
    assert select(dict(hit, anchor="wood"), 0.0, "wood") is None
    assert select(dict(hit, group="arm"), 0.0, "wood") is None


def test_alternate_staging_uses_different_reachable_interior_on_observed_return():
    from reham.execution.intercept import InterceptScheduler

    history = {}
    for k, x in enumerate([-0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15, 0.1, 0.05]):
        T = np.eye(4)
        T[0, 3] = x
        history[k] = T
    a = TrackedAnchor(
        "target",
        state=SE3_POSE,
        center=np.array([0.05, 0, 0]),
        measured_transform=history[k],
        linear_velocity=np.array([-0.06, 0, 0]),
    )
    a._poses = history
    rm = SimpleNamespace(
        limits=np.tile([-1.0, 1.0], (7, 1)), solve_ik=lambda *_args, **_kwargs: np.zeros((1, 7))
    )
    h = SimpleNamespace(
        scene=SimpleNamespace(lo=np.full(3, -1.0), hi=np.ones(3)),
        rm=rm,
        rb=SimpleNamespace(q=lambda: np.zeros(9)),
        _finger=lambda: 0.04,
        log=lambda *a, **k: None,
    )
    rt = SimpleNamespace(h=h, now=0.0, target_pose=lambda _t: (np.eye(3), a.center))
    scheduler = InterceptScheduler(rt)
    R, p, T = scheduler._alternate_phase(a, [np.array([0.10, 0, 0])])
    np.testing.assert_allclose(p, 0, atol=0.001)
    np.testing.assert_allclose(T[:3, 3], p)


def test_raised_standoff_retains_partial_pad_grasps_and_rejects_disjoint_material():
    from reham.execution.intercept import InterceptScheduler

    h = SimpleNamespace(gripper_geom={"pad_z": (-0.0116, 0.0044), "pad_y": 0.008})
    scheduler = InterceptScheduler(SimpleNamespace(h=h))
    points = np.zeros((100, 3))
    points[:, 2] = np.linspace(0, 0.032, 100)
    a = TrackedAnchor("wood", state=SE3_POSE, points=points)
    hit = scheduler._grasp_overlap(a, np.eye(4), np.eye(3), np.zeros(3), 0.04)
    assert hit is None
    assert (
        scheduler._grasp_overlap(a, np.eye(4), np.eye(3), np.array([0.0, 0.0, -0.020]), 0.04)["reason"]
        == "disjoint_grasp_material"
    )
    assert scheduler._grasp_overlap(a, np.eye(4), np.eye(3), np.array([0, 0, 0.008]), 0.04) is None


def test_unnamed_transit_certifies_other_moving_bodies_without_a_target_pose():
    from reham.execution.intercept import InterceptScheduler

    track = TrackedAnchor("crossing", state=SE3_POSE, points=np.array([[1.0, 1.0, 1.0]]))
    rb = SimpleNamespace(
        eef_pose=lambda: (np.eye(3), np.zeros(3)),
        q=lambda: np.zeros(9),
        steps=0,
        realtime_factor=0.0,
        compensate=lambda *_: 0,
    )
    dispatched = []
    tm = FlightProbe(execute=lambda *_: dispatched.append(1), move=lambda *_: None, cfg={"q_tol": 0.02})
    ck = SimpleNamespace(
        pg=np.array([0]), pr=np.array([0.01]), world_points=lambda Q, finger: (np.zeros((len(Q), 1, 3)), None)
    )
    h = SimpleNamespace(rb=rb, tm=tm, held=None, checker=ck, ex=SimpleNamespace(), log=lambda *_a, **_k: None)
    rt = SimpleNamespace(
        h=h,
        frame=None,
        entities=[track],
        tracks={"crossing": track},
        following=[],
        parts={"cert4d"},
        now=0.0,
        last_jump=None,
    )
    timed = SimpleNamespace(
        t=np.array([0.0, 0.05]),
        q=np.zeros((2, 7)),
        p=np.zeros((2, 3)),
        R=np.repeat(np.eye(3)[None], 2, axis=0),
        tube=np.array([0.01, 0.01]),
    )
    req = SimpleNamespace(request_id="T", start_q=np.zeros(7))

    def transit(goals, name):
        tm.submit(req, SimpleNamespace(timed=timed, standoff=0.0), None, -1.0, 0.04)
        return True, "arrived", {"candidate": 0}

    assert InterceptScheduler(rt).transit(transit, [(0, np.eye(3), np.zeros(3))], None)[0]
    assert dispatched == [1]

@pytest.mark.parametrize(
    "loss_phase,reason",
    [("alternate_plan", "anchor_tracking_lost"), ("staging_search", "target_passed_window"),
     ("before_launch", "anchor_tracking_lost"), ("rebound", "anchor_tracking_lost")],
)
def test_transit_reobserves_if_planning_time_invalidates_the_requested_target(loss_phase, reason):
    from reham.execution.intercept import InterceptScheduler, _Retry

    target = TrackedAnchor("pick", state=SE3_POSE, ever_moved=True, linear_velocity=np.array([0., .06, 0.]))
    proposals, submissions, actions = [], [], []
    execute = lambda *_: actions.append("flight")
    move = lambda *_: None
    tm = FlightProbe(execute=execute, move=move)
    rb = SimpleNamespace(eef_pose=lambda: (np.eye(3), np.zeros(3)), steps=4152)
    h = SimpleNamespace(rb=rb, tm=tm, held=None, log=lambda *args, **kwargs: None)
    rt = SimpleNamespace(h=h, frame=target, now=207.6, following=[], parts={"twist", "replan"},
                         missing_anchor_reason=lambda ident: reason)
    def target_pose(t):
        assert rt.frame is target
        return np.eye(3), target.transform_at(t)[:3,3]
    rt.target_pose = target_pose

    def compensate(_duration, cause):
        if cause == loss_phase or (loss_phase=="rebound" and cause=="alternate_plan"):
            rb.steps += 4
            rt.now = 207.8
            if loss_phase == "rebound":
                rt.frame = TrackedAnchor("replacement", state=SE3_POSE)
            else:
                target.state, target.reason = "UNTRACKED", "anchor_tracking_lost"

    rb.compensate = compensate
    scheduler = InterceptScheduler(rt)

    def propose(a, attempted):
        proposals.append(len(attempted))
        rotation, point = rt.target_pose(rt.now)
        return rotation, point + [.05,0,0], a.transform_at(rt.now)

    scheduler._alternate_phase = propose
    scheduler._outside_outbound = lambda *_: False

    def native_plan(goals, name):
        submissions.append(goals)
        if loss_phase == "before_launch":
            rb.compensate(.2, "before_launch")
            # TRACE returned a path, but the planning wait invalidated its target.
            timed = SimpleNamespace(t=np.array([0., .25]))
            tm.submit(SimpleNamespace(start_q=np.zeros(7)), SimpleNamespace(timed=timed), None, -1., .04)
        if len(submissions) == 1:
            raise _Retry("interaction_window", group="finger", anchor="other",
                         window_reason="dynamic_collision", actual_standoff_m=0.)
        # Reproduce e47 step 4156: an alternate was active, and TRACE returned
        # no path after a sensor update in the planning clock.
        rb.compensate(.2, "alternate_plan")
        return False, "no_path", {}

    result = scheduler.transit(native_plan, [(0, np.eye(3), np.array([.1,0,0]))], "target")
    assert result == (False, reason, {"anchor":"pick", "require_reobserve":True})
    assert rb.steps==4156 and not actions
    assert len(submissions)==(2 if loss_phase in ("alternate_plan","rebound") else 1)
    assert len(proposals)==(0 if loss_phase=="before_launch" else 1)
    assert tm.execute is execute and tm.move is move
