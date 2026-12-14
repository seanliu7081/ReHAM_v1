import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from reham.world.tracker import (
    R3_POSITION,
    UNTRACKED,
    AnchorTracker,
    TrackedAnchor,
)
from reham.perception.frames import Frame


class ColorClick:
    def predict(self, rgb, uv):
        # Deterministic segmentation double. The image-level GPU check uses SAM 3.1.
        color = rgb[uv[1], uv[0]]
        return [(np.all(rgb == color, axis=2), 1.0)]


def frame(step, col, *, hidden=False, view="agentview"):
    size = 128
    rgb = np.full((size, size, 3), 30, np.uint8)
    depth = np.full((size, size), 1.1, np.float32)
    region = np.s_[51:73, col : col + 15]
    rgb[region], depth[region] = [170, 90, 40], 0.8
    robot = np.zeros((size, size), bool)
    robot[region] = hidden
    K = np.array([[200.0, 0.0, 64.0], [0.0, 200.0, 64.0], [0.0, 0.0, 1.0]])
    return Frame(view, rgb, depth, K, np.eye(4), robot, step, np.zeros(9), dt_s=.05)


def test_late_static_window_keeps_measured_translation_and_unknown_has_no_pose():
    tracker = AnchorTracker(None, point_masks=ColorClick())
    frames = [frame(i * 4, 20 if i < 10 else 70) for i in range(22)]
    a = tracker.bind("picked-after-return", (25, 61), iter(frames))
    assert a.state != UNTRACKED
    np.testing.assert_allclose(a.measured_transform[:3, 3], [0.2, 0.0, 0.0], atol=0.001)
    np.testing.assert_allclose(a.transform_at(10.0), a.measured_transform, atol=1.0e-6)
    np.testing.assert_array_equal(a.linear_velocity, 0.0)
    assert a.ever_moved
    assert tracker.dynamic_mask(frames[-1])[61, 75]
    assert tracker.dynamic_mask(frames[0])[61, 25]
    assert not tracker.dynamic_mask(frames[-1])[61, 25]
    assert tracker.update(a.anchor_id, frame(88, 70, hidden=True)).state == UNTRACKED
    with np.testing.assert_raises_regex(ValueError, "anchor_tracking_lost"):
        a.transform_at(11.0)


def test_live_observation_after_static_launch_and_same_tick_camera_fallback():
    tracker = AnchorTracker(None, point_masks=ColorClick())
    first = frame(0, 20)
    a = tracker.bind("a", (25, 60), [first, frame(4, 20)])
    assert not a.ever_moved
    assert tracker.update("a", frame(8, 70)).ever_moved
    a = tracker.update(
        "a", frame(12, 70, hidden=True), fallback=lambda: frame(12, 70, view="robot0_eye_in_hand")
    )
    assert a.state != UNTRACKED
    assert abs(a.center[0] - a._origin[0] - 0.2) < 0.001


def test_feedforward_rotates_about_measured_material_center():
    a = TrackedAnchor(
        "a",
        state="SE3_POSE",
        center=np.array([0.2, -0.3, 0.5]),
        angular_velocity=np.array([0.0, 0.0, 0.5]),
        current_time=1.0,
    )
    delta = a.transform_at(2.0)
    np.testing.assert_allclose(delta[:3, :3] @ a.center + delta[:3, 3], a.center, atol=1.0e-12)
    np.testing.assert_allclose(Rotation.from_matrix(delta[:3, :3]).as_rotvec(), [0, 0, 0.5])
    a.state = R3_POSITION
    assert a.check_orientation(True, True) == "yaw_unobservable_reobserve"
    assert a.check_orientation(False, True) is None


def test_unselected_motion_discovery_uses_visible_depth_and_colour():
    tracker = AnchorTracker(None, point_masks=ColorClick())
    old, new = frame(0, 20), frame(4, 24)
    found = tracker.discover(old, new)
    assert len(found) == 1
    assert 0.075 < found[0].linear_velocity[0] < 0.085
    assert tracker.dynamic_mask(new)[61, 28]


def test_click_template_rejects_payload_and_robot_depth_in_occluded_silhouette():
    from reham.world.tracker import _material_component

    f = frame(0, 40)
    m = np.zeros(f.depth.shape, bool)
    m[47:78, 36:67] = True
    # The proposed segmentation includes support, a hovering occluder, and a 1-pixel
    # strip of mixed depth. Only the selected surface is connected on RGB-D.
    f.depth[48:54, 44:48] = 0.68
    f.rgb[57:63, 52:58] = [20, 30, 160]
    material = _material_component(f, m, (45, 60))
    assert material[62, 48] and not material[50, 45] and not material[60, 53]
    assert not material[74, 38]


def test_collision_surface_retains_carrier_when_a_different_object_enters_the_mask():
    from reham.world.tracker import _publish_surface

    tracker = AnchorTracker(None, point_masks=ColorClick())
    a = tracker.bind("carrier", (26, 60), [frame(0, 20)])
    f = frame(4, 24)
    T = np.eye(4)
    T[0, 3] = 0.016
    # Simulate an occluded carrier and a gripper contaminating the new visual segment.
    visible = a.reference_points[:24] + [0.016, 0, 0]
    contaminated = np.vstack([visible, visible + [0, 0, 0.06]])
    c = np.tile(a._colors[0], (len(contaminated), 1))
    a.points = _publish_surface(a, f, contaminated, c, T)
    assert np.ptp(a.collision_points[:, 1]) >= 0.99 * np.ptp(a.reference_points[:, 1])
    assert a.collision_points[:, 2].max() < 0.81
    assert a.collision_points is a.collision_points


def test_otherwise_static_material_retains_pose_when_gripper_hides_one_half():
    tracker = AnchorTracker(None, point_masks=ColorClick())
    anchor = tracker.bind("rim", (25, 60), [frame(0, 20)])
    before = anchor.measured_transform.copy()
    partial = frame(4, 20)
    partial.robot_mask[49:74, 18:26] = True
    partial.rgb[partial.robot_mask] = 10
    partial.depth[partial.robot_mask] = 0.71
    updated = tracker.update("rim", partial)
    assert updated.state != UNTRACKED
    assert not updated.ever_moved
    np.testing.assert_array_equal(updated.measured_transform, before)


def test_known_held_object_does_not_create_new_motion_geometry():
    tracker = AnchorTracker(None, point_masks=ColorClick())
    old, new = frame(0, 20), frame(4, 24)
    for f in (old, new):
        f.meta["held_mask"] = f.rgb[:, :, 0] > 100
    assert tracker.discover(old, new) == []
    assert tracker.bind("other", (27, 60), [new]).state == UNTRACKED


def test_reacquisition_requires_live_material_and_keeps_the_original_anchor_transform():
    tracker = AnchorTracker(None, point_masks=ColorClick())
    a = tracker.bind("incidental", (25, 60), [frame(0, 20), frame(4, 24)])
    assert tracker.update(a.anchor_id, frame(8, 28, hidden=True)).state == UNTRACKED
    assert tracker.reacquire(a.anchor_id, frame(12, 32, hidden=True)).state == UNTRACKED
    assert tracker.reacquire(a.anchor_id, frame(16, 36)) is a
    assert a.state != UNTRACKED and a.reason is None
    assert abs((a.center - a._origin)[0] - 0.064) < 0.002


def test_verified_free_rays_clear_a_ghost_but_retain_occluded_material_and_depth_edges():
    from reham.world.tracker import _contradicts_depth

    f = frame(0, 20)
    f.depth[:] = 1.0

    def at(u, v, z):
        return [(u + 0.5 - 64) * z / 200, (v + 0.5 - 64) * z / 200, z]

    pts = np.array(
        [at(50, 50, 0.956), at(60, 60, 1.0), at(70, 70, 1.06), at(80, 80, 0.956), at(85, 85, 0.956)]
    )
    f.robot_mask[80, 80] = True
    f.depth[84, 85] = 0.80
    np.testing.assert_array_equal(_contradicts_depth(f, pts), [True, False, False, False, False])


def test_concentric_color_rings_do_not_supply_yaw():
    from reham.world.tracker import _observability

    angle = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    r, theta = np.meshgrid(np.linspace(0.005, 0.065, 20), angle)
    x, y = r * np.cos(theta), r * np.sin(theta)
    pts = np.stack([x.ravel(), y.ravel(), (0.91 + 0.008 * (r / 0.065) ** 2).ravel()], 1)
    colors = np.tile([0.82, 0.8, 0.78], (len(pts), 1))
    colors[(np.sin(r.ravel() * 420) > 0.5)] = [0.7, 0.1, 0.08]
    assert _observability(pts, colors)[0] == R3_POSITION


def test_a_one_pixel_blended_payload_edge_does_not_extend_the_carrier_surface():
    from reham.world.tracker import _supported_depth

    f = frame(0, 20)
    material = np.zeros(f.depth.shape, bool)
    material[45:80, 15:65] = True
    f.depth[material] = 0.93
    f.rgb[material] = [20, 70, 120]
    # A horizontal one-pixel band has support along itself, but no independent
    # tangent plane. Genuine samples on either side retain two-direction support.
    f.depth[60, 22:50] = 0.925
    f.rgb[60, 22:50] = [42, 62, 91]
    pts, rc = f.backproject(material)
    keep = _supported_depth(f, material, pts)
    inner = (rc[:, 1] > 24) & (rc[:, 1] < 48)
    assert not keep[inner & (rc[:, 0] == 60)].any()
    assert keep[inner & (rc[:, 0] == 57)].all()


def test_runtime_recovers_declared_static_destination_only_after_its_surface_returns():
    from types import SimpleNamespace

    from .material_rig import PandaRuntime

    events = []
    h = SimpleNamespace(
        dyna_parts={"cert4d"}, rb=SimpleNamespace(steps=0),
        checker=SimpleNamespace(attached=None),
        log=lambda event, **kw: events.append((event, kw)),
    )
    rt = PandaRuntime(h)
    rt.tracker = AnchorTracker(None, point_masks=ColorClick())
    a = rt.tracker.bind("destination", (25, 60), [frame(0, 20)])
    rt.reference[a.anchor_id] = np.eye(4), a.center.copy()
    h.rb.steps = 4
    rt.update(frame(4, 20, hidden=True), discover=False)
    assert a.state == UNTRACKED and not rt.has_unseen
    h.rb.steps = 8
    rt.update(frame(8, 20, hidden=True), discover=False)
    assert a.state == UNTRACKED and [event for event, _ in events] == ["motion_evidence"]
    assert events[0][1]["state"] == "lost"
    h.rb.steps = 16
    rt.update(frame(16, 20), discover=False)
    assert a.state != UNTRACKED and not a.ever_moved
    np.testing.assert_array_equal(a.measured_transform, np.eye(4))
    assert [entry for entry in events if entry[0] != "motion_evidence"] == [
        ("dyna_anchor_reacquired", {"anchor": "destination", "step_seen": 16})]


def test_other_camera_can_fill_same_material_gaps_without_discarding_adjacent_obstacle():
    from reham.world.tracker import _other_view_surface

    external = frame(8, 24)
    material = external.rgb[:, :, 0] > 100
    points, pixels = external.backproject(material)
    rgb = external.rgb[tuple(pixels.T)] / 255.0
    wrist = frame(8, 24, view="robot0_eye_in_hand")
    wrist.rgb[58:62, 27:31] = [16, 100, 245]
    wrist.robot_mask[65:68, 28:32] = True
    seed = np.zeros_like(material)
    seed[54:56, 29:32] = True
    mask, acquired = _other_view_surface(wrist, seed, points, rgb)
    assert (mask & material).sum() > 0.8 * material.sum()
    assert not mask[58:62, 27:31].any() and not np.any(mask & wrist.robot_mask)
    assert len(acquired) == mask.sum() - seed.sum()


def test_rotation_evidence_distinguishes_straight_and_eccentric_motion():
    tracker = AnchorTracker(None, point_masks=ColorClick())
    a = tracker.anchors["plain"] = TrackedAnchor("plain", state=R3_POSITION)
    a._origin = np.zeros(3)

    def observe(points):
        a._poses = {}
        for i, point in enumerate(points):
            T = np.eye(4)
            T[:2, 3] = point
            a._poses[4 * i] = T
        a.current_time += 1

    theta = np.linspace(0, 1.5, 26)
    observe(np.c_[0.04 * theta, 0.08 * theta])
    assert tracker.rotation_evidence("plain") is None
    observe(0.06 * np.c_[np.cos(theta), np.sin(theta)])
    proof = tracker.rotation_evidence("plain")
    assert proof["source"] == "curved_material_trajectory"
    assert abs(proof["angle_rad"] - 1.5) < 1.0e-6
    assert a.check_orientation(False, True) is None
    assert a.check_orientation(True, True) == "yaw_unobservable_reobserve"


def test_independent_rotating_surface_can_explain_a_stationary_center():
    tracker = AnchorTracker(None, point_masks=ColorClick())
    a = tracker.anchors["target"] = TrackedAnchor("target", state=R3_POSITION)
    b = tracker.anchors["adjacent"] = TrackedAnchor("adjacent", state="SE3_POSE")
    a._origin = b._origin = np.zeros(3)
    a.points = b.points = np.array([[0, 0, 0], [0.01, 0, 0.005]])
    for i, yaw in enumerate(np.linspace(0, 0.4, 12)):
        a._poses[4 * i] = np.eye(4)
        T = np.eye(4)
        T[:3, :3] = Rotation.from_rotvec([0, 0, yaw]).as_matrix()
        b._poses[4 * i] = T
    proof = tracker.rotation_evidence("target")
    assert proof["source"] == "co_moving_surface_pose"
    assert proof["anchor"] == "adjacent"


def test_initial_material_mask_is_read_only_and_preserved_after_a_move():
    tracker = AnchorTracker(None, point_masks=ColorClick())
    initial = frame(0, 22)
    a = tracker.bind("target", (26, 61), [initial, frame(4, 64)])
    assert a.state != UNTRACKED and a._capture is initial
    assert a.capture_mask[61, 26] and not a.capture_mask[61, 68]
    assert a.mask[61, 68] and not a.mask[61, 26]
    assert not a.capture_mask.flags.writeable


def test_partial_robot_occlusion_and_corigid_hosting_preserve_pose_without_merging_independent_body():
    from reham.world.tracker import SE3_POSE, _align

    xs, ys = np.meshgrid(np.linspace(-0.04, 0.04, 15), np.linspace(-0.03, 0.03, 13))
    zs = 0.80 + 0.015 * np.sin(40.0 * xs)
    template = np.column_stack([xs.ravel(), ys.ravel(), zs.ravel()])
    colors = np.column_stack(
        [0.5 + 5.0 * xs.ravel(), 0.5 + 5.0 * ys.ravel(), np.full(xs.size, 0.3)]
    ).clip(0.0, 1.0)
    shift = np.array([0.03, 0.01, 0.0])
    moved_all = template + shift

    # Occlude 58% of the object behind the robot mask; _align must still succeed with exact shift.
    size = 128
    K = np.array([[200.0, 0.0, 64.0], [0.0, 200.0, 64.0], [0.0, 0.0, 1.0]])
    robot = np.zeros((size, size), bool)
    uv, _ = Frame("agentview", np.zeros((size, size, 3), np.uint8), np.ones((size, size), np.float32), K, np.eye(4), robot, 4, np.zeros(9), dt_s=.05).project(moved_all)
    mid_u = int(np.quantile(uv[:, 0], 0.42))
    robot[:, mid_u:] = True
    fr = Frame("agentview", np.zeros((size, size, 3), np.uint8), np.ones((size, size), np.float32), K, np.eye(4), robot, 4, np.zeros(9), dt_s=.05)
    vis = moved_all[:, 0] < (mid_u - 64.0) * 0.80 / 200.0 - 0.004
    T_fit, qual, err = _align(template, colors, moved_all[vis], colors[vis], np.eye(3), allow_rotation=True, frame=fr)
    assert qual >= 0.52 and err < 0.002
    np.testing.assert_allclose(T_fit[:3, 3], shift, atol=0.002)

    # Verify co-rigid body hosting links two rigid peers while rejecting an independent moving neighbor.
    tracker = AnchorTracker(None, point_masks=ColorClick())
    slot = tracker.anchors["slot"] = TrackedAnchor("slot", state=SE3_POSE)
    deck = tracker.anchors["deck"] = TrackedAnchor("deck", state=SE3_POSE)
    indep = tracker.anchors["indep"] = TrackedAnchor("indep", state=SE3_POSE)
    for tr, off in ((slot, [0.0, 0.0, 0.0]), (deck, [0.04, 0.0, 0.0]), (indep, [0.08, 0.0, 0.0])):
        tr._reference = tr._reference_surface = template[:24] + off
        tr.points = tr.live_points = tr._reference.copy()
        tr.center = tr._origin = tr._reference.mean(0)
        tr._last_supported_state = SE3_POSE
        tr.ever_moved = True
        tr._frame = fr
    for step, dx in ((0, 0.0), (4, 0.015), (8, 0.030), (12, 0.045)):
        T_co = np.eye(4)
        T_co[0, 3] = dx
        T_other = np.eye(4)
        T_other[1, 3] = -dx
        slot._poses[step] = T_co.copy()
        deck._poses[step] = T_co.copy()
        indep._poses[step] = T_other.copy()
    slot.measured_transform = slot._poses[12].copy()
    deck.measured_transform = deck._poses[12].copy()
    indep.measured_transform = indep._poses[12].copy()
    slot.current_time = deck.current_time = indep.current_time = 12 * 0.05
    tracker._update_rigid_links(slot, 12)
    assert ("slot", "deck") in tracker.rigid_links and ("deck", "slot") in tracker.rigid_links
    assert ("indep", "slot") not in tracker.rigid_links and ("slot", "indep") not in tracker.rigid_links

    # Advance deck to step 16 while slot is totally occluded; deck must host slot's pose.
    T16 = np.eye(4)
    T16[0, 3] = 0.060
    deck._poses[16] = T16
    deck.measured_transform = T16
    deck.current_time = 16 * 0.05
    fr16 = Frame("agentview", fr.rgb, fr.depth, K, np.eye(4), np.ones((size, size), bool), 16, np.zeros(9), dt_s=.05)
    assert tracker._try_rigid_host(slot, fr16)
    assert slot.state == SE3_POSE and slot.current_time == pytest.approx(16 * 0.05)
    np.testing.assert_allclose(slot.measured_transform[:3, 3], [0.060, 0.0, 0.0], atol=1.0e-6)


def test_registered_load_filters_only_new_material_seeds_and_preserves_known_obstacle():
    from scipy.spatial import cKDTree
    from reham.execution.grasp_pose import RegisteredGraspPose
    from reham.world.tracker import _chroma

    old, new = frame(0, 20), frame(4, 24)
    motion = np.eye(4)
    motion[0, 3] = .016
    shape, rc = old.backproject(old.depth < 1.)
    colors = _chroma(old.rgb[tuple(rc.T)] / 255.)
    poses = (RegisteredGraspPose(0, np.eye(4), cKDTree(shape), colors, .9, .0001),
             RegisteredGraspPose(4, motion, cKDTree(shape + motion[:3, 3]), colors, .9, .0001))
    for fr, start, known in ((old, 61, 90), (new, 66, 94)):
        fr.rgb[75:94, start:start+15] = [20, 170, 110]
        fr.depth[75:94, start:start+15] = .792
        fr.rgb[15:35, known:known+17] = [30, 50, 170]
        fr.depth[15:35, known:known+17] = .7
    tracker = AnchorTracker(None, point_masks=ColorClick())
    other = tracker.bind("existing", (100, 25), [old, new])
    assert other.ever_moved
    previous = other.collision_points.copy()
    found = tracker.discover(old, new, grasp_poses=poses)
    assert len(found) == 1 and found[0].mask[80, 72]
    assert tracker.anchors["existing"] is other
    np.testing.assert_array_equal(tracker.anchors["existing"].collision_points, previous)
    assert "held_mask" not in new.meta


def test_same_color_near_wall_and_occluded_old_material_keep_discovery_seeds():
    from scipy.spatial import cKDTree
    from reham.execution.grasp_pose import RegisteredGraspPose, load_seed_mask
    from reham.world.tracker import _chroma

    old, new = frame(0, 20), frame(4, 24)
    source, rc = old.backproject(old.depth < 1.)
    colors = _chroma(old.rgb[tuple(rc.T)] / 255.)
    transform = np.eye(4)
    transform[0, 3] = .016
    poses = (RegisteredGraspPose(0, np.eye(4), cKDTree(source), colors, .9, .0001),
             RegisteredGraspPose(4, transform, cKDTree(source + transform[:3, 3]), colors, .9, .0001))
    mask = np.zeros_like(old.robot_mask)
    mask[51:73,35:39] = True
    assert load_seed_mask(old, new, mask, *poses)[60, 37]
    # Same pigment, one millimetre in front of the model. The other object's old
    # depth at the same world position distinguishes it even within the 3 mm tolerance.
    for fr in (old, new):
        fr.rgb[51:61,35:39] = [170,90,40]
        fr.depth[51:61,35:39] = .799
    # Below it, a distinct eight-millimetre wall is inside the same connected seed.
    new.depth[62:67,35:39] = .792
    proved = load_seed_mask(old, new, mask, *poses)
    assert not proved[51:61,35:39].any() and not proved[62:67,35:39].any()
    assert proved[70,37]
    old.robot_mask[:] = True
    assert not load_seed_mask(old, new, mask, *poses).any()


def test_reciprocal_surface_flow_vetoes_countermoving_material_at_one_millimetre():
    from reham.execution.grasp_pose import _contradicts_motion

    old, new = frame(0, 20), frame(4, 24)
    old.depth.fill(.799)
    new.depth.fill(.799)
    rng = np.random.default_rng(17)
    brightness = rng.integers(50, 200, size=old.depth.shape)
    old.rgb[:] = np.stack((brightness, brightness // 2, brightness // 3), axis=-1)
    new.rgb[:] = np.roll(old.rgb, -4, axis=1)
    rows, cols = np.mgrid[40:75:4, 40:75:4]
    rc = np.column_stack((rows.ravel(), cols.ravel()))
    shift = np.eye(4)
    shift[0, 3] = 4 * .799 / old.K[0, 0]
    assert _contradicts_motion(old, new, rc, shift).all()
    assert not _contradicts_motion(old, new, rc, np.linalg.inv(shift)).any()
