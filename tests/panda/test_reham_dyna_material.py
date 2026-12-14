import numpy as np
from reham.geometry import transform_points
from reham.execution.patch import reobserve_material
from reham.world.tracker import TrackedAnchor
from reham.perception.frames import Frame


def translation(x):
    T = np.eye(4)
    T[0, 3] = x
    return T


def material_frame():
    pts = np.array([[x * 0.002, y * 0.002, 0.4] for x in range(-3, 4) for y in range(-3, 4)])
    patch = TrackedAnchor("small", state="UNTRACKED", ever_moved=True)
    carrier = TrackedAnchor("large", state="SE3_POSE", ever_moved=True)
    for a, last in ((patch, 8), (carrier, 12)):
        a._poses = {s: translation(s * 0.0015) for s in range(0, last + 1, 4)}
        a._origin = pts.mean(0)
        a._reference = pts
        a._colors = np.broadcast_to([0.8, 0.13, 0.18], pts.shape)
        a.measured_transform = a._poses[last]
        a.points = transform_points(a.measured_transform, pts)
        a.center = a.points.mean(0)
        a.current_time = last * 0.05
        a.linear_velocity = np.array([0.03, 0.0, 0.0])
    depth = np.full((90, 120), 0.4, dtype=np.float32)
    rgb = np.full((90, 120, 3), [25, 150, 160], dtype=np.uint8)
    frame = Frame(
        "head",
        rgb,
        depth,
        np.array([[400, 0, 60], [0, 400, 45], [0, 0, 1]]),
        np.eye(4),
        np.zeros(depth.shape, bool),
        12,
        np.zeros(9), dt_s=.05,
    )
    x, y = np.floor(frame.project(carrier.points)[0]).astype(int).T
    frame.rgb[y, x] = [204, 33, 46]
    return patch, carrier, frame


def test_reobserve_keeps_entire_collision_cloud_and_does_not_overwrite_lost_track():
    patch, carrier, frame = material_frame()
    new, details = reobserve_material(patch, [carrier], frame)
    np.testing.assert_allclose(new.points, carrier.points)
    assert len(new.live_points) >= 7 and len(new.points) == len(patch.points)
    assert patch.state == "UNTRACKED" and details["shared_steps"] == [0, 4, 8]
    np.testing.assert_allclose(new.transform_at(0.8)[0, 3], 0.024)
    # The original geometry stays in the native collision-sphere check.
    from reham.execution.intercept import _Surface

    assert _Surface(new).check(new.center[None], np.array([0.007]), np.array([0]), 0.6, None, 0.0)


def test_occlusion_different_material_or_different_motion_keeps_lost_obstacle():
    patch, carrier, frame = material_frame()
    frame.robot_mask[:] = True
    assert reobserve_material(patch, [carrier], frame) is None
    frame.robot_mask[:] = False
    frame.rgb[:] = [50, 110, 180]
    assert reobserve_material(patch, [carrier], frame) is None
    frame.rgb[:] = [204, 33, 46]
    assert reobserve_material(patch, [carrier], frame) is None
    patch, carrier, frame = material_frame()
    frame.depth[:] = 0.41
    assert reobserve_material(patch, [carrier], frame) is None
    patch, carrier, frame = material_frame()
    carrier._poses[4] = translation(-0.02)
    assert reobserve_material(patch, [carrier], frame) is None
