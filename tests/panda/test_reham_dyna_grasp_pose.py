"""Current material registration is independent of retained collision geometry."""
from types import SimpleNamespace

import numpy as np
from .servo import jaw_encoder
from scipy.spatial import cKDTree

from reham.robots.panda.sim_iface import Frame, HEAD_CAMERA, WRIST_CAMERA
from reham.execution import grasp_pose as grasp_pose


def view(name, step, *, depth=.5, occluded=False, missing_right=False):
    size = 97
    y, x = np.mgrid[:size, :size]
    surface = (abs(x - 48) <= 10) & (abs(y - 48) <= 16)
    plane = np.full((size, size), .72)
    plane[surface] = depth
    if missing_right:
        plane[:, 48:] = .72
    rgb = np.broadcast_to([120, 71, 32], (size, size, 3)).astype(np.uint8)
    k = np.array([[1100., 0., 48.5], [0., 1100., 48.5], [0., 0., 1.]])
    q = np.r_[np.zeros(7), .00365, -.00365]
    T = np.eye(4)
    if name == WRIST_CAMERA:
        T[0, 3] = .002
        k[0, 2] += k[0, 0] * T[0, 3] / .5
    return Frame(name, rgb, plane, k, T, np.full(plane.shape, occluded), step, q, dt_s=.05)


def scene():
    from reham.world.tracker import _chroma
    f = view(WRIST_CAMERA, 1)
    points, rc = f.backproject(f.depth < .6)
    colors = _chroma(f.rgb[tuple(rc.T)] / 255.)
    material = SimpleNamespace(surface=cKDTree(points), colors=colors)
    origin = np.array([0., 0., .5])
    motion = SimpleNamespace(close_pose=(np.eye(3), origin), gripper_command="close",
                             _pad_component=lambda *a, **kw: points)
    h = SimpleNamespace(rb=SimpleNamespace(measured_opening=jaw_encoder()), rm=SimpleNamespace(site_pose=lambda q: (np.eye(3)[None], origin[None])),
                        gripper_geom={"pad_inner_open": .04, "pad_y": .02, "pad_z": [-.006, .006]})
    return SimpleNamespace(h=h, motion=motion, close_step=0, secured_grip=(frozenset({"object"}), .0073),
                           grip_material=material, opening_active=False)


def observe(tracker, rt, step, **kwargs):
    return tracker.observe(rt, view(HEAD_CAMERA, step, **kwargs), view(WRIST_CAMERA, step, **kwargs))


def test_later_exposure_requires_new_absolute_fit_and_retains_last_guard_geometry(monkeypatch):
    rt = scene()
    inputs = []
    def fit(frame, source, pigment, initial, **kwargs):
        inputs.append(initial.copy())
        if frame.step > 2:
            return None
        pose = initial.copy()
        pose[0, 3] = .0006
        return pose, .9, .0001
    monkeypatch.setattr(grasp_pose, "_fit", fit)
    monkeypatch.setattr(grasp_pose, "_in_hand_pose", lambda *args: None)
    tracker = grasp_pose.GraspPoseTracker()
    first = observe(tracker, rt, 1)
    assert first is not None and first.step == 1
    assert first.surface.n == rt.grip_material.surface.n
    assert observe(tracker, rt, 2) is not None
    np.testing.assert_allclose(inputs[0], np.eye(4))
    assert inputs[1][0, 3] == .0006
    guard = tracker.conservative_local.copy()
    assert observe(tracker, rt, 3) is None
    np.testing.assert_array_equal(tracker.conservative_local, guard)
    rt.opening_active = True
    rt.grip_material = None
    assert observe(tracker, rt, 4) is None
    np.testing.assert_array_equal(tracker.conservative_local, guard)
    rt.opening_active = False
    rt.close_step = 4
    rt.grip_material = scene().grip_material
    assert observe(tracker, rt, 5) is None
    assert tracker.conservative_local is None
    np.testing.assert_allclose(inputs[-1], np.eye(4))


def test_contact_requires_fresh_material_and_rejects_visible_empty_finger(monkeypatch):
    rt = scene()
    monkeypatch.setattr(grasp_pose, "_fit", lambda *a, **kw: (np.eye(4), .92, .0001))
    tracker = grasp_pose.GraspPoseTracker()
    assert observe(tracker, rt, 1) is not None
    assert observe(tracker, rt, 2, occluded=True) is None
    assert observe(tracker, rt, 3, depth=.492) is None
    # There is still correctly coloured material at the left pad. Measured rays see through the right one.
    assert observe(tracker, rt, 4, missing_right=True) is None
    rt.secured_grip = None
    assert observe(tracker, rt, 5) is None
    rt.secured_grip = ((), .0073)
    rt.motion.gripper_command = "open"
    assert observe(tracker, rt, 6) is None
    tracker.reset()
    assert tracker.conservative_local is None


def test_mismatched_exposures_cannot_update_current_material(monkeypatch):
    rt = scene()
    def unexpected(*args, **kwargs):
        raise AssertionError("unequal exposure times must be rejected before registration")
    monkeypatch.setattr(grasp_pose, "_fit", unexpected)
    tracker = grasp_pose.GraspPoseTracker()
    assert tracker.observe(rt, view(HEAD_CAMERA, 1), view(WRIST_CAMERA, 2)) is None
    assert tracker.conservative_local is None


def test_discovery_pair_requires_consecutive_positive_grasp_exposures(monkeypatch):
    tracker, rt = grasp_pose.GraspPoseTracker(), scene()
    monkeypatch.setattr(grasp_pose, "_fit", lambda *a, **kw: (np.eye(4), .92, .0001))
    a, b, c = [view(HEAD_CAMERA, step) for step in (1, 2, 3)]
    aa = tracker.observe(rt, a, view(WRIST_CAMERA, 1))
    assert tracker.discovery_pair(a, b) is None
    bb = tracker.observe(rt, b, view(WRIST_CAMERA, 2))
    assert tracker.discovery_pair(a, b) == (aa, bb)
    assert tracker.observe(rt, c, view(WRIST_CAMERA, 3),) is not None
    assert tracker.discovery_pair(a, b) is None
    rt.opening_active = True
    assert tracker.observe(rt, c, view(WRIST_CAMERA, 3)) is None
    assert tracker.discovery_pair(b, c) is None


def test_close_registration_needs_settled_two_sided_contact_and_current_material(monkeypatch):
    rt = scene()
    rt.secured_grip = None
    rt.motion.gap_floor = .0073
    rt.motion.gaps = [.0073]*5
    rt.h.rb = SimpleNamespace(measured_opening=jaw_encoder(), steps=4)
    fit = np.eye(4)
    monkeypatch.setattr(grasp_pose, "_fit", lambda *a, **kw: (fit, .94, .0001))
    tracker = grasp_pose.GraspPoseTracker()
    head, wrist = (view(name, 4) for name in (HEAD_CAMERA, WRIST_CAMERA))
    assert tracker.confirm_close(rt, head, wrist) is not None
    assert tracker.confirm_close(rt, view(HEAD_CAMERA, 4, missing_right=True), wrist) is None
    assert tracker.confirm_close(rt, head, view(WRIST_CAMERA, 3)) is None
    rt.motion.gaps[0] += .002
    assert tracker.confirm_close(rt, head, wrist) is None
    rt.motion.gaps[0] -= .002
    rt.h.rb.steps = 5
    assert tracker.confirm_close(rt, head, wrist) is None


def test_secured_grasp_can_reacquire_from_synchronized_calibrated_frames(monkeypatch):
    rt = scene()
    rt.h.rb = SimpleNamespace(measured_opening=jaw_encoder(), steps=4)
    monkeypatch.setattr(grasp_pose, "_in_hand_pose", lambda *args: None)
    attempts = []

    def fit(frame, source, pigment, initial, **kw):
        attempts.append((frame.step, float(initial[0, 3])))
        if frame.step == 3:
            offset = np.eye(4)
            offset[0, 3] = .0006
            return offset, .94, .0001
        if abs(initial[0, 3]) < .0001:
            return np.eye(4), .92, .0001

    monkeypatch.setattr(grasp_pose, "_fit", fit)
    tracker = grasp_pose.GraspPoseTracker()
    assert observe(tracker, rt, 3) is not None
    head, wrist = (view(name, 4) for name in (HEAD_CAMERA, WRIST_CAMERA))
    head.meta["metric_center"] = wrist.meta["metric_center"] = True
    pose = tracker.observe(rt, head, wrist)
    assert pose is not None and pose.step == 4
    assert attempts[-2:] == [(4, .0006), (4, 0.)]
    tracker._offset[0, 3] = .0006
    rt.h.rb.steps = 6
    attempts.clear()
    assert observe(tracker, rt, 5) is None
    assert attempts == [(5, .0006)]
    rt.opening_active = True
    assert observe(tracker, rt, 6) is None
    assert tracker._offset[0, 3] == .0006


def test_rejected_registered_pose_does_not_shift_next_secured_seed(monkeypatch):
    rt = scene()
    tracker = grasp_pose.GraspPoseTracker()
    def fit(frame, source, pigment, initial, **kw):
        displacement = np.eye(4)
        if frame.step == 2:
            displacement[0, 3] = .025
        return displacement, .9, .0001
    monkeypatch.setattr(grasp_pose, "_fit", fit)
    assert observe(tracker, rt, 1) is not None
    prior = tracker._offset.copy()
    assert observe(tracker, rt, 2) is None
    np.testing.assert_array_equal(tracker._offset, prior)
