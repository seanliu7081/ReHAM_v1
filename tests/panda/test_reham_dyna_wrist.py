"""Calibrated wrist phase, occlusion fallback, and bounded preguard command composition."""

from types import SimpleNamespace
import numpy as np
from reham.robots.panda.sim_iface import Frame, WRIST_CAMERA
from reham.world.tracker import TrackedAnchor, SE3_POSE
from .wrist_phase import wrist_phase, corrected_lead


def observed_patch():
    w, h = 160, 128
    z = 0.35
    f = 210.0
    v, u = np.indices((h, w))
    lag = 0.075
    speed = 0.065
    x = (u + 0.5 - w / 2) * z / f
    y = (v + 0.5 - h / 2) * z / f

    def texture(x, y):
        return np.stack(
            [
                0.5 + 0.45 * np.sin(280 * x),
                0.5 + 0.4 * np.cos(230 * y + 130 * x),
                0.5 + 0.4 * np.sin(120 * y - 180 * x),
            ],
            axis=-1,
        )

    actual_x = x - speed * lag
    visible = (abs(actual_x) < 0.037) & (abs(y) < 0.030)
    depth = np.where(visible, z, 0.60).astype(np.float32)
    rgb = (np.where(visible[..., None], texture(actual_x, y), 0.01) * 255).astype(np.uint8)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    frame = Frame(WRIST_CAMERA, rgb, depth, K, np.eye(4), np.zeros((h, w), bool), 0, np.zeros(9))
    template = (abs(x) < 0.034) & (abs(y) < 0.027)
    pts = np.column_stack([x[template], y[template], np.full(template.sum(), z)])
    anchor = TrackedAnchor(
        "patch", state=SE3_POSE, center=np.array([0.0, 0.0, z]), linear_velocity=np.array([speed, 0.0, 0.0])
    )
    anchor._reference = pts
    anchor._colors = texture(pts[:, 0], pts[:, 1])
    return frame, anchor


def test_wrist_uses_calibrated_rgbd_for_temporal_offset_and_falls_back_when_occluded():
    fr, a = observed_patch()
    lag, info = wrist_phase(a, fr, 0.0)
    assert info["status"] == "corrected" and abs(lag - 0.075) <= 0.025
    fr.robot_mask[:] = True
    assert wrist_phase(a, fr, 0.0)[0] == 0
    fr.robot_mask[:] = False
    fr.depth[:] = 0.1
    assert wrist_phase(a, fr, 0.0)[0] == 0


def test_command_receives_at_most_three_mm_and_reuses_one_wrist_sample_across_ticks():
    fr, a = observed_patch()
    calls = []
    h = SimpleNamespace(capture=lambda *_: calls.append(1) or fr, log=lambda *_a, **_k: None)
    r = SimpleNamespace(steps=0, eef_pose=lambda: (np.eye(3), np.array([0.0, 0.0, 0.35])))
    m = SimpleNamespace(h=h, rb=r)
    rt = SimpleNamespace(now=0.0)
    s = SimpleNamespace(motion=m, runtime=rt)
    future = corrected_lead(s, a, np.eye(4))
    assert 0 < future[0, 3] <= 0.003 + 1e-9
    r.steps = 1
    np.testing.assert_allclose(corrected_lead(s, a, np.eye(4)), future)
    assert calls == [1]


def test_real_native_predictor_and_both_guards_receive_the_wrist_adjusted_command(monkeypatch):
    import pytest
    from .test_reham_dyna_contact import servo

    from reham.execution.contact import MovingFrameSegment

    # Inject the archived wrist ablation at its original composition
    # boundary. The production controller never receives a feature flag.
    tick = MovingFrameSegment._tick_frame
    def adjusted(segment):
        delta, future = tick(segment)
        return delta, corrected_lead(segment, segment.frame, future)
    monkeypatch.setattr(MovingFrameSegment, "_tick_frame", adjusted)
    m, checked = servo()
    m._wrist_servo_sample = ("tray", 0, 0.05)
    ok, reason, _ = m._contact(dict(skill="wait", max_steps=1), *m.rb.eef_pose(), "tray")
    assert ok and reason == "wait_elapsed"
    z, norm = m.rb.commands[0]
    expected = 0.06 * (m.h.cm.kd / m.h.cm.kp + 0.025) + 0.003
    assert norm == pytest.approx(expected)
    assert checked[0][0][0] == pytest.approx(z + expected)
    assert checked[0][1:] == (0.05, "tray") and len(checked) == 2
