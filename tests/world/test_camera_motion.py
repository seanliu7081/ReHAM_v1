"""Known camera extrinsics and physical exposure times are independent of labels and rate."""
from dataclasses import replace

import numpy as np
import pytest

from reham.perception.frames import Frame
from reham.perception.residual import motion_residual
from reham.world.tracker import AnchorTracker


class ExactColor:
    def predict(self, rgb, uv):
        return [(np.all(rgb == rgb[uv[1], uv[0]], axis=2), 1.)]


def sample(index, *, camera_x=0., object_x=0., hz=20, view="eye"):
    # Vertical visible plane, 4 mm per pixel at 0.8 m. Moving the camera
    # right causes all static foreground pixels to move left on the raster.
    u = 44 + round((object_x - camera_x) / .004)
    rgb = np.full((128, 128, 3), 25, np.uint8)
    z = np.full(rgb.shape[:2], 1.1)
    rgb[48:76, u:u+18] = [180, 63, 24]
    z[48:76, u:u+18] = .8
    T = np.eye(4)
    T[0, 3] = camera_x
    K = np.array([[200., 0., 64.], [0., 200., 64.], [0., 0., 1.]])
    return Frame(view, rgb, z, K, T, np.zeros(z.shape, bool), index, np.zeros(9), dt_s=1 / hz)


@pytest.mark.parametrize("hz", [15, 20])
def test_wrist_motion_and_exposure_time_do_not_seed_spurious_objects(hz):
    tracker = AnchorTracker(None, point_masks=ExactColor())
    before = sample(0, hz=hz)
    after = sample(hz // 5, camera_x=.024, hz=hz)
    assert not motion_residual(before, after).any()
    assert not tracker.discover(before, after)
    # The frames look identical when material and camera move together.
    after = sample(hz // 5, camera_x=.016, object_x=.016, hz=hz)
    np.testing.assert_array_equal(after.rgb, before.rgb)
    assert motion_residual(before, after).sum() == 4 * 28
    found, = tracker.discover(before, after)
    assert found.linear_velocity[0] == pytest.approx(.08, abs=.006)


@pytest.mark.parametrize("key", ["edge_mask", "held_mask", "robot_mask", "invalid_depth"])
def test_no_motion_evidence_from_occluded_or_unknown_rays(key):
    a = sample(0)
    b = sample(4, camera_x=.016, object_x=.016)
    if key == "robot_mask":
        a.robot_mask[:, 62:67] = True
    elif key == "invalid_depth":
        a.depth[:, 62:67] = np.nan
    else:
        a.meta[key] = np.zeros_like(a.robot_mask)
        a.meta[key][:, 62:67] = True
    assert not motion_residual(a, b).any()
    assert not AnchorTracker(None, point_masks=ExactColor()).discover(a, b)


def test_synchronous_cameras_are_not_temporal_motion_evidence():
    a, b = sample(0), sample(4, object_x=.024)
    assert not motion_residual(a, replace(b, t_phys_s=0.)).any()
    with pytest.raises(ValueError, match="one calibrated view"):
        motion_residual(a, replace(b, name="wrong"))
