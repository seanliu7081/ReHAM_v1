"""A newly revealed surface stays collidable even when both views identify it as a load."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.execution.lift import co_moving_surface
from reham.execution.material import MaterialRuntime


def surfaces(travel=.01, separation=.003, object_travel=None):
    # The grasp source is a visible horizontal rim. The side wall emerges during lift.
    step = 7
    y, x = np.mgrid[-.012:.013:.002, -.018:.018:.002].reshape(2, -1)
    top = np.column_stack((x, y, np.full_like(y, .016 + travel)))
    z, y = np.mgrid[-.050:.016:.002, -.012:.013:.002].reshape(2, -1)
    side = np.column_stack((np.full_like(y, x.max() + separation), y, z + travel))
    def track(name, points, dz):
        T = np.eye(4)
        T[2, 3] = dz
        return NS(anchor_id=name, state="R3_POSITION", _poses={3: np.eye(4), step: T}, points=points,
                  _frame=NS(step=step), _capture=NS(step=3, q=np.zeros(9)))
    poses = np.stack([np.eye(3)] * 2), np.array([[0., 0., 0.], [0., 0., travel]])
    return track("rim", top, travel), track("patch", side, travel if object_travel is None else object_travel), poses


@pytest.mark.parametrize("options,reason", [
    (dict(travel=.001), "insufficient_lift"),
    (dict(object_travel=0.), "patch_slip"),
    (dict(object_travel=.018), "patch_slip"),
    (dict(separation=.012), "disjoint"),
])
def test_no_transfer_from_proximity_or_camera_motion(options, reason):
    a, b, poses = surfaces(**options)
    points, why, _ = co_moving_surface(a, b, poses, 3, 7, .058)
    assert why == reason and points is None


@pytest.mark.parametrize("invalidate", ["missing", "released", "untracked", "slip"])
def test_requires_matching_synchronized_material_in_both_exposures(invalidate):
    a, b, poses = surfaces()
    if invalidate == "missing":
        del a._poses[3]
    elif invalidate == "released":
        b.independent_release = True
    elif invalidate == "untracked":
        b.state = "UNTRACKED"
    else:
        a._poses[7] = np.eye(4)
    assert co_moving_surface(a, b, poses, 3, 7, .058)[0] is None


def test_verified_surface_enlarges_gripper_collision_volume_until_detachment():
    a, b, poses = surfaces()
    rb = NS(steps=7, finger_opening=lambda: .058, eef_pose=lambda: (poses[0][-1], poses[1][-1]))
    rm = NS(site_pose=lambda _: poses)
    checker = NS(attached=None)
    h = NS(rb=rb, rm=rm, checker=checker, log=lambda *args, **kw: None)
    world = MaterialRuntime(h, dt_s=.05, views=("a", "b"), camera_pair=("a", "b"))
    world.tracker = NS(anchors={"rim": a})
    world.hand_driven_id, world.close_step = "rim", 2
    world.grip_template = a.points - poses[1][-1]
    world.motion = NS(gripper_command="close", gap_floor=.058, holds_object=lambda: True)
    assert world._capture_lift_surface(b, NS(step=7, q=np.zeros(9)))
    assert world.payload_points()[:, 2].min() < -.035
    assert world.optical_payload[:, 2].min() < -.045
    world.motion.gripper_command = "open"
    assert not world._capture_lift_surface(b, NS(step=7, q=np.zeros(9)))
