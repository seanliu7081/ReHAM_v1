"""A shared 3 mm sample bin cannot transfer ownership between observed surfaces."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from reham.execution.material import MaterialRuntime
from reham.world.scene import FREE, OCC, UNKNOWN, NearField, SceneMap
from reham.world.tracker import SE3_POSE, TrackedAnchor


def point(x_mm):
    return np.array([[x_mm, 15.2, 45.1]]) / 1000.


def fused_scene(last_mm=17.8, *, first_step=1):
    scene = SceneMap(np.zeros(3), np.full(3, .1), res=.01)
    scene.add_surface(point(15.1), step=first_step)
    scene.add_surface(point(last_mm), step=2)
    scene.observation_step = 2
    cell = tuple(scene.index(point(15.1))[0])
    assert scene.state[cell] == OCC
    if first_step < 2:
        np.testing.assert_array_equal(scene.cloud, point(15.1))
        np.testing.assert_array_equal(scene.cloud_last_xyz, point(last_mm))
        np.testing.assert_array_equal(scene.cloud_first_step, [first_step])
        np.testing.assert_array_equal(scene.cloud_last_step, [2])
    return scene, cell


@pytest.mark.parametrize("keep_unknown", [False, True])
@pytest.mark.parametrize("first_step,last_mm,measured_mm,owned", [
    # 3.9 mm from the representative but 6.6 mm from the latest return.
    (1, 17.8, 11.2, False),
    # Matching the new measurement exactly cannot refresh a 2.7 mm old neighbour.
    (1, 17.8, 17.8, False),
    # Both observations are within 0.1 mm of the acquired surface.
    (1, 15.3, 15.2, True),
    # Two views of the same exposure still need evidence for both returns.
    (2, 17.8, 11.2, False),
])
def test_clear_box_needs_ownership_of_fused_returns(first_step, last_mm, measured_mm, owned, keep_unknown):
    scene, cell = fused_scene(last_mm, first_step=first_step)
    cleared = scene.clear_box(np.eye(3), np.zeros(3), np.zeros(3), np.full(3, .1), 0.,
                              point(measured_mm), max_step=2, keep_unknown=keep_unknown)
    if keep_unknown:
        assert cleared[cell] == owned
        assert scene.vacated_unknown[cell] == owned
        assert scene.state[cell] == (UNKNOWN if owned else OCC)
    else:
        assert cleared == int(owned)
        assert scene.state[cell] == (FREE if owned else OCC)
    assert (len(scene.cloud) == 0) == owned


@pytest.mark.parametrize("surface,cutoff", [("grasp_surface", 2), ("opening_surface", 1)])
@pytest.mark.parametrize("last_mm,owned", [(17.8, False), (15.3, True)])
def test_near_field_only_excludes_the_owned_return(surface, cutoff, last_mm, owned):
    scene, cell = fused_scene(last_mm)
    near = NearField(lambda: scene, {})
    query = point(last_mm)
    ordinary = near.distance(query, unknown=False)[0]
    assert ordinary < .001
    # Exercise both selective branches of NearField._structs via the CPU query.
    options = {surface: (cutoff, cKDTree(point(15.1)))}
    distance = near.distance(query, unknown=False, **options)[0]
    assert distance == pytest.approx(.08 if owned else ordinary)
    assert near.distance(query, unknown=False)[0] == pytest.approx(ordinary)
    assert scene.state[cell] == OCC
    np.testing.assert_array_equal(scene.cloud, point(15.1))
    np.testing.assert_array_equal(scene.cloud_last_xyz, query)


@pytest.mark.parametrize("current", [False, True], ids=["pre_motion", "two_current_views"])
@pytest.mark.parametrize("body_mm,owned", [(10.2, False), (16., True)])
def test_dynamic_scrub_requires_the_same_body_to_cover_both_returns(current, body_mm, owned):
    # At x=10.2 mm the 5 mm ownership radius covers only the first point.
    scene, cell = fused_scene(first_step=2 if current else 1)
    hand = SimpleNamespace(scene=scene, rb=SimpleNamespace(steps=2), checker=None)
    cameras = ("head", "wrist")
    runtime = MaterialRuntime(hand, dt_s=.05, views=cameras, camera_pair=cameras)
    anchor = TrackedAnchor("moving", state=SE3_POSE, ever_moved=True,
                           points=point(body_mm if current else 60.))
    if not current:
        anchor.pre_motion_pts = point(body_mm)
        anchor.object_arrival_step, anchor.object_depart_step = 1, 2
    runtime.tracker = SimpleNamespace(anchors={anchor.anchor_id: anchor})
    runtime._scrub_dynamic_from_static_map()
    assert scene.state[cell] == (UNKNOWN if owned else OCC)
    assert scene.vacated_unknown[cell] == owned
    assert (len(scene.cloud) == 0) == owned
