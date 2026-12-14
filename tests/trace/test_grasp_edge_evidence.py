"""A second observed contour ray can resolve a conflict, never own a cell by itself."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from reham.execution.grip import GraspMaterial, companion_returns
from reham.execution.payload import PayloadReleaseMachine
from reham.perception.frames import Frame
from reham.world.scene import NearField, OCC, SceneMap


def _view(name, step, shift):
    K = np.array([[200., 0., 11.5], [0., 200., 11.5], [0., 0., 1.]])
    T = np.eye(4)
    T[0, 3] = .002 * shift
    rgb = np.zeros((24, 24, 3), np.uint8)
    rgb[:] = [20, 120, 165]
    depth = np.full((24, 24), .55)
    inside = np.s_[6:13, 6-shift:13-shift]
    rgb[inside] = [175, 113, 30]
    depth[inside] = .4
    return Frame(name, rgb, depth, K, T, np.zeros_like(depth, bool), step, np.zeros(9),
                 {"metric_center": True}, dt_s=.05)


def _material(defect=None):
    source, mate, tracked = _view("source", 2, 0), _view("side", 2, 5), _view("side", 4, 5)
    mask = source.depth == .4
    mask[12, 12] = False
    later = tracked.depth == .4
    point = np.array([.002, .002, .4])
    if defect == "same_exposure":
        tracked.step = source.step
    if defect == "same_camera":
        tracked.name = source.name
    if defect == "same_camera_center":
        tracked.T_wc[:] = source.T_wc
        tracked.K[0, 2] -= 5
    if defect == "wrong_depth":
        tracked.depth[12, 7] += .0021
    if defect == "wrong_color":
        tracked.rgb[12, 7] = [30, 180, 60]
    if defect == "untracked":
        later[12, 7] = False
    if defect == "not_centered":
        source.meta["metric_center"] = False
    if defect == "downsampled":
        tracked.meta["downsample_2x"] = True
    if defect in ("edge_mask", "dynamic_mask", "held_mask"):
        source.meta[defect] = np.zeros_like(mask)
        source.meta[defect][12, 12] = True
    if defect == "occluded":
        tracked.robot_mask[12, 7] = True
    if defect == "flat":
        source.depth.fill(.4)
    if defect == "no_contrast":
        source.rgb[:] = source.rgb[12, 12]
    if defect == "one_ray":
        source.depth[14, 12] = source.depth[12, 14] = np.nan
    if defect == "isolated":
        source.depth[12, 12] -= .003
        tracked.depth[12, 7] -= .003
    if defect == "one_axis":
        mask[10:12, 10:13] = False
    if defect == "no_companion":
        mate.robot_mask[:] = True
    if defect == "remote_companion":
        mate.robot_mask[10:, :] = True
    companion = companion_returns(source, mask, [source, mate], .05)
    pts, rc = source.backproject(mask)
    track = SimpleNamespace(_capture=source, capture_mask=mask, _frame=tracked, mask=later,
                            companion_samples=companion, _reference=pts, _colors=source.rgb[tuple(rc.T)]/255.,
                            points=pts, measured_transform=np.eye(4), _poses={2: np.eye(4)},
                            settled_map_step=3 if defect == "later_stop" else None)
    material = GraspMaterial([track])
    assert not mask[12, 12]
    return point, material


@pytest.mark.parametrize("defect", [
    None, "same_exposure", "same_camera", "same_camera_center", "wrong_depth", "wrong_color", "untracked",
    "not_centered", "downsampled", "edge_mask", "dynamic_mask", "held_mask", "occluded", "flat", "no_contrast",
    "one_ray", "isolated", "one_axis", "no_companion", "remote_companion", "later_stop",
])
def test_outline_needs_direct_independent_measurements(defect):
    point, material = _material(defect)
    present = any(step == 2 and tree.query(point)[0] < 1.e-6 for step, tree in material.reobserved_edges)
    assert present == (defect is None)
    if defect is None:
        # This latest measured ray is already a direct acquisition in the later
        # view. The outline procedure must not add geometry to the tracked load.
        assert material.original_surface.query(point)[0] < 1.e-6
        assert material.geometry.query(point)[0] > .001


@pytest.mark.parametrize("order", ["direct_first", "companion_first"])
@pytest.mark.parametrize("defect", [None, "wrong_step", "different_point", "unowned", "labelled", "newer", "third"])
def test_only_the_same_measured_load_can_resolve_a_simultaneous_conflict(order, defect):
    scene = SceneMap(np.zeros(3), np.full(3, .1))
    direct = np.array([.0151, .0152, .0451])
    edge = direct + [.0027, 0., 0.]
    points = [direct, edge] if order == "direct_first" else [edge, direct]
    for point in points:
        scene.add_surface([point], step=2)
    if defect == "third":
        scene.add_surface([direct + [.0015, 0., 0.]], step=2)
    if defect == "newer":
        scene.add_surface([edge], step=3)
    cell = tuple(scene.index(edge))
    if defect == "labelled":
        scene.label[cell] = 8
    release = PayloadReleaseMachine()
    release.measured_load = object()
    reference = direct if defect != "unowned" else direct + [.008, 0., 0.]
    release.grasp_surface = 4, cKDTree([reference])
    measured = edge if defect != "different_point" else edge - [.00001, 0., 0.]
    release.grasp_edges = ((1 if defect == "wrong_step" else 2, cKDTree([measured])),)
    near = NearField(lambda: scene, {})
    initial = near.distance([edge], unknown=False, grasp_surface=release.grasp_surface)[0]
    assert initial < .001
    options = release.self_surfaces(release.measured_load)
    value = near.distance([edge], unknown=False, **options)[0]
    assert value == pytest.approx(.08 if defect is None else initial)
    assert near.distance([edge], unknown=False, grasp_surface=release.grasp_surface)[0] == pytest.approx(initial)
    assert release.self_surfaces(object()) == {}
    assert scene.state[cell] == OCC
    release.reset()
    assert not release.grasp_edges and not release.self_surfaces(None)
