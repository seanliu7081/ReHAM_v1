from types import SimpleNamespace

import numpy as np

from reham.execution.visual_payload import held_surface_observation
from reham.perception.frames import Frame


def test_gripped_surface_needs_an_independent_visible_seed_and_connected_depth():
    # Use a real calibrated camera projection. Known load is on the left,
    # candidate on the right, surrounding background has a different depth.
    depth = np.full((64, 64), 1.2)
    mask = np.zeros(depth.shape, bool)
    mask[24:40, 16:49] = True
    depth[mask] = 1.
    K = np.array([[400.,0.,32.], [0.,400.,32.], [0.,0.,1.]])
    frame = Frame("head", np.zeros((64,64,3), np.uint8), depth, K, np.eye(4),
                  np.zeros_like(mask), 4, np.zeros(9))
    component, pixels = frame.backproject(mask)
    known = component[pixels[:, 1] < 24]
    patch = SimpleNamespace(points=component[pixels[:, 1] > 40])
    point = SimpleNamespace(predict=lambda rgb, xy: [(mask, .95)])
    rt = SimpleNamespace(grip_template=known, h=SimpleNamespace(table_z=.8),
                         tracker=SimpleNamespace(_point=point),
                         motion=SimpleNamespace(_pad_component=lambda *a, **kw: component))
    args = (rt, patch, [frame], np.eye(3), np.zeros(3), .01)
    assert held_surface_observation(*args)["supported_samples"] == len(patch.points)
    assert held_surface_observation(rt, patch, [frame, frame], np.eye(3), np.zeros(3), .01) is None
    frame.meta["edge_mask"] = mask.copy()
    assert held_surface_observation(*args) is None
    del frame.meta["edge_mask"]
    point.predict = lambda rgb, xy: [(np.ones_like(mask), .99)]
    assert held_surface_observation(*args) is None
    point.predict = lambda rgb, xy: [(mask, .95)]
    rt.grip_template = patch.points
    assert held_surface_observation(*args) is None
    rt.grip_template = known
    patch.points = patch.points + np.array([0.,0.,.012])
    assert held_surface_observation(*args) is None
