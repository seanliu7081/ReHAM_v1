"""The frame history preserves each acquisition's ray and rejection masks."""
from dataclasses import replace

import numpy as np
import pytest

from reham.execution.clock import RequestFrames
from reham.perception.evidence import association_view, center_sampled


@pytest.mark.parametrize("mode", ["native", "half_render", "native_edges", "box_average"])
def test_sensor_and_spooled_rays_have_the_same_validity(mode):
    if mode in ("native", "half_render"):
        from reham.robots.panda.sim_iface import Frame, HEAD_CAMERA
    else:
        from reham.robots.droid.droid_sim import Frame, HEAD_CAMERA, _downsample_rgbd_2x

    def exposure(step, size, average=False):
        h, w = size
        K = np.array([[w, 0., w/2], [0., w, h/2], [0., 0., 1.]])
        T = np.eye(4)
        T[1, 3] = .002 * step
        rgb = np.full((h, w, 3), [40, 60, 30], np.uint8)
        depth = np.full((h, w), .5, np.float32)
        # A foreground/background mix in a single block is explicitly censored.
        edge = np.zeros(depth.shape, bool)
        if average:
            depth[14, 22] = .6
            rgb, depth, K, edge = _downsample_rgbd_2x(rgb, depth, K)
        else:
            edge[7, 11] = True
        robot = np.zeros(depth.shape, bool)
        robot[3, 5] = True
        depth[9, 13] -= .001
        meta = {"edge_mask": edge, "native_shape": size, "metric_center": True, "downsample_2x": average}
        return Frame(HEAD_CAMERA, rgb, depth, K, T, robot, step, np.full(9, .1*step), meta=meta)

    first, last = [exposure(t, (34, 54)) for t in (1, 3)]
    middle = exposure(2, (17, 27) if mode == "half_render" else (34, 54), mode == "box_average")
    chain = RequestFrames(first)
    try:
        chain.append(middle)
        chain.latest = (last,)
        start, saved, end = list(chain.frames(HEAD_CAMERA))
        assert start is first and end is last
        assert saved.require_center_depth == middle.require_center_depth
        assert center_sampled(saved) == center_sampled(middle) == (mode != "box_average")
        for name in ("depth", "rgb", "q", "T_wc", "robot_mask", "K"):
            np.testing.assert_array_equal(getattr(saved, name), getattr(middle, name))
        np.testing.assert_array_equal(saved.meta["edge_mask"], middle.meta["edge_mask"])
        raw_points, raw_pixels = middle.backproject(~middle.robot_mask)
        points, pixels = saved.backproject(~saved.robot_mask)
        np.testing.assert_array_equal(raw_points, points)
        np.testing.assert_array_equal(raw_pixels, pixels)
        uv, _ = saved.project(points)
        np.testing.assert_allclose(uv, pixels[:, ::-1] + .5, atol=1.e-10)
        for frame in (saved, middle):
            association = association_view(frame)
            assert association.robot_mask[3, 5] and association.robot_mask[7, 11]
            assert bool(association.robot_mask[9, 13]) == (mode == "box_average")
            assert not frame.robot_mask[9, 13]
            assert not center_sampled(replace(frame, meta={**frame.meta, "native_shape": (80, 80)}))
        # A caller modifying one decoded frame cannot grant access on the next pass.
        saved.meta["edge_mask"][7, 11] = False
        saved.robot_mask[3, 5] = False
        again = list(chain.frames(HEAD_CAMERA))[1]
        assert again.meta["edge_mask"][7, 11] and again.robot_mask[3, 5]
    finally:
        chain.close()
