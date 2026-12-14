"""Mixed depth pixels can still bound free space in front of them."""
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.execution.observation import LoadObservation
from reham.perception.frames import Frame
from reham.world.scene import FREE, UNKNOWN, SceneMap
from reham.world.tracker import _contradicts_depth


POINT = np.array([[.015, .005, .185]])


def frame(depth, edge):
    K = np.array([[65., 0., 16.], [0., 65., 16.], [0., 0., 1.]])
    rgb = np.zeros((32, 32, 3), np.uint8)
    view = Frame("outside", rgb, np.full((32, 32), depth), K, np.eye(4),
                 np.zeros((32, 32), bool), 6, np.zeros(9))
    if edge is not None:
        u, v = view.project(POINT)[0][0].astype(int)
        view.meta["edge_mask"] = np.zeros_like(view.robot_mask)
        view.meta["edge_mask"][v, u + edge] = True
    return view


def previous():
    scene = SceneMap([-.08, -.08, .1], [.08, .08, .32], res=.01)
    scene.add_surface(POINT, step=6)
    scene.observation_step = 6
    scene.merge_cloud()
    return scene


@pytest.mark.parametrize("edge", [None, -1, 0, 1])
@pytest.mark.parametrize("confirm", [False, True])
def test_withdrawn_cell_and_tracker_require_direct_depth(edge, confirm):
    scene = previous()
    cell = tuple(scene.index(POINT[0]))
    scene.withdraw_surface(np.array([True]))
    assert scene.state[cell] == UNKNOWN and scene.vacated_unknown[cell]
    view = frame(.28, edge)
    scene.integrate(view, confirm_free_rays=confirm)
    scene.finalize()
    allowed = edge is None or (not confirm and edge != 0)
    assert scene.state[cell] == (FREE if allowed else UNKNOWN)
    assert scene.vacated_unknown[cell] == (not allowed)
    assert _contradicts_depth(view, POINT).item() == (edge is None)


def test_new_unknown_cells_can_still_use_conservative_front_range():
    scene = SceneMap([-.08, -.08, .1], [.08, .08, .32], res=.01)
    cell = tuple(scene.index(POINT[0]))
    scene.integrate(frame(.28, 0))
    assert scene.state[cell] == FREE


@pytest.mark.parametrize("edge", [None, 0])
def test_only_direct_returns_complete_downsampled_acquisition(edge):
    scene = previous()
    motion = NS(h=NS(scene=scene))
    seen = POINT + [0., .002, 0.]
    view = frame(.185, edge)
    got = LoadObservation._acquisition_samples(motion, seen, [view])
    target = np.vstack([seen, POINT]) if edge is None else seen
    np.testing.assert_equal(got, target)
    # Another calibrated view can supply the missing evidence, in either order.
    peer = replace(frame(.185, None), name="peer")
    peer.T_wc[0, 3] += .01
    for frames in ([view, peer], [peer, view]):
        got = LoadObservation._acquisition_samples(motion, seen, frames)
        np.testing.assert_equal(got, np.vstack([seen, POINT]))


def test_local_refresh_also_requires_newer_unambiguous_rays():
    from reham.execution.held import HeldObjectPolicy
    scene = previous()
    for view in (frame(.28, None), replace(frame(.28, 1), step=7)):
        scene.clear_disproved_near([view], POINT, .020)
        np.testing.assert_equal(scene.cloud, POINT)
    release = NS(frames=[view])
    disproved = HeldObjectPolicy._disproved_held_surface(
        release, NS(model_site=POINT), np.eye(3), np.zeros(3))
    assert not disproved.any()
    scene.clear_disproved_near([replace(frame(.28, None), step=8)], POINT, .020)
    assert not len(scene.cloud)


def test_duplicate_or_reordered_peer_cannot_erase_a_synchronous_measured_obstacle():
    from itertools import permutations
    from reham.perception.frames import FrameSet
    from reham.world.scene import OCC

    a, b, c = frame(.185, None), frame(.28, None), frame(.28, None)
    a.name, b.name, c.name = "front", "wrist", "side"
    b.T_wc[0, 3], c.T_wc[0, 3] = .004, -.004
    cell = tuple(previous().index(POINT[0]))
    expected = None
    for views in permutations([a, b, c]):
        physical = FrameSet([v.name for v in views], views, dt_s=.05)
        scene = SceneMap([-.08, -.08, .1], [.08, .08, .32], res=.01)
        for view in physical.values():
            scene.integrate(view)
        scene.integrate(views[1])  # a duplicate exposure is not evidence of disappearance
        scene.finalize()
        close = scene.cloud[scene.cloud[:, 2] < .20]
        assert len(close) and scene.state[cell] == OCC
        assert np.all(scene.cloud_last_step == 6)
        if expected is None:
            expected = scene.state.copy(), close.copy()
        else:
            np.testing.assert_equal(scene.state, expected[0])
            np.testing.assert_allclose(close, expected[1])
        scene.integrate(replace(b, step=5))
        scene.finalize()
        assert scene.state[cell] == OCC
        scene.integrate(replace(b, step=7))
        scene.finalize()
        assert scene.state[cell] == FREE


def test_stereo_excludes_mixed_center_and_neighbor_rays():
    from reham.world.stereo import _correspondences
    from reham.world.tracker import _chroma

    view = frame(.185, None)
    view.rgb[:] = [77, 88, 96]
    world, rc = view.backproject()
    color = _chroma(view.rgb[tuple(rc.T)] / 255.)
    ids, *_ = _correspondences(view, world, color)
    assert len(ids) > 100
    edge = np.zeros_like(view.robot_mask)
    view.meta["edge_mask"] = edge
    edge[16, 16] = True
    ids, *_ = _correspondences(view, world, color)
    assert (abs(rc[ids] - [16, 16]).sum(1) > 1).all()
    edge[:] = True
    assert _correspondences(view, world, color) is None
