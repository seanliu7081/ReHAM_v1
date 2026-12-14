"""Map ownership regressions exercised through both fusion and physical attachment entry points."""
from collections import deque
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.robots.panda.harness import Harness
from reham.world.scene import FREE, OCC, UNKNOWN, NearField, SceneMap
from .material_rig import PandaRuntime
from reham.robots.panda.sim_iface import Frame, HEAD_CAMERA, WRIST_CAMERA
from reham.robots.panda.servo import PandaServo


def map_frame(step, depth=None, masked=False, name=HEAD_CAMERA):
    d = np.full((20, 20), np.nan if depth is None else depth, float)
    return Frame(name, np.zeros((*d.shape, 3), np.uint8), d,
                 np.array([[20., 0, 10], [0, 20., 10], [0, 0, 1.]]), np.eye(4),
                 np.full(d.shape, masked), step, np.zeros(9))


def map_harness():
    h = Harness.__new__(Harness)
    h.scene = SceneMap([-.12, -.12, 0.], [.12, .12, .39], .01, table_z=0.)
    h.scene.state.fill(FREE)
    h.rb = NS(steps=3, q=lambda: np.zeros(9), eef_pose=lambda: (np.eye(3), np.array([0., 0., .23])),
              finger_opening=lambda: .012)
    h.held, h.objects, h.id_map, h.swept = None, {}, {}, []
    h.rm = NS(points=NS(local=[]), site_pose=lambda q: (np.eye(3)[None], np.array([[0., 0., .23]])))
    h.rm.full_q = lambda q, *args: q
    h.rm.fk = lambda q: ([], [])
    h.checker = NS(attached=None, world_points=lambda *a, **kw: (np.empty((1, 0, 3)), None))
    h.gripper_geom = {"pad_z": [0., .05], "pad_inner_open": .04}
    h._link_tri, h.table_z = [], 0.
    h.log = h._rec = lambda *a, **kw: None
    motion = PandaServo.__new__(PandaServo)
    motion.h, motion.rb, motion.frames = h, h.rb, ()
    return h, motion


def fuse_at(motion, step, depth=None, masked=False):
    motion.h.rb.steps = step
    motion.observe(map_frame(step, depth, masked), map_frame(step, depth, masked, WRIST_CAMERA))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_vacated_fusion_and_next_exposures(device, record_property):
    if device == "cuda":
        import torch
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        from reham.world.gpu_near import GPUNearField
        gpu = GPUNearField("cuda")
    h, motion = map_harness()
    sc = h.scene
    targets = np.array([[.005, .005, .155], [.005, .005, .355]])
    # Robot-zone covers only the low cell. The upper cell is subject to free_above.
    sc.robot_zone = (.005, .005, .012, .14, .175)
    fuse_at(motion, 1)
    sc.add_surface(targets)
    h.free_mem.fill(True)
    h._vacated = [(1, p - .004, p + .004, 2, p[None]) for p in targets]
    if not hasattr(sc, "vacated_unknown"):
        h._vacated = [record[:3] for record in h._vacated]  # identical origin boxes in the P0 representation
    cells = tuple(sc.index(targets).T)
    neighbor = tuple(sc.index(targets + [.01, 0, 0]).T)
    near = NearField(lambda: sc, {})
    for step, depth, mask in [(3, None, False), (4, .08, True)]:
        fuse_at(motion, step, depth, mask)
        dist = gpu.query(near, targets) if device == "cuda" else near.distance(targets)
        record_property(f"{device}_step{step}_m", dist.tolist())
        np.testing.assert_array_equal(dist, [0., 0.])
        assert (sc.state[cells] == UNKNOWN).all() and sc.vacated_unknown[cells].all()
        assert not sc.skin[cells].any() and not h.free_mem[cells].any()
        assert h.free_mem[neighbor].all()
    fuse_at(motion, 5, .70, False)
    assert (sc.state[cells] == FREE).all() and not sc.vacated_unknown[cells].any()
    dist = gpu.query(near, targets) if device == "cuda" else near.distance(targets)
    np.testing.assert_allclose(dist, [.08, .08])


def test_delayed_attach_and_new_occupied_points_survive_two_updates():
    h, motion = map_harness()
    sc = h.scene
    sample = np.array([[.005, .005, .155], [.008, .005, .155], [.005, .008, .155]])
    h.rb.steps = 2
    motion.gaps, motion.gap_floor = deque(), None
    motion._accept_gripper("close", "object", (np.eye(3), np.array([0., 0., .15])))
    # Another observed surface arrives in the grasp box BEFORE delayed recognition after lift.
    fuse_at(motion, 4)
    sc.add_surface(sample[:1])
    motion.gaps.extend([.012]*5)
    motion._object_points = lambda *a, **kw: sample + [0., 0., .08]
    h.rb.steps = 7
    assert motion._attach("object")
    near = NearField(lambda: sc, {})
    for n, point in enumerate([sample[0], sample[2]], 8):
        # A later touch / RGB-D witness can share a cell with an old surface.
        if n > 8:
            sc.add_surface(point[None])
        h._clear_vacated()
        sc.finalize()
        assert sc.state[tuple(sc.index(point))] == OCC
        assert np.min(np.linalg.norm(sc.cloud - point, axis=1)) < 1e-8
        assert near.distance(point[None])[0] <= 0.

    assert h._vacated[0][3] == 2


def test_reham_scrub_delayed_motion_keeps_wall_history_and_same_voxel():
    h, motion = map_harness()
    sc = h.scene
    # Two witnesses in one 10 mm voxel. A pre-existing independent wall is 8 mm from the moving surface.
    old = np.array([[.001, .005, .155]])
    wall = old + [.008, 0, 0]
    moved = old + [0, .04, 0]
    finger_wall = moved + [.012, 0, 0]
    current_wall = moved + [.008, 0, 0]
    walls = np.vstack([wall, current_wall, finger_wall])
    def depth_exposure(step, points):
        # One pixel spans 4 mm at this depth; each named witness is a pixel centre.
        fr = map_frame(step)
        fr.K = np.array([[38.75, 0., 10.25], [0., 38.75, 7.25], [0., 0., 1.]])
        uv, z = fr.project(points)
        u, v = np.floor(uv).astype(int).T
        fr.depth[v,u] = z
        sc.integrate(fr)
    depth_exposure(1, walls)
    depth_exposure(3, old)
    depth_exposure(9, old)
    depth_exposure(10, np.vstack([moved, walls]))
    # The track was established at step 3, remained fixed through 9, then departed at 10.
    a = NS(anchor_id="a", state="R3_POSITION", ever_moved=True, _reference=old, points=moved,
           pre_motion_pts=old, object_arrival_step=3, object_depart_step=9, _capture=map_frame(3))
    h.dyna_parts = {"cert4d"}
    runtime = PandaRuntime(h)
    runtime.h, runtime.motion = h, motion
    runtime.tracker = NS(anchors={"a": a})
    runtime.hand_driven_id = None
    h.rb.steps = 10
    assert not runtime.opened_unconfirmed
    runtime.payload_local = moved.copy()
    runtime.payload_points = lambda: moved
    h.rm.points_world = lambda *a, **kw: (moved,)
    motion.gripper_command = "close"
    runtime._scrub_dynamic_from_static_map()
    for pt in walls:
        i = np.linalg.norm(sc.cloud - pt, axis=1).argmin()
        np.testing.assert_allclose(sc.cloud[i], pt)
        assert (sc.cloud_first_step[i], sc.cloud_last_step[i]) == (1, 10)
        assert sc.state[tuple(sc.index(pt))] == OCC
    assert np.linalg.norm(sc.cloud - old, axis=1).min() > .005
    assert np.linalg.norm(sc.cloud - moved, axis=1).min() > .005


def test_motion_departure_retains_pre_motion_observations_through_latest_static_frame():
    from reham.world.tracker import AnchorTracker
    from .test_reham_dyna_tracker import ColorClick, frame
    tracker = AnchorTracker(None, point_masks=ColorClick())
    a = tracker.bind("moving", (25, 60), [frame(1, 20), frame(4, 20), frame(9, 20)])
    assert not a.ever_moved
    a = tracker.update("moving", frame(12, 70))
    assert a.ever_moved and a.object_arrival_step == 1 and a.object_depart_step == 9
    assert len(a.pre_motion_pts) >= 8
    assert a.pre_motion_pts[:, 0].mean() < a.points[:, 0].mean() - .10

from .p2_spatial_cases import *
from .p1_recert_cases import *
