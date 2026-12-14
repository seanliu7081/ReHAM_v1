"""A short-lived face needs two independent observations before map fusion."""
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.spatial import cKDTree

from reham.execution.material import MaterialRuntime
from reham.execution.motion import Attached
from reham.perception.frames import Frame
from reham.world.tracker import _chroma


def rig(dt=.05):
    site, origin = np.array([0., 0., .475]), np.array([0., 0., .41])
    rotation, q = np.eye(3), np.zeros(9)
    center = np.mgrid[-3:4, -6:7].reshape(2, -1).T * .001
    local = np.column_stack((center, np.zeros(len(center))))
    colors = _chroma(np.tile([45., 22., 10.], (len(local), 1)) / 255.)
    rb = NS(steps=1, measured_opening=lambda q: .023, eef_pose=lambda: (rotation, site), q=lambda: q)
    h = NS(checker=NS(attached=Attached(1, local, 0., local)), rb=rb, held=1, held_width=.023,
           rm=NS(site_pose=lambda q: (rotation[None], site[None])))
    names = ("head", "wrist")
    rt = MaterialRuntime(h, dt_s=dt, views=names, camera_pair=names)
    rt.grip_material = NS(surface=cKDTree(origin + local), colors=colors)
    rt.close_step = 2
    rt.motion = NS(close_pose=(rotation, origin), gripper_command="close")
    rt.secured_grip = frozenset(["object"]), .023
    rt.release_machine.commit("close", 2)
    rt.release_machine.attach()
    rt.tracker = NS(anchors={"moving": object()})
    captures = []

    def pair(step, z):
        rb.steps, site[2] = step, z
        frames = {}
        for name, baseline in zip(names, (0., .002)):
            # An anisotropic sensor skips 6 mm across adjacent columns.
            K = np.array([[80., 0., 20.5], [0., 500., 20.5], [0., 0., 1.]])
            T = np.eye(4)
            T[0, 3] = baseline
            depth = np.full((41, 41), .68)
            depth[10:31, 17:24] = z
            rgb = np.full((*depth.shape, 3), (150, 180, 200), np.uint8)
            if step > 1:
                rgb[10:31, 17:24] = (45, 22, 10)
            frames[name] = Frame(name, rgb, depth, K, T, np.zeros_like(depth, bool),
                                 step, q.copy(), dt_s=dt, meta={"metric_center": True})

        def capture(name):
            captures.append((step, name))
            return frames[name]
        h.capture = capture
        return tuple(frames.values())

    return rt, pair, captures


@pytest.mark.parametrize("case", [
    "supported", "no_background", "occupied", "occluded", "edge", "robot", "compressed_edge", "peer_free",
    "stale", "stale_encoders", "small_motion", "wrong_load", "slip", "opening", "fit_pending",
    "new_load", "different_pigment", "masked_current", "missing_wrist", "stale_current",
    "gap_changed_between_exposures", "new_material", -.002, -.001, .001, .002,
])
def test_intermediate_capture_only_corroborates_a_measured_face(case):
    rt, pair, _ = rig()
    target = 20, 22
    evidence = rt.grasp_map
    before = pair(1, .65)
    if case == "occupied":
        before[0].depth[target] = .5
    if case == "occluded":
        before[0].robot_mask[target] = True
    if case != "no_background":
        evidence.remember_background(*before)
    first, wrist = pair(4, .475)
    rt.last_head = first
    evidence.held.remember(rt, first)
    evidence.remember_transfer(rt, first, wrist)

    head, wrist = pair(5, .480 if case == "small_motion" else .49)
    if case == "edge":
        head.meta["edge_mask"] = np.zeros_like(head.robot_mask)
        head.meta["edge_mask"][target] = True
    if case == "robot":
        head.robot_mask[target] = True
    if case == "compressed_edge":
        head.meta["downsample_2x"] = True
        head.depth[target[0], target[1] + 1] = .68
    if case == "peer_free":
        wrist.depth[:] = .68
    if case == "missing_wrist":
        rt.h.capture = lambda name: head if name == "head" else None
    if case == "stale":
        head.t_phys_s = wrist.t_phys_s = .2
    if case == "stale_encoders":
        head.q[0] = wrist.q[0] = .01
    if case == "wrong_load":
        rt.h.held = 2
    if case == "slip":
        rt.h.rb.measured_opening = lambda q: .025
    if case == "opening":
        rt.motion.gripper_command = "open"
    if case == "fit_pending":
        rt.registered_grasp = NS(step=4)
    rt.after_step()
    assert rt.last_head is first and rt.last_wrist is None
    assert len(evidence._transfer) <= 1
    if case == "gap_changed_between_exposures":
        pair(6, .496)
        rt.h.rb.measured_opening = lambda q: .025
        rt.after_step()
    rt.motion.gripper_command, rt.registered_grasp, rt.h.held = "close", None, 1
    rt.h.rb.measured_opening = lambda q: .023
    head, wrist = pair(8, .5)
    if case == "new_load":
        rt.release_machine.commit("close", 7)
    if case == "new_material":
        rt.grip_material = NS(**vars(rt.grip_material))
    if case == "stale_current":
        head.q[0] = wrist.q[0] = .01
    if case == "different_pigment":
        head.rgb[target] = (150, 180, 200)
    if case == "masked_current":
        head.robot_mask[target] = True
    if isinstance(case, float):
        head.depth[target] += case
    mask = evidence._grasp_transfer_mask(rt, head, wrist)
    assert bool(mask is not None and mask[target]) == (case == "supported")


@pytest.mark.parametrize("dt, due", [(.05, 8), (1/15, 7)])
def test_displacement_adds_evidence_without_refreshing_the_tracking_clock(dt, due):
    rt, pair, captures = rig(dt)
    evidence = rt.grasp_map
    evidence.remember_background(*pair(1, .65))
    head, wrist = pair(4, .475)
    rt.last_head = head
    evidence.held.remember(rt, head)
    evidence.remember_transfer(rt, head, wrist)
    updates = []
    rt.sync = lambda: updates.append(rt.h.rb.steps)
    pair(5, .478)
    rt.after_step()
    assert not captures
    pair(6, .49)
    rt.after_step()
    rt.after_step()
    assert captures == [(6, "head"), (6, "wrist")]
    assert not updates and rt.last_head is head
    pair(due, .5)
    rt.after_step()
    assert updates == [due]
    assert len(captures) == 2
    assert [p.step for p in evidence._extra_faces] == [6]
    evidence.reset()
    assert not evidence._extra_faces
