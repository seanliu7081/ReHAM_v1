"""Transfer a newly observed face only after independent in-flight evidence."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.execution.material import MaterialRuntime
from reham.execution.motion import Attached
from reham.perception.frames import Frame


def image(step, center, *, baseline=0.):
    depth = np.full((51, 81), .62)
    depth[10:41, center-15:center+16] = .5
    rgb = np.full((*depth.shape, 3), (145, 135, 120), np.uint8)
    rgb[depth == .5] = (45, 22, 10)
    K = np.array([[500., 0., 40.5+1000*baseline], [0., 500., 25.5], [0., 0., 1.]])
    T = np.eye(4)
    T[0, 3] = baseline
    return Frame("wrist" if baseline else "main", rgb, depth, K, T, np.zeros_like(depth, bool),
                 step, np.zeros(9), dt_s=.05, meta={"metric_center": True})


@pytest.mark.parametrize("case", [
    "observed", "same_time", "same_pair", "still", "wrong_camera", "wrong_grasp", "old", "missing",
    "unmeasured_hull", "untracked", "slip", "opening", "robot", "edge_mask", "color", "wall", "occluded",
    "peer_free", "unsynced", "new_gap", "nearer", "farther", "stale", "unseen", "isolated", "collinear"])
def test_flight_needs_two_moving_views_and_one_adjacent_measured_return(case):
    old, tracked = image(4, 19), image(8, 40)
    head, wrist = image(10, 61), image(10, 61, baseline=.002)
    rotations = np.stack((np.eye(3), np.eye(3)))
    sites = np.array([[-.021, 0., .5], [0., 0., .5]])
    site = np.array([.021, 0., .5])
    x, y = np.meshgrid(np.linspace(-.00375, .00375, 16), np.arange(-10,11)*.0005)
    patch = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    origin = patch.copy()
    load = Attached(1, patch, .0, patch)
    rb = NS(steps=head.step, eef_pose=lambda: (rotations[0], site), measured_opening=lambda q: .023)
    h = NS(rb=rb, checker=NS(attached=load), held=1, held_width=.023, log=lambda *a, **kw: None)
    rt = MaterialRuntime(h, dt_s=.05, views=("main", "wrist"), camera_pair=("main", "wrist"))
    rt.close_step, rt.motion = 2, NS(gripper_command="close")
    rt.release_machine.attach()
    evidence = rt.grasp_map
    spot = 25, 68
    if case == "same_time":
        old.t_phys_s = tracked.step * .05
    if case == "same_pair":
        head.step = wrist.step = rb.steps = tracked.step
    if case == "still":
        sites[0] = sites[1]
    if case == "wrong_camera":
        tracked.name = "wrist"
    if case == "old":
        rt.close_step = old.step
    if case == "unmeasured_hull":
        load.model_site = patch + .03
    if case == "untracked":
        h.held = None
    if case == "slip":
        origin[:, 1] += .003
    if case == "wall":
        old.depth[23:28, 66:71] = .5
    if case == "occluded":
        old.robot_mask[spot] = True
    if case == "peer_free":
        wrist.depth.fill(.62)
    if case == "unsynced":
        wrist.step -= 1
    if case == "robot":
        head.robot_mask[spot] = True
    if case == "edge_mask":
        head.meta["edge_mask"] = head.robot_mask.copy()
        head.meta["edge_mask"][spot] = True
    if case == "color":
        head.rgb[spot] = (0, 100, 0)
    if case in ("nearer", "farther"):
        head.depth[spot] += -.001 if case == "nearer" else .001
    if case == "stale":
        head.step = wrist.step = rb.steps = 20
    if case == "unseen":
        tracked.robot_mask.fill(True)
    if case == "isolated":
        head.robot_mask[25, 67] = True
    if case == "collinear":
        tracked.robot_mask.fill(True)
        tracked.robot_mask[25] = False
    if case != "missing":
        evidence.remember_patch(rt, old, tracked, rotations, sites, origin, patch)
    if case == "wrong_grasp":
        rt.close_step += 1
    if case == "new_gap":
        rb.measured_opening = lambda q: .016
    if case == "opening":
        rt.release_machine.begin_open(.023, np.eye(3), site)
    mask = evidence.transfer_mask(rt, head, wrist)
    if case == "observed":
        assert mask[spot] and not mask[25, 69]
        assert not rt.mask_registered_grasp((head, wrist), patch + site)
        assert head.meta["dynamic_mask"][spot] and "dynamic_mask" not in wrist.meta
        assert len(load.guard_extra_site) == mask.sum()
        assert load.model_site is load.pts_site is patch
        evidence.reset()
        assert evidence.transfer_mask(rt, head, wrist) is None
    else:
        assert mask is None or not mask[spot]


@pytest.mark.parametrize("case", [
    "proven", "no_prior", "only_once", "duplicate", "tangential", "small_motion",
    "disconnected", "unknown_ray", "wall", "peer_free", "nearer", "farther",
    "different_pigment", "different_material", "different_plane", "moving_peer"])
def test_new_face_requires_three_distinct_supported_exposures(case):
    from scipy.spatial import cKDTree

    from reham.execution.grasp_map import _MovingReturns
    from reham.world.tracker import _chroma

    # The middle of a measured plane is registered at closure. Reveal its
    # lateral continuation at three distinct hand poses. The test ray lies
    # beyond the original 4 mm nearest-material rule.
    R, p = np.eye(3), np.array([0., 0., .45])
    origin = np.array([0., 0., .41])
    central = np.mgrid[-3:4, -6:7].reshape((2, -1)).T * .001
    material = np.column_stack((central, np.zeros(len(central))))
    colors = _chroma(np.tile([45., 22., 10.], (len(material), 1)) / 255.)
    load = Attached(1, material, 0., material)
    rb = NS(steps=1, measured_opening=lambda q: .023, eef_pose=lambda: (R, p))
    h = NS(checker=NS(attached=load), rb=rb, rm=NS(site_pose=lambda q: (R[None], p[None])))
    rt = MaterialRuntime(h, dt_s=.05, views=("main", "wrist"), camera_pair=("main", "wrist"))
    rt.grip_material = NS(surface=cKDTree(origin + material), colors=colors)
    rt.close_step = 2
    rt.motion = NS(close_pose=(R, origin), gripper_command="close")
    rt.secured_grip = frozenset(["object"]), .023
    evidence = rt.grasp_map
    target = 25, 48

    def pair(step, z, shift=0):
        head, wrist = image(step, 40 + shift), image(step, 40 + shift, baseline=.002)
        rb.steps, p[0], p[2] = step, .001*shift, z
        for frame in (head, wrist):
            frame.depth[frame.depth == .5] = z
        return head, wrist

    background = pair(1, .65)
    background[0].rgb[:] = (100, 220, 90)
    if case == "wall":
        background[0].depth[target] = .5
    if case != "no_prior":
        evidence.remember_background(*background)
    for step, z, offset in ((4, .475, -10), (8, .49, 10)):
        if step == 8 and case == "only_once":
            continue
        shift = offset if case == "tangential" else 0
        old = pair(step, .50 if shift else z, shift)
        if step == 8:
            if case == "duplicate":
                old[0].t_phys_s = old[1].t_phys_s = .2
            if case == "unknown_ray":
                old[0].robot_mask[25, 48:51] = True
            if case == "small_motion":
                old = pair(step, .480)
            if case == "different_plane":
                old[0].depth[10:41, 25:56] += .001
            if case == "moving_peer":
                old[1].depth.fill(.62)
        evidence.remember_transfer(rt, *old)
    if case == "different_material":
        rt.grip_material = NS(surface=rt.grip_material.surface, colors=colors)
    head, wrist = pair(12, .50)
    if case == "disconnected":
        head.robot_mask[:, 47] = True
    if case == "peer_free":
        wrist.depth.fill(.62)
    if case in ("nearer", "farther"):
        head.depth[target] += -.001 if case == "nearer" else .001
    if case == "different_pigment":
        head.rgb[target] = (40, 180, 100)
    now = _MovingReturns.measure(rt, head, wrist)
    assert now is None or not np.any((now.rc == target).all(1))
    mask = evidence.transfer_mask(rt, head, wrist)
    if case == "proven":
        assert mask[target]
    else:
        assert mask is None or not mask[target]


@pytest.mark.parametrize("case", [
    "observed", "no_background", "same_time", "same_site", "old", "gap", "prior_wall",
    "hull_only", "nearer", "farther", "moved_peer", "occluded", "edge", "lost", "released",
    "different_object", "new_close", "single_view", "new_color", "missing_receipt", "no_current_seed"])
def test_held_boundary_uses_existing_camera_frames_and_an_acknowledged_close(case):
    R, p = np.eye(3), np.array([0., 0., .46])
    x, y = np.meshgrid(np.linspace(-.00375, .00375, 16), np.arange(-10, 11)*.0005)
    patch = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    load = Attached(1, patch, .0, patch)
    rb = NS(steps=1, eef_pose=lambda: (R, p), measured_opening=lambda q: .023)
    h = NS(rb=rb, checker=NS(attached=load), held=1, held_width=.023, log=lambda *a, **kw: None)
    rt = MaterialRuntime(h, dt_s=.05, views=("main", "wrist"), camera_pair=("main", "wrist"))
    rt.motion = NS(gripper_command="close")
    if case != "missing_receipt":
        rt.release_machine.commit("close", 2)
    rt.release_machine.attach()
    target = 25, 47
    background = image(1, 40)
    background.depth[:] = .62
    if case == "prior_wall":
        background.depth[target] = .5
    if case != "no_background":
        rt.grasp_map.remember_background(background, image(1, 40, baseline=.002))
    if case == "hull_only":
        load.model_site = None
    for step, z in ((4, .46), (8, .48)):
        if step == 8 and case == "single_view":
            continue
        if case == "same_site":
            z = .46
        old = image(step, 40)
        old.depth[old.depth == .5] = z
        if step == 8:
            if case == "same_time":
                old.t_phys_s = .2
            if case == "occluded":
                old.robot_mask.fill(True)
            if case == "edge":
                old.meta["edge_mask"] = np.ones_like(old.robot_mask)
        rb.steps = step
        p[2] = z
        rt.observe_grasp_pose(old, None)
        rt.observe_grasp_pose(old, None)
    rb.steps = 50 if case == "old" else 12
    p[2] = .50
    head, wrist = image(rb.steps, 40), image(rb.steps, 40, baseline=.002)
    if case == "gap":
        rb.measured_opening = lambda q: .016
    if case == "lost":
        h.checker.attached = None
    if case == "released":
        rt.release_machine.begin_open(.023, R, p)
    if case == "different_object":
        h.held = load.oid = 2
    if case == "new_close":
        rt.release_machine.commit("close", 10)
    if case in ("nearer", "farther"):
        head.depth[target] += -.001 if case == "nearer" else .001
    if case == "moved_peer":
        wrist.depth.fill(.62)
    if case == "new_color":
        head.rgb[target] = [150, 0, 40]
    if case == "no_current_seed":
        head.robot_mask[:, 46] = True
    rt.mask_registered_grasp((head, wrist), patch + p)
    mask = head.meta.get("dynamic_mask")
    if case == "observed":
        assert mask[target] and not mask[25, 48]
        assert len(load.guard_extra_site) == mask.sum()
        assert load.model_site is patch and load.pts_site is patch
    else:
        assert mask is None or not mask[target]


@pytest.mark.parametrize("edge_step", [0., .001, -.001, .002, -.002])
def test_two_cells_on_a_narrow_face_can_straddle_rounding_boundary(edge_step):
    from reham.execution.carried_face import MeasuredFace

    head, wrist = image(3, 40), image(3, 40, baseline=.002)
    head.K[0, 0] = head.K[1, 1] = 300.
    # Two complete adjacent cells with normals around the same 1 mrad slope.
    # A millimetre-scale discontinuity must still defeat the per-ray fit.
    mask = np.zeros_like(head.robot_mask)
    mask[18:33, 40] = True
    mask[22:25, 41] = True
    head.depth[22:25, 41] += [1.e-6, 1.66e-6 + edge_step, 2.32e-6]
    world, rc = head.backproject(mask)
    found = MeasuredFace.collect(head, wrist, world, rc, rc[:, 1] == 40, np.eye(3),
                                 np.array([0., 0., .5]), .024)
    if edge_step:
        assert not found
    else:
        assert len(found) == 1
        np.testing.assert_equal(found[0].rc, rc)
