"""Identical map ownership and measured jaw evidence on both physical drivers."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.execution.motion import Attached
from reham.execution.observation import BoxChecker, LoadObservation, SceneHistory
from reham.perception.frames import Frame
from reham.robots.droid.reham import ReHAMHarness, ReHAMMotion
from reham.robots.panda.harness import Harness
from reham.robots.panda.servo import PandaServo
from reham.world.scene import FREE, OCC, UNKNOWN, SceneMap


@pytest.fixture(params=[(Harness, PandaServo), (ReHAMHarness, ReHAMMotion)])
def drive(request):
    host, drive_cls = request.param
    h, m = host.__new__(host), drive_cls.__new__(drive_cls)
    h.log = lambda *a, **kw: None
    h.scene = SceneMap([0., 0., .1], [.1, .1, .3], .01, table_z=.12, table_xy=(0., .05, 0., .05))
    h.free_mem = np.ones(h.scene.shape, bool)
    h.rm = NS(points=NS(local=[], group=np.empty(0), radius=np.empty(0)))
    h.held, h.objects = None, {}
    h.checker = BoxChecker(h.rm, h.scene, h.objects)
    m.box_revision, m.h, h.motion = 0, h, m
    return h, m


def test_same_methods_on_both_drivers():
    for drive in (PandaServo, ReHAMMotion):
        for name in ("_contact_checker", "_object_points", "_pad_component", "_retire_grasp", "set_obstacles"):
            assert getattr(drive, name) is getattr(LoadObservation, name)
    for host in (Harness, ReHAMHarness):
        for name in ("_remember_free", "_recall_free", "_clear_vacated", "_clear_held_ghost", "carve_robot"):
            assert getattr(host, name) is getattr(SceneHistory, name)


def test_carving_follows_each_pair_of_encoder_slides_without_assuming_empty_means_open(drive):
    h, _ = drive
    measured = np.zeros((3, 9))
    measured[:, 7:] = [[.002, -.005], [.009, -.012], [.016, -.014]]
    h.rb = NS(q=lambda: measured[-1])
    assert h.held is None and h._finger() == pytest.approx(.015)
    encoders = []
    def sample(arm, finger):
        encoders.append(np.column_stack((arm, finger)))
        return np.array([[[.005 + gap, .055, .205]] for gap in finger[:, 0]]), None
    h.checker.world_points = sample
    h.carve_robot(measured, hulls=False)
    np.testing.assert_equal(encoders[0], measured)
    assert h.scene.state[tuple(h.scene.index([.021, .055, .205]))] == FREE
    assert h.scene.state[tuple(h.scene.index([.045, .055, .205]))] == UNKNOWN
    with pytest.raises(ValueError, match="both jaw positions"):
        h.carve_robot(measured[:, :7], hulls=False)


def test_close_witness_cannot_erase_independent_points_at_the_same_timestamp_or_later(drive):
    h, _ = drive
    sc = h.scene
    origin = np.array([.011, .011, .161])
    independent = origin + [.0032, 0., 0.]  # Unlabelled, same voxel and inside the matching radius.
    older = origin + [.033, 0., 0.]
    fresh = origin + [0., .03, 0.]
    later = fresh + [.03, 0., 0.]
    labelled = later + [.03, 0., 0.]
    sc.add_surface([origin, independent, fresh, later, labelled], step=3)
    sc.add_surface([older], step=1)
    sc.add_surface([later], step=4)
    cell = lambda pt: tuple(sc.index(pt))
    sc.label[cell(labelled)] = 4
    h._clear_vacated("load", sc.lo, sc.hi, [origin, older-[.003,0.,0.], fresh, later, labelled], last_step=3)
    h._recall_free()
    assert sc.state[cell(fresh)] == UNKNOWN and sc.vacated_unknown[cell(fresh)]
    assert not h.free_mem[cell(fresh)]
    for point in (independent, older, later, labelled):
        assert sc.state[cell(point)] == OCC and np.any(np.all(sc.cloud == point, axis=1))
    assert sc.label[cell(labelled)] == 4
    assert not np.any(np.all(sc.cloud == origin, axis=1))
    sc.add_surface([fresh], step=3)
    h._clear_vacated()
    assert sc.state[cell(fresh)] == OCC and np.any(np.all(sc.cloud == fresh, axis=1))


def test_a_submillimetre_depth_and_unmasked_ray_are_needed_for_dense_ownership(drive):
    h, m = drive
    sample = np.array([[.001, .001, .2]])
    pts = np.array([[.004, .001, .2], [.001, .004, .2], [.001, .001, .203]])
    h.scene.add_surface(pts, step=0)
    K = np.diag([400., 400., 1.])
    mask = np.zeros((16, 16), bool)
    f = Frame("view", np.zeros((16,16,3)), np.full(mask.shape, .2), K, np.eye(4), mask, 0, np.zeros(9))
    u, v = f.project(pts)[0].astype(int).T
    mask[v[1], u[1]] = True
    supported = m._acquisition_samples(sample, [f])
    np.testing.assert_allclose(supported, np.vstack((sample, pts[:1])))
    f.step += 1
    np.testing.assert_allclose(m._acquisition_samples(sample, [f]), sample)


def test_unknown_hull_and_uncertain_release_never_receive_free_space_credit(drive):
    h, m = drive
    sc = h.scene
    sc.state.fill(UNKNOWN)
    p = np.array([.055, .055, .205])
    half = np.array([.025, .025, .025])
    vertices = np.array(np.meshgrid(*[[-x, x] for x in half])).reshape(3,-1).T
    synthetic = np.vstack((vertices, np.zeros((1,3))))
    att = h.checker.attached = Attached(1, synthetic, -.025, vertices)
    att.guard_extra_site = np.array([[.012, 0., 0.]])
    h.held, h.swept = 1, []
    h.rb = m.rb = NS(q=lambda: np.zeros(9))
    h.rm.fk = lambda q: ([], [])
    h.rm.full_q = lambda q, finger: q
    h.rm.site_pose = lambda q: (np.eye(3)[None], p[None])
    h.checker.world_points = lambda q, finger: (np.empty((1,0,3)), (synthetic+p)[None])
    m.release_machine.attach()
    h.carve_robot()
    assert sc.state[tuple(sc.index(p))] == UNKNOWN
    assert sc.state[tuple(sc.index(p + att.guard_extra_site[0]))] == UNKNOWN
    assert np.all(sc.state[tuple(sc.index(p + vertices).T)] == FREE)
    m.release_machine.begin_open(.04, np.eye(3), p)
    sc.state.fill(UNKNOWN)
    h.carve_robot()
    assert np.all(sc.state == UNKNOWN)


def test_finite_edge_calibrated_pad_and_avoidance_boxes(drive):
    h, m = drive
    p = np.array([.075, .025, .102])
    h.gripper_geom = dict(pad_z=(0.,.001), pad_y=.003, pad_inner_open=.042)
    h.rm.gripper_sweep = lambda before, after: NS(axial_delta_m=.013)
    pts = p + np.array([[0., 0., .013], [.005, 0., .013], [.010, 0., .013]])
    m.frames = [NS(backproject=lambda *a: (pts,None),robot_mask=np.zeros(1,bool))]
    selected = m._pad_component(np.eye(3), p, .05)
    np.testing.assert_allclose(selected, pts)
    h.rm.gripper_sweep = lambda before, after: NS(axial_delta_m=0.)
    assert not len(m._pad_component(np.eye(3), p, .05))
    h.scene.state.fill(FREE)
    wall = np.array([[.055, .055, .255]])
    h.scene.add_surface(wall)
    h.checker.free_near = [(wall, .008, True)]
    m.set_obstacles(dict(clearance_m=.002, avoid_boxes=[
        dict(lower_xyz_m=[.02,.02,.19], upper_xyz_m=[.04,.04,.21])]))
    ck = m._contact_checker()
    assert ck.free_near is None and h.checker.free_near
    assert ck.point_clearance(wall, unknown=False)[0] <= 0.
    assert ck.point_clearance([[.03,.03,.20]])[0] == pytest.approx(-.012)


@pytest.mark.parametrize("mode", ["queue", "request", "late", "stale", "pending"])
def test_verified_attachment_uses_the_same_grasp_map_origin_inside_and_across_replies(mode):
    from scipy.spatial import cKDTree
    from reham.execution.grasp_pose import RegisteredGraspPose
    from reham.execution.material import MaterialRuntime
    from reham.execution.tracked_motion import MaterialMotion

    events = []
    R = np.eye(3)
    site = np.array([0., 0., .25])
    material = np.array([[0., .001, .18], [.002, 0., .18], [.002, .002, .18]])
    T = np.eye(4)
    T[0, 3] = .04
    K = np.array([[100., 0., 16.], [0., 100., 16.], [0., 0., 1.]])
    head = Frame("external", np.zeros((32,32,3)), np.full((32,32),.24), K, np.eye(4),
                 np.zeros((32,32),bool), 20, np.zeros(9), dt_s=.05)
    from dataclasses import replace
    wrist = replace(head, name="tool", T_wc=T, step=19 if mode=="stale" else 20, meta={})
    aux = replace(head, name="aux", meta={})
    frames = (head, aux, wrist)
    camera_pair = ("external", "tool")
    rb = NS(steps=20, eef_pose=lambda:(R, site))
    h = NS(held=None, rb=rb, checker=NS(attached=None), log=lambda name,**kw:events.append((name, kw)))
    rt = MaterialRuntime(h, dt_s=.05, views=[f.name for f in frames], camera_pair=camera_pair)

    class Native:
        def _attach(self, name, **kw):
            h.held = 1
            h.checker.attached = Attached(1, material, .18, material)
            self.release_machine.attach()
            return True

    class Drive(MaterialMotion, Native):
        pass

    motion = rt.motion = Drive()
    motion.h, motion.runtime, motion.rb = h, rt, rb
    motion.close_pose = R, np.array([0., 0., .19])
    motion.frames, motion.release_machine = frames, rt.release_machine
    motion.gripper_command, motion.grasp_name = "close", "load"
    rt.grip_material = NS(surface=cKDTree(material))
    rt.secured_grip = frozenset({"load"}), .02
    current = RegisteredGraspPose(20, np.eye(4), cKDTree(material + [0.,0.,.06]),
                                   np.ones_like(material), .9, .001, wrist)
    rt.observe_grasp_pose = lambda *args: current
    rt.prune_payload_tracks = lambda: None
    if mode == "pending":
        rt.release_machine.attach()
        rt.release_machine.begin_open(.02, R, site)
        assert not motion._attach("load") and h.checker.attached is None
    elif mode == "request":
        assert rt.attach_after_measured_lift(motion, head, wrist)
    elif mode == "late":
        site[2] = .19
        assert motion._attach("load") and rt._map_material is None
        site[2] = .25
        motion._register_lift(frames)
    else:
        assert motion._attach("load")
    if mode in ("pending", "stale"):
        assert rt._map_material is None and not events
    else:
        motion._register_lift(frames)
        assert rt._map_material is rt.grip_material
        assert set(rt.grasp_map._views) == set(camera_pair)
        assert rt.grasp_map._reference is current
        assert len(events) == 1 and events[0][1]["observation_step"] == 20
        assert not rt.mask_registered_grasp(frames, material)
        assert not rt.mask_registered_grasp((head, aux), material)
        h.objects = {1: NS(register_grasp_shell=lambda surface, shell: np.empty((0, 3)))}
        head, wrist = replace(head, step=21), replace(wrist, step=21)
        rb.steps = 21
        rt.observe_grasp_pose = lambda *args: None
        assert rt.mask_registered_grasp((wrist, head, aux), material)
        assert "dynamic_mask" in head.meta and "dynamic_mask" in wrist.meta
        assert "dynamic_mask" not in aux.meta


@pytest.mark.parametrize("case", ["measured", "still", "same_time", "new_grasp", "missing", "unsynced",
                                   "near_wall", "prior_wall", "color", "new_gap", "opening", "peer_free",
                                   "unregistered_surface", "single_return"])
def test_moving_material_needs_a_distinct_prior_and_a_current_rgbd_return(case):
    from scipy.spatial import cKDTree
    from reham.execution.grasp_map import GraspMapEvidence
    from reham.world.tracker import _chroma
    from reham.execution.material import MaterialRuntime

    K = np.array([[1000., 0., 40.5], [0., 1000., 24.5], [0., 0., 1.]])
    def pair(step, horizontal=None):
        result = []
        for camera, baseline in (("external", 0.), ("wrist", .002)):
            depth = np.full((49, 81), .62)
            rgb = np.full((49, 81, 3), (150, 155, 140), np.uint8)
            if horizontal is not None:
                depth[19:30, horizontal] = .5
                rgb[19:30, horizontal] = [40, 21, 10]
            T = np.eye(4)
            T[0, 3] = baseline
            intrinsic = K.copy()
            intrinsic[0, 2] += 2000 * baseline
            result.append(Frame(camera, rgb, depth, intrinsic, T, np.zeros_like(depth, bool),
                                step, np.zeros(9), dt_s=.05, meta={"metric_center": True}))
        return tuple(result)

    current_x, old_x = 55, 55 if case == "still" else 25
    old = pair(20, old_x)
    now = pair(20 if case == "same_time" else 40, current_x)
    prior = pair(2, current_x if case == "prior_wall" else None)
    if case == "single_return":
        old[0].robot_mask[19:29, old_x] = True
    if case == "near_wall":
        now[0].depth[19:30, current_x] -= .001
    if case == "peer_free":
        now[1].depth.fill(.62)
    if case == "color":
        now[0].rgb[19:30, current_x] = [25, 220, 15]
    if case == "unsynced":
        now[1].step -= 1

    R = np.eye(3)
    p = np.array([.0005*(old_x-40), 0., .5])
    origin = np.array([0., 0., .46])
    local = (np.arange(11) - 5) * .0005
    measured = origin + np.column_stack((np.zeros_like(local), local, np.zeros_like(local)))
    colors = _chroma(np.tile([40., 21., 10.], (len(local), 1)) / 255.)
    material = NS(surface=cKDTree(measured), colors=colors)
    if case == "unregistered_surface":
        material.surface = cKDTree(measured + [0., 0., .005])
    rb = NS(steps=20, measured_opening=lambda q: .024, eef_pose=lambda: (R, p))
    h = NS(checker=NS(attached=Attached(1, measured, .1, measured)), log=lambda *a, **kw: None,
           rb=rb, rm=NS(site_pose=lambda q: (R[None], p[None])))
    rt = MaterialRuntime(h, dt_s=.05, views=("external", "wrist"), camera_pair=("external", "wrist"))
    rt.grip_material, rt.close_step = material, 8
    rt.motion = NS(close_pose=(R, origin), gripper_command="close")
    rt.secured_grip = frozenset(["load"]), .024
    evidence = rt.grasp_map
    assert isinstance(evidence, GraspMapEvidence)
    evidence.remember_background(*prior)
    if case != "missing":
        evidence.remember_transfer(rt, *old)
        evidence.remember_transfer(rt, *old)
        assert len(evidence._transfer) <= 1
    if case == "new_grasp":
        rt.grip_material = NS(surface=material.surface, colors=material.colors)
    if case == "new_gap":
        rb.measured_opening = lambda q: .030
    if case == "opening":
        rt.release_machine.attach()
        rt.release_machine.begin_open(.024, R, p.copy())
    rb.steps = now[0].step
    p[0] = .0005*(current_x-40)
    mask = evidence.transfer_mask(rt, *now)
    if case == "measured":
        np.testing.assert_array_equal(mask, now[0].depth == .5)
        rt.observe_grasp_pose = lambda *args: None
        assert not rt.mask_registered_grasp(now, np.empty((0,3)))
        np.testing.assert_array_equal(now[0].meta["dynamic_mask"], mask)
        assert "dynamic_mask" not in now[1].meta
        evidence.reset()
        assert evidence.transfer_mask(rt, *now) is None
    else:
        assert mask is None
