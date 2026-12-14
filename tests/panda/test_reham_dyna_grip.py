from types import SimpleNamespace

import numpy as np
from .servo import jaw_encoder
from .material_rig import PandaRuntime
from reham.execution.grip import secure_static_material


def grip_case():
    p = np.array(
        [[side * 0.0035, y, z] for side in (-1, 1) for y in (-0.002, 0, 0.002) for z in (-0.004, 0, 0.002)]
    )
    rb = SimpleNamespace(measured_opening=jaw_encoder(-.0005), steps=20, finger_opening=lambda: 0.007, q=lambda: np.r_[np.zeros(7), 0.004, -0.004])
    rt = PandaRuntime(
        SimpleNamespace(rb=rb, dyna_parts={"cert4d"}, gripper_geom=dict(pad_z=(-0.012, 0.004), pad_y=0.008))
    )
    focus = SimpleNamespace(
        state="R3_POSITION", points=p.copy(), live_points=p.copy(), _frame=SimpleNamespace(step=20, q=rb.q())
    )
    rt.tracker = SimpleNamespace(anchors={"rim": focus})
    rt.close_step = 7
    rt.source_grip = {"rim": p.copy()}
    return rt, focus


def test_load_requires_two_measured_pads_and_material_in_pre_close_source():
    rt, focus = grip_case()
    gap, cloud, detail = secure_static_material(rt, np.eye(3), np.zeros(3))
    assert gap == 0.007 and min(detail["left_pad_points"], detail["right_pad_points"]) >= 3
    assert np.array_equal(cloud, rt.source_grip["rim"])
    focus.points = focus.live_points = focus.points[focus.points[:, 0] > 0]
    assert secure_static_material(rt, np.eye(3), np.zeros(3)) is None
    rt, focus = grip_case()
    rt.source_grip["rim"][:] += [0, 0, 0.050]
    assert secure_static_material(rt, np.eye(3), np.zeros(3)) is None
    rt, focus = grip_case()
    rt.h.rb.q = lambda: np.r_[np.zeros(7), 0.008, 0]
    assert secure_static_material(rt, np.eye(3), np.zeros(3)) is None


def test_pad_evidence_binds_before_the_first_transit():
    rt, focus = grip_case()
    rt.h.rb.eef_pose = lambda: (np.eye(3), np.zeros(3))
    rt.h.checker = SimpleNamespace(attached=None)
    rt.h.log = lambda *args, **kwargs: None
    rt.reference = {"rim": focus}
    rt.grip_template = focus.points.copy()
    events = []
    rt.motion = SimpleNamespace(_payload_evidence=events.append)
    rt.release_machine.commit("close", 8)
    rt.confirm_static_grip()
    assert rt.release_machine.state == "HELD" and events == ["secured_material"]
    assert rt.release_machine.measured_load.oid is None and rt.h.checker.attached is None
    assert rt.release_machine.evidence_step == 20
    assert len(rt.observed_payload_points()) > 3


def test_other_unseen_obstacle_still_blocks_held_alias_and_slip_restores_guard():
    rt, focus = grip_case()
    rt.secured_grip = frozenset({"rim"}), 0.007
    rt.payload_local = focus.points.copy()
    missing = SimpleNamespace(points=focus.points, current_time=0.9, linear_velocity=np.zeros(3))
    rt.lost = {"rim": missing, "neighbor": missing}
    checker = SimpleNamespace(
        pr=np.array([0.009]), world_points=lambda q, f: (q[:, None, :3], np.zeros((len(q), 1, 3)))
    )
    Q = np.zeros((1, 7))
    assert rt.unseen_hit(checker, Q, 0.01, 1.0, 1.0)["anchor"] == "neighbor"
    del rt.lost["neighbor"]
    assert rt.unseen_hit(checker, Q, 0.01, 1.0, 1.0) is None
    rt.h.rb.finger_opening = lambda: 0.001
    assert rt.unseen_hit(checker, Q, 0.01, 1.0, 1.0)["anchor"] == "rim"


def test_fresh_other_camera_can_confirm_only_the_material_between_the_closed_pads():
    from dataclasses import replace
    from reham.world.tracker import _chroma
    from reham.robots.panda.sim_iface import Frame, HEAD_CAMERA, WRIST_CAMERA

    rt, focus = grip_case()
    rb = rt.h.rb
    site = np.array([0., 0., .5])
    rgb = np.full((65, 65, 3), [110, 75, 35], np.uint8)
    cal = np.array([[1000., 0., 32.5], [0., 1000., 32.5], [0., 0., 1.]])
    wrist = Frame(WRIST_CAMERA, rgb, np.full((65, 65), .5), cal, np.eye(4),
                  np.zeros((65, 65), bool), rb.steps, rb.q(), dt_s=.05)
    surface, rc = wrist.backproject()
    T = np.eye(4)
    T[0, 3] = .002
    focus._frame = replace(wrist, name=HEAD_CAMERA, T_wc=T, robot_mask=np.ones((65, 65), bool))
    focus.points = surface
    focus.measured_transform = np.eye(4)
    focus._geometry = np.column_stack((surface, .024 * _chroma(rgb[tuple(rc.T)] / 255.)))
    focus.live_points = np.empty((0, 3))
    rt.source_grip = {"rim": surface}
    rb.capture = lambda camera: wrist
    assert secure_static_material(rt, np.eye(3), site) is not None
    for view in (None, replace(wrist, depth=wrist.depth+.008),
                 replace(wrist, robot_mask=np.ones((65, 65), bool)),
                 replace(wrist, rgb=np.zeros_like(rgb)),
                 replace(wrist, step=rb.steps-1)):
        rb.capture = lambda camera: view
        assert secure_static_material(rt, np.eye(3), site) is None


def test_point_material_transfer_keeps_an_adjoining_obstacle_and_other_colors():
    from reham.execution.grip import GraspMaterial
    from reham.world.tracker import _chroma
    from reham.perception.frames import Frame

    size = 80
    frame = Frame(
        "head",
        np.full((size, size, 3), [188, 38, 42], np.uint8),
        np.full((size, size), 0.4),
        np.array([[400, 0, 40], [0, 400, 40], [0, 0, 1]]),
        np.eye(4),
        np.zeros((size, size), bool),
        12,
        np.zeros(9),
    )
    mask = np.zeros((size, size), bool)
    mask[35:45, 35:45] = True
    cloud, rc = frame.backproject(mask)
    red = frame.rgb[tuple(rc.T)] / 255.0
    anchor = SimpleNamespace(
        _reference=cloud, _colors=red, _frame=frame, mask=mask, points=cloud, measured_transform=np.eye(4)
    )
    source = GraspMaterial([anchor])
    other = np.array([[0.025, 0.013, 0.40], [-0.026, -0.018, 0.4], [-0.002, 0.001, 0.4]])
    obs = np.vstack([cloud[::3], other])
    colors = np.vstack([red[::3], [[0.74, 0.15, 0.16], [0.74, 0.15, 0.16], [0.12, 0.48, 0.78]]])
    T = np.eye(4)
    T[0, 3] = 0.008
    part = SimpleNamespace(
        _capture=frame,
        _frame=frame,
        mask=np.ones(mask.shape, bool),
        _poses={12: np.eye(4)},
        measured_transform=T,
        _geometry=np.c_[obs, 0.024 * _chroma(colors)],
        points=obs + [0.008, 0, 0],
        live_points=obs + [0.008, 0, 0],
        state="SE3_POSE",
        ever_moved=True,
    )
    hits = source.membership(part, part.points)
    assert hits[:-3].all() and not hits[-3:].any()
    rt, _ = grip_case()
    rt.h.checker = SimpleNamespace(attached=None)
    rt.h.log = lambda *_a, **_k: None
    rt.h.rb.eef_pose = lambda: (np.eye(3), np.zeros(3))
    rt.tracker.anchors = {"surface": part}
    rt.close_step = 12
    rt.grip_capture_end = 12
    rt.secured_grip = frozenset({"rim"}), 0.007
    rt.grip_material = source
    rt.payload_local = cloud[:1]
    rt.prune_payload_tracks()
    assert "surface" in rt.tracks and len(rt.tracks["surface"].points) == 3
    np.testing.assert_allclose(np.sort(part.points, axis=0), np.sort(other + [0.008, 0, 0], axis=0))
    assert len(rt.payload_local) > 1


def test_native_attachment_preserves_verified_protrusion_and_keeps_covered_solid_unchanged():
    from reham.execution.motion import Attached
    from reham.execution.grip import include_optical_payload
    from reham.execution.trace_body import payload_spheres

    cube = np.array([[x, y, z] for x in (-0.01, 0.01) for y in (-0.01, 0.01) for z in (-0.01, 0.01)])
    att = Attached(1, cube.copy(), -0.01, cube.copy())
    assert include_optical_payload(att, np.zeros((1, 3))) == 0
    np.testing.assert_array_equal(att.pts_site, cube)
    extra = np.array([[0.036, 0.002, -0.012]])
    assert include_optical_payload(att, extra) == 1
    np.testing.assert_allclose(att.pts_site[-1], extra[0])
    np.testing.assert_allclose(att.model_site[-1], extra[0])
    assert att.bottom_site == -0.012
    assert include_optical_payload(att, extra) == 0
    spheres = payload_spheres(att)
    assert np.any(np.linalg.norm(spheres.centers - extra, axis=1) <= spheres.radii)


def test_verified_collision_shape_survives_rejected_open_and_never_becomes_a_camera_mask():
    from reham.execution.motion import Attached, collision_surface
    from reham.execution.payload import held_surface_mask
    from reham.robots.panda.sim_iface import Frame, HEAD_CAMERA

    rt, _ = grip_case()
    material = rt.grip_material = object()
    rt.grasp_pose.material = material
    # The old optical estimate and the later bilateral registration have different extents.
    native = np.array([[0., 0., .5]])
    extra = np.array([[.012, 0., .5]])
    att = Attached(1, native, .5, native)
    rt.grasp_pose.conservative_local = extra
    att.guard_extra_site = rt.registered_collision_surface()
    robot = SimpleNamespace(full_q=lambda q, finger: q,
                            site_pose=lambda q: (np.eye(3)[None], np.zeros((1, 3))))
    checker = SimpleNamespace(attached=att, rm=robot, world_points=lambda q, finger: (None, native[None]))
    rt.h.checker = checker
    rt.h.rb.eef_pose = lambda: (np.eye(3), np.zeros(3))
    camera = Frame(HEAD_CAMERA, np.zeros((65, 65, 3), np.uint8), np.full((65, 65), .5),
                   np.array([[500., 0, 32.5], [0, 500., 32.5], [0, 0, 1]]),
                   np.eye(4), np.zeros((65, 65), bool), 20, rt.h.rb.q())
    assert not held_surface_mask(camera, rt.payload_points())[32, 44]
    np.testing.assert_array_equal(collision_surface(att), np.vstack([native, extra]))
    for pending in (False, True):
        if pending:
            rt.release_machine.attach()
            rt.release_machine.begin_open(.025, np.eye(3), np.zeros(3))
            rt.clear_grasp_material()
        guarded = rt.guarded_world_points(checker, np.zeros((1, 7)), .0035)[1]
        np.testing.assert_array_equal(guarded[0], np.vstack([native, extra]))
    rt.release_machine.confirm()
    rt.clear_grasp_material()
    assert rt.registered_collision_surface() is None


def test_map_ownership_uses_observed_load_not_its_closed_collision_hull():
    from .p1_release_cases import release_rig
    from reham.robots.panda.sim_iface import HEAD_CAMERA, WRIST_CAMERA

    motion = release_rig()
    harness = motion.h
    attached = harness.checker.attached
    raw = motion.rb.capture(HEAD_CAMERA)
    pixel = 48, 70
    index = np.zeros(raw.depth.shape, dtype=bool)
    index[pixel] = True
    point = raw.backproject(index)[0][0]
    # A concave load's closed hull can span an independent wall.
    rotation, site = motion.rb.eef_pose()
    attached.pts_site = np.vstack((attached.pts_site, (point - site) @ rotation))
    frames = tuple(harness.capture(name) for name in (HEAD_CAMERA, WRIST_CAMERA))
    assert not frames[0].meta["held_mask"][pixel]
    motion.observe(*frames)
    assert harness.objects[harness.held].surface_distance(point[None])[0] > .006
    assert harness.checker.near.distance(point[None], (harness.held,), unknown=False)[0] <= 0.


def test_early_attachment_requires_both_material_and_hand_to_have_lifted():
    from scipy.spatial import cKDTree

    rt, _ = grip_case()
    rt.h.held = None
    rt.h.checker = SimpleNamespace(attached=None)
    pts = np.array([[0., 0., .2], [.004, 0., .2], [0., .004, .2]])
    rt.grip_material = SimpleNamespace(surface=cKDTree(pts))
    rt.secured_grip = frozenset({"rim"}), .006
    rt.h.log = lambda *a, **k: None
    site = np.array([0., 0., .25])
    rt.h.rb.eef_pose = lambda: (np.eye(3), site)
    rt.h.rb.steps = 20
    head = SimpleNamespace(step=20)
    wrist = SimpleNamespace(step=20)
    current = SimpleNamespace(surface=cKDTree(pts), visible_support=.9)
    rt.observe_grasp_pose = lambda *a: current
    rt.grasp_map.begin_grasp = lambda *a: True
    calls = []
    def attach(name, **kw):
        calls.append(kw)
        rt.h.checker.attached = object()
        return True
    motion = SimpleNamespace(close_pose=(np.eye(3), np.array([0., 0., .2])), gripper_command="close",
                             grasp_name="material", _attach=attach)

    assert not rt.attach_after_measured_lift(motion, head, wrist)
    current.surface = cKDTree(pts + [0., 0., .05])
    site[2] = .2
    assert not rt.attach_after_measured_lift(motion, head, wrist)
    site[2] = .25
    rt.release_machine.attach()
    rt.release_machine.begin_open(.025, np.eye(3), np.zeros(3))
    assert not rt.attach_after_measured_lift(motion, head, wrist)
    rt.release_machine.confirm()
    assert rt.attach_after_measured_lift(motion, head, wrist)
    assert calls == [{"frames": (head, wrist), "close_surface": ()}]


def test_registered_grasp_adds_measured_shell_at_sensor_spacing_without_hull_labels():
    from reham.world.scene import ObjectModel
    payload = ObjectModel(1, "load", "object", "payload", 0.)
    payload.held = True
    payload.set_points(np.array([[0., 0., .30], [.005, 0., .30]]))
    # The closed envelope can cross an empty region inside a concave load.
    shell = np.array([[.035, 0., .30], [.070, 0., .30]])
    material = np.array([[.035, 0., .30], [.035, .001, .30], [.180, 0., .30]])
    supported = payload.register_grasp_shell(material, shell)
    assert len(supported) > 0
    assert payload.surface_distance(np.array([[.035, 0., .30]]))[0] < .002
    for point in ([.035, .004, .30], [.035, .008, .30], [.070, 0., .30], [.180, 0., .30]):
        assert payload.surface_distance(np.array([point]))[0] > .006
    payload.held = False
    assert payload.surface_distance(np.array([[.035, 0., .30]]))[0] > .006


def test_gpu_registered_payload_and_neighbor_share_cpu_distances_after_grasp_refresh():
    import pytest
    import torch
    from reham.world.scene import FREE, NearField, ObjectModel, SceneMap
    from reham.world.gpu_near import GPUNearField

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    scene = SceneMap([-.1,-.1,.1], [.1,.1,.3], res=.01)
    scene.state[:] = FREE
    witnessed = np.array([.0, .0, .20])
    wall = witnessed + [.008, 0., 0.]
    scene.cloud = np.array([witnessed, wall])
    load = ObjectModel(1, "load", "object", "payload", 0.)
    load.held = True
    load.set_points(np.array([[-.04, 0., .20]]))
    near = NearField(lambda: scene, {1: load})
    device = GPUNearField("cuda")
    for material, expected in (([], [-.002, -.002]), ([witnessed], [.006, -.002]), ([], [-.002, -.002])):
        load.register_grasp_shell(np.asarray(material), witnessed[None])
        cpu = near.distance(scene.cloud, unknown=False)
        np.testing.assert_allclose(cpu, expected, atol=1.e-12)
        np.testing.assert_allclose(device.query(near, scene.cloud, unknown=False), cpu, atol=1.e-12)


def test_first_committed_open_retires_optical_labels_and_freezes_added_guard_samples():
    from .p1_release_cases import blocked_open, release_rig
    motion = release_rig(jump=True)
    harness = motion.h
    attached = harness.checker.attached
    model = harness.objects[harness.held]
    rotation, site = motion.rb.eef_pose()
    extra = np.array([[.09, .015, .005]])
    world = site + extra @ rotation.T
    model.register_grasp_shell(world, world)
    attached.guard_extra_site = extra.copy()
    assert model.surface_distance(world)[0] == 0.
    blocked_open(motion)
    assert motion.release_machine.pending
    np.testing.assert_array_equal(attached.guard_extra_site, extra)
    assert model.surface_distance(world)[0] > .006


def test_occluded_material_only_uses_secured_load_geometry_during_its_own_lift():
    from reham.execution.intercept import InterceptScheduler

    rt, focus = grip_case()
    focus.anchor_id, focus.state = "rim", "UNTRACKED"
    rt.frame, rt.hand_driven_id = focus, "rim"
    rt.secured_grip = frozenset({"rim"}), .007
    rt.payload_local = focus.points.copy()
    rt.motion = SimpleNamespace(gripper_command="close", _moving_frame_segment=object(),
                                gap_floor=.007, holds_object=lambda: True)
    rt.release_machine.commit("close", 20)
    probe = InterceptScheduler(rt)
    end = rt.now + rt.dt_s
    assert probe._expired(end, "rim") is None
    assert probe._expired(end + rt.dt_s, "rim")["group"] == "untracked_dynamic"
    assert probe._expired(rt.now-rt.dt_s, "rim")["group"] == "untracked_dynamic"
    rt.h.rb.finger_opening = lambda: .003
    assert probe._expired(end, "rim")["anchor"] == "rim"
    rt.h.rb.finger_opening = lambda: .007
    neighbor = SimpleNamespace(state="UNTRACKED", anchor_id="neighbor", ever_moved=True)
    rt.tracks["neighbor"] = neighbor
    assert probe._expired(end, "neighbor")["anchor"] == "neighbor"
    # A newly lost patch still in the independent obstacle list is not a grip,
    # even if a later detection assigned the hand target the same text label.
    rt.lost["rim"] = focus
    rt.material_patches["rim"] = SimpleNamespace(
        state="UNTRACKED", anchor_id="rim", current_time=rt.now,
    )
    assert probe._expired(end, "rim")["group"] == "untracked_dynamic"
    rt.lost.clear()
    rt.material_patches.clear()
    assert probe._expired(end, "rim") is None
    for obj, attr, invalid in ((rt, "hand_driven_id", "neighbor"), (rt, "source_grip", {}),
                               (rt, "payload_local", None), (rt, "secured_grip", None),
                               (rt, "payload_local", np.empty((0, 3))),
                               (rt, "payload_local", np.full((1, 3), np.nan)),
                               (rt.motion, "gripper_command", "open"), (rt.motion, "gap_floor", None),
                               (rt.motion, "gap_floor", .002),
                               (rt.motion, "_moving_frame_segment", None), (rt.motion, "holds_object", lambda: False)):
        value = getattr(obj, attr)
        setattr(obj, attr, invalid)
        assert probe._expired(end, "rim")["group"] == "untracked_dynamic"
        setattr(obj, attr, value)
    rt.release_machine.uncertain(20)
    assert probe._expired(end, "rim")["anchor"] == "rim"
    rt.release_machine.begin_open(.007, np.eye(3), np.zeros(3))
    assert probe._expired(end, "rim")["anchor"] == "rim"
