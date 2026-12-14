from types import SimpleNamespace

import numpy as np

from .material_rig import PandaRuntime


def test_contact_after_model_wait_rechecks_physical_standoff():
    robot = SimpleNamespace(steps=150, eef_pose=lambda: (np.eye(3), np.zeros(3)),
                            joint_vel=lambda: np.zeros(7))
    rt = PandaRuntime(SimpleNamespace(rb=robot, dyna_parts={"reloc", "twist"}, log=lambda *a, **kw: None))
    moved = np.eye(4)
    moved[0, 3] = .20
    track = SimpleNamespace(anchor_id="box", state="SE3_POSE", measured_transform=moved,
                            transform_at=lambda t: moved.copy())
    rt.frame = track
    rt.handoff = ("box", 100, np.eye(4), np.eye(3), np.zeros(3))
    rt.binding = (np.eye(4), np.zeros(3), np.eye(3))
    goals = []

    def transit(candidates, name, *, next_segment):
        assert next_segment["object"] == "box"
        goals.extend(candidates)
        return False, "not_certified", {}

    result = rt.recheck_handoff(SimpleNamespace(_transit=transit), {"object": "box"}, [])
    assert result["reason"] == "not_certified" and not result["ok"]
    np.testing.assert_allclose(goals[0][2], [.20, 0., 0.])


def test_lost_moving_obstacle_survives_until_observed_again():
    rt = PandaRuntime(SimpleNamespace(dyna_parts={"cert4d"}))
    rt.lost["unbound"] = SimpleNamespace(points=np.array([[1., 2., 3.]]), current_time=1.,
                                         linear_velocity=np.zeros(3))
    checker = SimpleNamespace(pr=np.array([.01]), world_points=lambda Q, finger: (Q[:, None, :3], None))
    q = np.array([[1., 2., 3., 0., 0., 0., 0.]])
    assert rt.unseen_hit(checker, q, .04, 1.1, 1.15)["anchor"] == "unbound"
    assert rt.unseen_hit(checker, q + 1., .04, 1.1, 1.15) is None
    # Aging expands the last reachable set at the speed bound.
    assert rt.unseen_hit(checker, q + 1., .04, 2., 2.5) is None
    nearby = q.copy()
    nearby[:,0] += .21
    assert rt.unseen_hit(checker, nearby, .04, 2., 2.5)["reason"] == "dynamic_obstacle_untracked"


def test_live_rgbd_free_space_rays_clear_distant_stale_lost_patch_but_keep_occluded_shadow():
    from reham.robots.panda.sim_iface import Frame

    size = 128
    K = np.array([[200.0, 0.0, 64.0], [0.0, 200.0, 64.0], [0.0, 0.0, 1.0]])
    rgb = np.zeros((size, size, 3), np.uint8)
    depth = np.full((size, size), 1.40, np.float32)  # Background table at 1.40 m depth
    robot_mask = np.zeros((size, size), bool)
    head = Frame("agentview", rgb, depth, K, np.eye(4), robot_mask, 50, np.zeros(9))
    rb = SimpleNamespace(steps=50)
    rt = PandaRuntime(SimpleNamespace(rb=rb, table_z=None, scene=None, dyna_parts={"cert4d"}))
    rt.last_head = head
    # Lost patch last seen at t=1.0 s (now t=2.5 s -> age=1.5 s > 1.0 s) at x=-0.25 m:
    rt.lost["__motion_0"] = SimpleNamespace(
        points=np.array([[-0.25, 0.0, 0.90]]),
        current_time=1.0,
        linear_velocity=np.array([0.0, 0.05, 0.0]),
        angular_velocity=np.zeros(3),
    )
    checker = SimpleNamespace(pr=np.array([0.01]), world_points=lambda Q, finger: (Q[:, None, :3], None))
    # 1) Descending at x=+0.15 m (40 cm away, outside reach cone & in verified free space): allowed!
    q_far = np.array([[0.15, 0.0, 0.90, 0.0, 0.0, 0.0, 0.0]])
    assert rt.unseen_hit(checker, q_far, 0.04, 2.5, 2.55) is None
    # 2) Moving right through x=-0.20 m where live depth proves open air (1.40 m > 0.90 m): allowed!
    q_open = np.array([[-0.20, 0.0, 0.90, 0.0, 0.0, 0.0, 0.0]])
    assert rt.unseen_hit(checker, q_open, 0.04, 2.5, 2.55) is None
    # Independent branch of the same exposure: the robot occludes the region.
    alternate = PandaRuntime(rt.h)
    alternate.lost = rt.lost.copy()
    from dataclasses import replace
    occlusion = head.robot_mask.copy()
    occlusion[:, :60] = True
    alternate.last_head = replace(head, robot_mask=occlusion)
    assert alternate.unseen_hit(checker, q_open, .04, 2.5, 2.55)["anchor"] == "__motion_0"


def test_predicted_lift_checks_payload_before_transit_attachment():
    rt = PandaRuntime(SimpleNamespace(dyna_parts={"cert4d"}))
    rt.payload_local = np.array([[0., .08, .04]])
    rm = SimpleNamespace(full_q=lambda q, finger: q,
                         site_pose=lambda q: (np.broadcast_to(np.eye(3), (len(q), 3, 3)), q[:, :3]))
    checker = SimpleNamespace(rm=rm, pr=np.array([.002]),
                              world_points=lambda Q, finger: (Q[:, None, :3] - 1, None))
    Q = np.array([[0., 0., .930, 0., 0., 0., 0.]])
    rt.lost["tray"] = SimpleNamespace(points=np.array([[0., .08, .970]]), current_time=1.,
                                      linear_velocity=np.zeros(3))
    assert rt.unseen_hit(checker, Q, .014, 1., 1.05)["anchor"] == "tray"
    rt.payload_local = None
    assert rt.unseen_hit(checker, Q, .014, 1., 1.05) is None


def test_newly_visible_grasp_surface_moves_into_payload_while_stationary_neighbor_remains():
    lift = np.array([0., 0., .02])
    delta = np.eye(4)
    delta[:3, 3] = lift
    surface = np.array([[x, y, z] for x in (-.015,.015) for y in (-.01,.01) for z in (0.,.03)])
    rt = PandaRuntime(SimpleNamespace(dyna_parts={"cert4d"}, checker=SimpleNamespace(attached=None),
                        rb=SimpleNamespace(eef_pose=lambda:(np.eye(3), lift)), log=lambda *a, **kw: None))
    rt.grip_template, rt.hand_driven_id = surface, "grasp"
    moving = SimpleNamespace(state="SE3_POSE", measured_transform=delta, points=surface+lift+[.007,0,0])
    stationary = SimpleNamespace(state="SE3_POSE", measured_transform=np.eye(4), points=surface+[.025,0,0])
    rt.tracker = SimpleNamespace(anchors={"patch":moving, "neighbor":stationary})
    rt.close_samples = {k:(np.eye(4),np.eye(3),np.zeros(3)) for k in rt.tracks}
    rt.release_grasp_anchor("grasp")
    assert "neighbor" in rt.tracks and "patch" not in rt.tracks
    assert len(rt.payload_local) == 2 * len(surface)
    np.testing.assert_allclose(rt.optical_payload, surface + [.007, 0., 0.])


def test_unavailable_click_preserves_missing_obstacle_template():
    rt = PandaRuntime(SimpleNamespace(rb=SimpleNamespace(steps=20), table_z=.8, log=lambda *a, **kw: None))
    missing = SimpleNamespace(anchor_id="box", state="UNTRACKED", reason="occluded", ever_moved=True,
                              measured_transform=np.eye(4), linear_velocity=np.zeros(3), angular_velocity=np.zeros(3))
    rt.tracker = SimpleNamespace(anchors={"box": missing})
    rt.lost["box"] = missing
    failed = SimpleNamespace(**vars(missing))
    failed.ever_moved = False
    def bind(ident, pixel, frames, **kwargs):
        rt.tracks[ident] = failed
        return failed
    rt.tracker.bind = bind
    chain = SimpleNamespace(initial=lambda view: SimpleNamespace(step=20), first=(SimpleNamespace(step=20), None), sensor_frames=lambda view: ())
    entry = {"view": "external", "pixel": [15, 20], "xyz_m": [0., 0., .90]}
    for anchors in ({}, {"box": entry}):
        rt.measure_result = {"results": [{"id": "box", "status": "unavailable"}]}
        rt.bind_and_update(chain, {"segments": []}, SimpleNamespace(active_anchors=anchors))
        assert rt.has_unseen and rt.tracks["box"] is rt.lost["box"] is missing


def test_clock_wait_needs_independent_motion_and_native_contact_zone():
    rm = SimpleNamespace(points_world=lambda q, groups: np.array([[[0., 0., 0.]]]),
                         points=SimpleNamespace(group=np.array([2]), radius=np.array([.008])))
    rb = SimpleNamespace(steps=8, q=lambda: np.zeros(9), eef_pose=lambda: (np.eye(3), np.zeros(3)))
    rt = PandaRuntime(SimpleNamespace(rb=rb, checker=SimpleNamespace(attached=None), dyna_parts={"moving_contact"},
                                     log=lambda *args, **kw: None))
    calls = []
    world = []
    rt._world_hold = lambda: (world.append(rb.steps) or True, "world_hold", {})
    def wait(R, p):
        calls.append((R, p))
        return True, "wait_elapsed", {}
    rt.motion = SimpleNamespace(_contact_model=rm, clock_wait_tick=wait, contact_carrier=lambda: None)
    rt.frame = a = SimpleNamespace(state="SE3_POSE", anchor_id="belt", ever_moved=True,
                                   measured_transform=np.eye(4), transform_at=lambda t: np.eye(4),
                                   collision_points=np.array([[0., 0., .059]]))
    assert rt.clock_hold("model")[1] == "world_hold"
    a.collision_points[0, 2] = .057
    assert rt.clock_hold("model")[0]
    a.state = "UNTRACKED"
    assert rt.clock_hold("model")[:2] == (False, "anchor_tracking_lost")
    a.state = "SE3_POSE"
    rt.hand_driven_id = "belt"
    assert rt.clock_hold("model")[1] == "world_hold"
    rt.hand_driven_id = None
    a.ever_moved = False
    assert rt.clock_hold("model")[1] == "world_hold"
    a.ever_moved = True
    assert rt.clock_hold("planning")[1] == "wait_elapsed"
    rt.parts = set()  # legacy settings cannot turn off moving-frame contact
    assert rt.clock_hold("model")[1] == "wait_elapsed"
    assert len(calls) == 3 and len(world) == 3


def test_late_measurement_replays_only_its_new_track_and_keeps_active_material_frame():
    rt = PandaRuntime(SimpleNamespace(dyna_parts={"moving_contact"}, table_z=.8, log=lambda *a, **k: None))
    fresh = SimpleNamespace(anchor_id="new", state="SE3_POSE", reason=None, ever_moved=True,
                            current_time=0., measured_transform=np.eye(4), linear_velocity=np.zeros(3),
                            angular_velocity=np.zeros(3), mask=None)
    live = SimpleNamespace(**dict(vars(fresh), anchor_id="old", current_time=.4))
    rt.tracker = SimpleNamespace(anchors={"old":live})
    rt.frame = live
    img_T = np.eye(4)
    img_T[0, 3] = .1
    img_cloud = np.array([[1., 0., 0.]])
    rt.request_tracks = {"old":(live, img_T, img_cloud)}
    rt.last_head = SimpleNamespace(step=8)
    visits = []
    def bind(ident, *args, **kwargs):
        assert ident == "new"
        rt.tracks[ident] = fresh
        return fresh
    def update(ident, fr, fallback):
        visits.append((ident, fr.step))
        rt.tracks[ident].current_time = fr.step * .05
        return rt.tracks[ident]
    rt.tracker.bind, rt.tracker.update = bind, update
    frames = tuple(SimpleNamespace(step=step, dt_s=.05, name="agentview") for step in (0,4,8))
    chain = SimpleNamespace(initial=lambda view: frames[0], first=(frames[0], None), sensor_frames=lambda _: frames)
    anchor = {"view":"external", "pixel":[0,0], "xyz_m":[1.,0.,0.]}
    p = SimpleNamespace(active_anchors={"old":dict(anchor), "new":dict(anchor)})
    rt.measure_result = {"results":[{"id":i,"status":"ok"} for i in ("new","old")]}
    rt.bind_and_update(chain, {"segments":[]}, p)
    assert visits == [("new", 4), ("new", 8)]
    assert rt.last_head.step == 8 and rt.frame is live
    np.testing.assert_array_equal(rt.reference["old"][0], img_T)
    rt.update(frames[1], discover=True)
    assert rt.last_head.step == 8


def test_native_explicit_yaw_on_rotating_position_track_refuses_without_a_step():
    from reham.agent.actions import directional_candidates

    rt = PandaRuntime(SimpleNamespace(dyna_parts={"reloc"}, rb=SimpleNamespace(steps=88)))
    rt.last_head = SimpleNamespace(step=88)
    rt.reference["target"] = np.eye(4), np.zeros(3)
    measured = SimpleNamespace(state="R3_POSITION", anchor_id="target", ever_moved=True)
    rt.tracker = SimpleNamespace(anchors={"target":measured}, rotation_evidence=lambda ident: {"angle_rad":.8})
    base = dict(anchor_id="target", profile="transit", skill="move_to_pose")
    segment = {"id":"segment_00", "candidates":[base]}
    tokens = ["T @target+0,0,.1 q=0,1,0,0"]
    rt.directional_candidates = directional_candidates(tokens,[segment])
    res = rt.execute(SimpleNamespace(h=rt.h, rb=rt.h.rb, runtime=rt, release_machine=rt.release_machine), segment, {"target":{}}, {}, [])
    assert res["reason"] == "yaw_unobservable_reobserve" and res["actions"] == 0
    assert res["require_reobserve"] and res["unavailable_anchors"][0]["evidence"]["angle_rad"] == .8
    variants = ["T @target+0,0,.1 down0 | T @target+0,0,.1 down90 obj=box"]
    assert directional_candidates(variants, [segment]) == {("segment_00",1)}


def test_multiturn_contact_runs_recheck_handoff_when_target_moved_during_model_wait(monkeypatch):
    monkeypatch.setattr("reham.execution.material.execute_segment", lambda m, seg, **kw: m.execute(seg))
    robot_p = [np.array([0.0, 0.0, 1.00])]
    steps = [100]
    rb = SimpleNamespace(
        steps=100,
        eef_pose=lambda: (np.eye(3), robot_p[0].copy()),
        joint_vel=lambda: np.zeros(9),
        finger_opening=lambda: 0.08,
    )
    rt = PandaRuntime(SimpleNamespace(dyna_parts={"reloc", "twist", "moving_contact"}, rb=rb, log=lambda *a, **k: None))
    T_now = np.eye(4)
    T_now[1, 3] = 0.45
    block = SimpleNamespace(
        anchor_id="block",
        state="SE3_POSE",
        ever_moved=True,
        current_time=5.0,
        measured_transform=T_now.copy(),
        transform_at=lambda t: T_now.copy(),
        points=np.zeros((0, 3)),
        collision_points=np.zeros((0, 3)),
    )
    rt.tracker = SimpleNamespace(anchors={"block": block})
    rt.reference["block"] = (np.eye(4), np.array([0.0, 0.0, 0.95]))
    rt.handoff = ("block", 50, np.eye(4), np.eye(3), np.array([0.0, 0.0, 1.00]), np.array([0.0, 0.0, 1.00]))
    rt.sync = lambda force=False: None

    def candidate_pose(cand, R_cur, p_cur):
        target = np.asarray(cand["xyz_m"], float)
        return (R_cur, target) if np.linalg.norm(target - p_cur) <= 0.08 else None

    def transit_recover(goals, obj, *, next_segment):
        assert next_segment["candidates"][0]["anchor_id"] == "block"
        _, R_g, p_g = goals[0]
        robot_p[0] = p_g.copy()
        rb.steps = steps[0] = 140
        block.current_time = 140 * 0.05
        return True, "arrived", {
            "handoff_ok": True,
            "anchor_id": "block",
            "nominal_pose_m": p_g.tolist(),
            "standoff_target_m": p_g.tolist(),
            "standoff_rotation": R_g.tolist(),
        }

    rt.remember_handoff = lambda detail: True
    motion = SimpleNamespace(
        h=rt.h, rb=rt.h.rb, runtime=rt, release_machine=rt.release_machine,
        bridge=SimpleNamespace(site_rotation=lambda q: np.eye(3), hand_to_site=np.eye(3)),
        candidate_pose=candidate_pose,
        _transit=transit_recover,
        execute=lambda seg: {"ok": True, "reason": "arrived", "candidate": 0},
    )
    # 1) Legal contact offset (-0.06 m from standoff) whose anchor moved 0.45 m away runs recheck_handoff and succeeds.
    seg_ok = {
        "id": "segment_01",
        "object": "wooden block",
        "candidates": [{
            "skill": "move_to_pose",
            "profile": "contact",
            "anchor_id": "block",
            "offset_xyz_m": [0.0, 0.0, -0.01],
            "quaternion_wxyz": None,
            "gripper": "keep",
        }],
    }
    res_ok = rt.execute(motion, seg_ok, {"block": {}}, {}, [])
    assert res_ok["ok"] and res_ok["actions"] == 40
    # 2) Genuinely out-of-envelope contact offset (+0.25 m from standoff) still rejects with actions=0 without moving.
    robot_p[0] = np.array([0.0, 0.0, 1.00])
    rb.steps = 200
    rt.handoff = ("block", 50, np.eye(4), np.eye(3), np.array([0.0, 0.0, 1.00]), np.array([0.0, 0.0, 1.00]))
    seg_bad = {
        "id": "segment_02",
        "object": "wooden block",
        "candidates": [{
            "skill": "move_to_pose",
            "profile": "contact",
            "anchor_id": "block",
            "offset_xyz_m": [0.0, 0.0, 0.25],
            "quaternion_wxyz": None,
            "gripper": "keep",
        }],
    }
    res_bad = rt.execute(motion, seg_bad, {"block": {}}, {}, [])
    assert not res_bad["ok"] and res_bad["reason"] == "target_exceeds_profile_envelope" and res_bad["actions"] == 0


def test_new_directional_anchor_remembers_its_own_rotation_during_request_replay():
    from reham.world.tracker import AnchorTracker, R3_POSITION, SE3_POSE, TrackedAnchor

    for intent, path, expected in [(True, "arc", True), (False, "arc", False),
                                  (True, "straight", False), (True, "static", False)]:
        steps = list(range(0, 48, 4))
        frames = [SimpleNamespace(step=k, dt_s=.05, name="agentview") for k in steps]
        runtime = PandaRuntime(SimpleNamespace(dyna_parts={"twist"}, table_z=.8, log=lambda *a, **kw: None))
        runtime.last_head = frames[-1]
        runtime.directional_candidates = {("s1", 0)} if intent else set()
        tracker = runtime.tracker = AnchorTracker(None)
        # The live row has already observed a rotating neighbor at step 44. Its
        # present surface must never serve as retrospective support evidence.
        peer = tracker.anchors["live"] = TrackedAnchor("live", state=SE3_POSE)
        peer._origin = np.zeros(3)
        peer.points = np.array([[.06, 0., .95]])
        peer.current_time = .05 * steps[-1]
        for i, step in enumerate(steps):
            pose = np.eye(4)
            pose[:3, 3] = [.06*np.cos(.19*i), .06*np.sin(.19*i), .95]
            peer._poses[step] = pose
            peer._times[step] = step * .05

        def bind(ident, pixel, observations, **kwargs):
            anchor = tracker.anchors[ident] = TrackedAnchor(ident, state=R3_POSITION, reason=None)
            anchor._origin = np.zeros(3)
            return update(ident, observations[0])

        def update(ident, frame, **kwargs):
            i = steps.index(frame.step)
            anchor = tracker.anchors[ident]
            if path == "arc" and i < 7:
                xy = [.06*np.cos(.2*i), .06*np.sin(.2*i)]
            elif path == "arc":
                xy = [.012*i, .02*(-1)**i]
            else:
                xy = [.006*i if path == "straight" else 0., 0.]
            pose = np.eye(4)
            pose[:3, 3] = [*xy, .95]
            anchor._times[frame.step] = frame.step * frame.dt_s
            anchor._poses[frame.step] = anchor.measured_transform = pose
            anchor.points = pose[None, :3, 3]
            anchor.current_time = frame.step*.05
            return anchor

        tracker.bind, tracker.update = bind, update
        chain = SimpleNamespace(initial=lambda view: frames[0], first=(frames[0], frames[0]), sensor_frames=lambda view: iter(frames))
        entry = {"view":"external", "pixel":[12, 14], "xyz_m":[0., 0., .95]}
        runtime.measure_result = {"results":[{"id":"part", "status":"ok"}]}
        answer = {"segments":[{"id":"s1", "candidates":[{"anchor_id":"part"}]}]}
        runtime.bind_and_update(chain, answer, SimpleNamespace(active_anchors={"part":entry}))
        proof = tracker.anchors["part"].registration_evidence.get("carrier_rotation")
        assert (proof is not None) == expected, (intent, path, proof)
        if proof:
            assert proof["source"] == "curved_material_trajectory"
            assert 1.19 < proof["angle_rad"] < 1.21
