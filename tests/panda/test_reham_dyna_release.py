from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from .servo import jaw_encoder
from scipy.spatial import cKDTree

from reham.execution.intercept import InterceptScheduler, _Surface
from reham.execution.release import OpeningLoad
from reham.robots.panda.sim_iface import SimRobot
from reham.world.tracker import AnchorTracker
from reham.perception.frames import Frame
from reham.world.scene import voxel_down


def view(name, camera, center, step):
    """Two calibrated independent pinholes looking at an opaque cuboid."""
    w = 160
    K = np.array([[420.0, 0.0, w / 2], [0.0, 420.0, w / 2], [0.0, 0.0, 1.0]])
    camera = np.asarray(camera, float)
    z = -camera / np.linalg.norm(camera)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    R = np.column_stack((x, np.cross(z, x), z))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, camera
    v, u = np.mgrid[:w, :w]
    rays = np.stack(((u + 0.5 - w / 2) / 420, (v + 0.5 - w / 2) / 420, np.ones((w, w))), axis=-1) @ R.T
    half = np.array([0.014, 0.018, 0.016])
    with np.errstate(divide="ignore"):
        entry = (center - half - camera) / rays
        exit_ = (center + half - camera) / rays
    near = np.minimum(entry, exit_).max(2)
    far = np.maximum(entry, exit_).min(2)
    mask = (near < far) & (near > 0)
    depth = np.where(mask, near, 1.0)
    rgb = np.zeros((w, w, 3), np.uint8)
    rgb[:] = [50, 60, 80]
    rgb[mask] = [156, 95, 40]
    return Frame(name, rgb, depth, K, T, np.zeros_like(mask), step, np.zeros(9), dt_s=.05), mask


def pair(center, step):
    return [
        view("head", [-0.21, -0.14, 0.25], center, step),
        view("wrist", [0.04, -0.13, 0.26], center, step),
    ]


def opening():
    old = pair(np.zeros(3), 1)
    model = voxel_down(np.vstack([f.backproject(m)[0] for f, m in old]), 0.002)
    return OpeningLoad.capture(model, np.eye(3), np.zeros(3), 0.025, [f for f, _ in old])


def observe(probe, center, step):
    frames = [f for f, _ in pair(center, step)]
    return frames, probe.measure(frames, np.eye(3), np.zeros(3), 0.078)


def test_release_requires_two_views_open_pads_and_consecutive_settled_observations():
    probe = opening()
    f, obs = observe(probe, [0.002, 0.003, -0.006], 8)
    assert obs and obs.pad_clearance > 0.018
    assert probe.confirm(obs) is None
    frames, obs2 = observe(probe, [0.004, 0.003, -0.006], 12)
    velocity = probe.confirm(obs2)
    assert velocity is not None
    tracker = AnchorTracker(None)
    logs = []
    runtime = SimpleNamespace(
        tracker=tracker,
        tracks=tracker.anchors,
        reference={},
        h=SimpleNamespace(
            log=lambda *a, **kw: logs.append((a, kw)),
            table_z=-0.10,
            rb=SimpleNamespace(finger_opening=lambda: 0.078),
        ),
    )
    state = []
    runtime.clear_grasp_material = lambda: state.append("released")
    assert probe.install(runtime, obs2, frames[0], velocity)
    anchor = tracker.anchors["__released_12"]
    assert state == ["released"] and anchor.independent_release and anchor.ever_moved
    from reham.execution.material import MaterialRuntime
    views = tuple(f.name for f in frames)
    world = MaterialRuntime(runtime.h, dt_s=.05, views=views, camera_pair=views)
    world.tracker = tracker
    surfaces, target_surface = InterceptScheduler(world)._tick_surfaces(None)
    assert len(surfaces) == 1 and surfaces[0].entity is anchor and target_surface is None
    # The new obstacle conserves the previously guarded faces at the observed
    # rigid pose. A finger touching this object still fails if a target surface
    # at the same coordinates would otherwise grant a finger exception.
    assert cKDTree(anchor.collision_points).query(probe.local + obs2.translation)[0].max() < 0.003
    surface = _Surface(anchor)
    target = _Surface(replace(anchor, anchor_id="support"))
    for group in (0, 1, 2):
        hit = surface.check(
            anchor.points[:1],
            np.array([0.005]),
            np.array([group]),
            anchor.current_time,
            "support",
            0.0,
            target,
        )
        assert hit and hit["anchor"] == anchor.anchor_id


def test_release_refuses_occlusion_inconsistent_depth_and_falling_object():
    probe = opening()
    frames, obs = observe(probe, [0.003, 0.0, -0.003], 8)
    assert obs and probe.confirm(obs) is None
    masked = replace(frames[1], robot_mask=np.ones_like(frames[1].robot_mask))
    wrong = view("wrist", [0.04, -0.13, 0.26], [0.025, 0.0, -0.003], 8)[0]
    assert probe.measure([frames[0], masked], np.eye(3), np.zeros(3), 0.078) is None
    assert probe.measure([frames[0], wrong], np.eye(3), np.zeros(3), 0.078) is None
    assert probe.measure(frames, np.eye(3), np.zeros(3), 0.034) is None
    _, fall = observe(probe, [0.003, 0.0, -0.014], 12)
    assert fall and probe.confirm(fall) is None
    # No same-step duplicate confirmation or long gap across occlusion.
    assert probe.confirm(fall) is None
    assert probe.confirm(None) is None
    assert probe.confirm(obs) is None


def test_release_refuses_asymmetric_jaws_and_same_color_support():
    probe = opening()
    frames, _ = observe(probe, [0.0, 0.0, -0.005], 12)
    q = np.zeros(9)
    q[7:] = [0.04, -0.012]
    robot = SimpleNamespace(model=SimpleNamespace(gripper_geometry=lambda _: {"pad_inner_open": 0.0395}))
    gap = SimRobot.measured_opening(robot, q, conservative=True)
    assert np.isclose(gap, .023)
    assert np.isclose(SimRobot.measured_opening(robot, q), .051)
    assert probe.measure(frames, np.eye(3), np.zeros(3), gap) is None
    # A much larger uniform support inside the local search region cannot
    # replace the earlier depth-connected material in both independent views.
    enlarged = []
    for frame in frames:
        rgb = frame.rgb.copy()
        rgb[:] = rgb[rgb[:, :, 0] == 156][0]
        enlarged.append(replace(frame, rgb=rgb, depth=np.full_like(frame.depth, 0.31)))
    assert probe.measure(enlarged, np.eye(3), np.zeros(3), 0.078) is None


def test_close_destination_in_depth_tolerance_cannot_replace_known_source_appearance():
    from reham.world.tracker import _chroma

    old = pair(np.zeros(3), 1)
    model = voxel_down(np.vstack([f.backproject(m)[0] for f, m in old]), 0.002)
    original = old[0][0].rgb[old[0][1]] / 255.0
    adjacent = []
    for frame, mask in old:
        colors = frame.rgb.copy()
        colors[mask] = [32, 135, 46]
        adjacent.append(replace(frame, rgb=colors))
    probe = OpeningLoad.capture(model, np.eye(3), np.zeros(3), 0.025, adjacent,
                                source_colors=_chroma(original))
    assert probe.measure(adjacent, np.eye(3), np.zeros(3), 0.078) is None
    _, known = observe(probe, [0.0, 0.0, -0.005], 8)
    assert known and probe.confirm(known) is None
    _, next_frame = observe(probe, [0.0, -0.008, -0.005], 12)
    assert probe.confirm(next_frame) is not None


def test_native_open_success_keeps_scene_visible_and_finishes_release_in_subsequent_ticks():
    from .material_rig import PandaRuntime
    from reham.robots.panda.sim_iface import HEAD_CAMERA, WRIST_CAMERA

    q = np.array([0.0] * 7 + [0.0395, -0.0395])
    robot = SimpleNamespace(
        measured_opening=jaw_encoder(-.0005),
        steps=8, q=lambda: q, finger_opening=lambda: 0.078, eef_pose=lambda: (np.eye(3), np.zeros(3))
    )
    h = SimpleNamespace(
        rb=robot,
        dyna_parts={"cert4d", "moving_contact"},
        table_z=-0.10,
        gripper_geom={"pad_inner_open": 0.0395},
        log=lambda *a, **k: None,
    )
    rt = PandaRuntime(h)
    rt.tracker = AnchorTracker(None)
    rt.scheduler = object.__new__(InterceptScheduler)
    rt.sync = lambda: None
    rt.carried_ids.add("source")
    rt.grasped.add("source")
    rt.opening_load = opening()
    rt.views = (HEAD_CAMERA, "other", WRIST_CAMERA)
    rt.release_machine.attach()
    rt.release_machine.commit("open", 2)
    rt.release_machine.begin_open(.025, np.eye(3), np.zeros(3))
    rt.payload_local = rt.opening_load.local.copy()
    captures = []
    motion = SimpleNamespace(_refresh=lambda: captures.append(rt.opened_unconfirmed))
    candidate = dict(skill="set_gripper", profile="contact", gripper="open")
    rt.record_segment(
        motion, {"candidates": [candidate]}, {"ok": True, "candidate": 0, "reason": "stable_gap"}
    )
    assert captures == [True]
    assert rt.opening_load is not None and rt.opened_unconfirmed
    assert rt.payload_local is not None and "source" not in rt.grasped
    for step in (8, 12):
        robot.steps = step
        frames = [replace(f, q=q.copy()) for f, _ in pair([0.002, 0.0, -0.005], step)]
        robot.capture = {HEAD_CAMERA: frames[0], WRIST_CAMERA: frames[1]}.__getitem__
        assert "held_mask" not in rt.tag_payload(frames[0]).meta
        rt.after_step()
    assert rt.opening_load is None and not rt.opened_unconfirmed
    assert rt.payload_local is None and len(rt.entities) == 1
    assert rt.entities[0].independent_release


def test_unconfirmed_release_blocks_only_close_preserving_original_dsl_indices(monkeypatch):
    from .material_rig import PandaRuntime

    rt = PandaRuntime(SimpleNamespace(dyna_parts={"reloc"}, rb=SimpleNamespace(steps=0)))
    rt.release_machine.attach()
    rt.release_machine.begin_open(.025, np.eye(3), np.zeros(3))
    rt.release_machine.finish_open()
    close = dict(skill="set_gripper", profile="contact", gripper="close")
    wait = dict(skill="wait", profile="contact")
    selected = []

    def execute(segment):
        selected.append(segment["_candidate_indices"])
        assert segment["candidates"] == [wait]
        return dict(ok=True, candidate=0)

    motion = SimpleNamespace(h=rt.h, rb=rt.h.rb, runtime=rt, release_machine=rt.release_machine)
    monkeypatch.setattr("reham.execution.material.execute_segment", lambda motion, segment: execute(segment))
    for candidate in (close, dict(close, anchor_id="source")):
        result = rt.execute(motion, {"candidates": [candidate, wait]}, {}, [], [])
        assert result["ok"] and result["candidate"] == 1
    rejected = rt.execute(motion, {"candidates": [close, close]}, {}, [], [])
    assert rejected["reason"] == "release_unobservable_reobserve"
    assert selected == [[1], [1]]


def test_occluded_preopen_recovers_only_after_fresh_source_and_two_registered_views():
    from .material_rig import PandaRuntime
    from reham.robots.panda.sim_iface import HEAD_CAMERA

    old = pair(np.zeros(3), 1)
    model = voxel_down(np.vstack([f.backproject(m)[0] for f, m in old]), 0.002)
    blocked = [replace(f, robot_mask=np.ones_like(f.robot_mask)) for f, _ in old]
    probe = OpeningLoad.capture(model, np.eye(3), np.zeros(3), 0.025, blocked, source_ids={"source"})
    assert probe.palettes is None
    # The robot has already withdrawn. The material must be independently
    # reobserved near the earlier release site and clear its current finger tips.
    robot = SimpleNamespace(
        measured_opening=jaw_encoder(-.0005),
        steps=4,
        q=lambda: np.array([0.0] * 7 + [0.0395, -0.0395]),
        finger_opening=lambda: 0.078,
        eef_pose=lambda: (np.eye(3), np.array([0.08, 0.0, -0.07])),
    )
    rt = PandaRuntime(
        SimpleNamespace(
            rb=robot,
            dyna_parts={"moving_contact"},
            table_z=-0.1,
            gripper_geom={"pad_inner_open": 0.0395, "tip_z": 0.02},
            log=lambda *a, **k: None,
        )
    )
    rt.tracker = AnchorTracker(None)
    rt.scheduler = object.__new__(InterceptScheduler)
    rt.payload_local = model
    rt.opening_load = probe
    rt.release_machine.attach()
    rt.release_machine.commit("open", 2)
    rt.release_machine.begin_open(.025, np.eye(3), np.zeros(3))
    rt.release_machine.finish_open()
    assert (
        rt.tracker.bind("source", None, [old[0][0]], table_z=-0.1, observation_mask=old[0][1]).state
        != "UNTRACKED"
    )
    rt.observe_opening()
    assert probe.previous is None and rt.payload_local is model
    for step, source_x, lost_wrist in (
        (8, 0.060, False),
        (12, 0.002, True),
        (16, 0.002, False),
        (20, 0.002, False),
    ):
        robot.steps = step
        current = pair([0.002, 0.0, -0.004], step)
        fr, mask = pair([source_x, 0.0, -0.004], step)[0]
        rt.tracker.bind("source", None, [fr], table_z=-0.1, observation_mask=mask)
        head, wrist = [replace(f, q=robot.q()) for f, _ in current]
        if lost_wrist:
            wrist = replace(wrist, robot_mask=np.ones_like(wrist.robot_mask))
        robot.capture = lambda cam: head if cam == HEAD_CAMERA else wrist
        rt.observe_opening()
        if step < 20:
            assert rt.opened_unconfirmed and rt.payload_local is model
    assert rt.opening_load is None and rt.payload_local is None
    assert rt.tracks["__released_20"].independent_release
    assert np.linalg.norm(rt.tracks["__released_20"].points.mean(0)) < 0.02


def test_pair_evidence_requires_baseline_pose_and_exposure():
    probe = opening()
    (a, b), obs = observe(probe, [.002, 0., -.006], 8)
    assert obs
    for invalid in (replace(a, name=b.name), replace(b, t_phys_s=.41), replace(b, name=a.name),
                    replace(b, q=b.q+.003), replace(b, T_wc=np.zeros((4, 4)))):
        assert probe.measure([a, invalid], np.eye(3), np.zeros(3), .078) is None


def test_release_uses_capture_time_and_keeps_the_pair_on_both_observations():
    velocities = []
    for hz in (15, 20):
        probe = opening()
        for i, x in enumerate((.002, .004)):
            now = hz + i * (hz // 5)
            frames = [replace(f, dt_s=1./hz) for f, _ in pair([x, .003, -.006], now)]
            obs = probe.measure(frames, np.eye(3), np.zeros(3), .078)
            assert obs
            velocity = probe.confirm(obs)
        assert velocity is not None
        velocities.append(velocity)
        assert probe.confirm(replace(obs, step=now+1, time_s=obs.time_s+.45)) is None
    np.testing.assert_allclose(*velocities)
