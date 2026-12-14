"""Opening needs independent depth and an obstacle to protect after release."""
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.spatial import cKDTree

from reham.execution.material import MaterialRuntime
from reham.execution.intercept import InterceptScheduler
from reham.execution.payload import PayloadOwner
from reham.world.tracker import AnchorTracker
from reham.execution.release import OpeningLoad
from reham.perception.frames import Frame

R = np.diag([1., -1., -1.])
ORIGIN = np.array([0., 0., .50])


def exposure_pair(step, *, surface=.45, center=0., dt=.05):
    frames = []
    for name, x in (("head", .145), ("wrist", -.145)):
        row, col = np.mgrid[-48:49, -72:73]
        z = .75-surface
        visible = (abs((col-x*800.) * z / 200. + x - center) < .013) & (abs(row*z/200.) < .013)
        rgb = np.full((*row.shape, 3), [20, 80, 200], np.uint8)
        rgb[visible] = [150, 93, 41]
        depth = np.where(visible, z, .46)
        pose = np.eye(4)
        pose[:3, :3] = R
        pose[:3, 3] = [x, 0., .75]
        K = np.array([[200., 0., 72.5 + x*800.], [0., 200., 48.5], [0., 0., 1.]])
        frames.append(Frame(name, rgb, depth, K, pose, np.zeros_like(depth, bool),
                            step, np.zeros(9), dt_s=dt))
    return frames


def opening():
    frames = exposure_pair(1, surface=.5)
    sites = frames[0].backproject(frames[0].depth == .25)[0]
    measured = (sites - ORIGIN) @ R
    return OpeningLoad.capture(measured, R, ORIGIN, .026, frames)


def descent(probe, frames):
    site = ORIGIN + [0., 0., .04]
    assert probe.measure(frames, R, site, .078, reference_pose=(R, ORIGIN), tip_z=.01) is None
    return probe.measure_descent(frames, R, site, .078, reference_pose=(R, ORIGIN), tip_z=.01)


@pytest.mark.parametrize("case", [
    "observed", "still_falling", "wall", "prior_occluded", "no_source", "unknown_source",
    "same_camera", "coincident", "single", "different_step", "different_pose", "different_time",
    "occluded", "foreign_color", "edge", "another_surface", "occupied_hand", "stale_support"])
def test_descent_requires_new_independently_visible_destination_and_stopped_load(case):
    probe = opening()
    first = descent(probe, exposure_pair(8))
    assert first is not None and probe.confirm(first) is None
    frames = exposure_pair(12, surface=.443 if case == "still_falling" else .45)
    a, b = frames
    if case == "same_camera":
        b.name = a.name
    if case == "coincident":
        b.T_wc = a.T_wc.copy()
    if case == "single":
        frames.pop()
    if case == "different_step":
        b.step += 1
    if case == "different_time":
        b.t_phys_s = .57
    if case == "different_pose":
        b.q[3] += .001
    if case == "occluded":
        b.robot_mask[:] = True
    if case == "edge":
        b.meta["edge_mask"] = np.ones_like(b.robot_mask)
    if case == "foreign_color":
        a.rgb[:] = [0, 160, 140]
    if case == "another_surface":
        frames[1] = exposure_pair(12, surface=.437)[1]
    if case == "wall":
        for old, new in zip(probe.opening_views, frames):
            old.depth[:] = np.minimum(old.depth, new.depth)
    if case == "prior_occluded":
        probe.opening_views[0].robot_mask[probe.opening_views[0].depth > .25] = True
    if case == "no_source":
        probe.opening_views[0].robot_mask.fill(True)
    if case == "unknown_source":
        probe.palettes = None
    if case == "occupied_hand":
        uv, z = b.project(probe.local @ R.T + ORIGIN + [0., 0., .04])
        b.depth[tuple(uv[0, ::-1].astype(int))] = z[0]
    if case == "stale_support":
        probe.carrier = NS(state="SE3_POSE", _frame=NS(step=2, dt_s=.05))
    obs = descent(probe, frames)
    if case == "still_falling":
        assert obs is not None and probe.confirm(obs) is None
    elif case == "observed":
        assert obs is not None and probe.confirm(obs) is not None
        assert abs(obs.translation[2] + .050) < .001 and obs.pad_clearance > .008
        assert probe.confirm(obs) is None
    else:
        assert obs is None


def opening_runtime(case):
    probe, log, reads = opening(), [], []
    robot = NS(steps=2, q=lambda: np.zeros(9), measured_opening=lambda q, **kw: .078,
               eef_pose=lambda: (R, ORIGIN + [0., 0., .04]), finger_opening=lambda: .078)
    h = NS(rb=robot, gripper_geom={"tip_z": .01}, table_z=.20,
           log=lambda event, **detail: log.append((event, detail)))
    rt = MaterialRuntime(h, dt_s=.05, views=probe.cameras, camera_pair=probe.cameras)
    rt.tracker = AnchorTracker(None)
    rt.scheduler = object.__new__(InterceptScheduler)
    rt.opening_load = probe
    state = rt.release_machine
    state.attach()
    if case != "no_commit":
        state.commit("close" if case == "wrong_ack" else "open", 2)
    state.begin_open(.026, R, ORIGIN)
    state.finish_open()
    return rt, robot, probe, log, reads


@pytest.mark.parametrize("case, released", [
    ("clear_table", True), ("observed_gaps", True), ("overlap", True), ("silhouette_with_gaps", True),
    ("other_copy", True), ("unknown_current", True),
    ("peer_occupied", False), ("peer_occupied_with_gaps", False),
    ("contradiction_with_gaps", False), ("isolated_background", False),
    ("duplicate", False), ("duplicate_with_gaps", False),
    ("origin_conflict", False), ("occluded_origin", False),
])
def test_static_release_keeps_a_contradicted_load(case, released):
    rt, robot, probe, log, _ = opening_runtime("fresh")
    owner = PayloadOwner()
    owner.h, owner.rb, owner.runtime = rt.h, robot, rt
    owner._release_machine = rt.release_machine
    owner._detach = owner._clear_payload
    owner._payload_world = lambda: None
    load = NS(model_site=probe.local)
    rt.h.checker = NS(attached=load)
    rt.h.held, rt.h.objects, rt.h.id_map = 1, {}, {}
    robot.steps = 8
    site = ORIGIN.copy()
    frames = exposure_pair(robot.steps, surface=.5)
    if case == "observed_gaps" or case.endswith("with_gaps"):
        rt.h.gripper_geom.update(pad_z=(-.004, .004), pad_y=.011)
    if case == "clear_table":
        for f in frames:
            f.depth[:] = .46
    elif case.startswith("peer_occupied"):
        # One synchronized camera measures every held point while the other
        # sees straight through it. Neither order nor two air gaps can fix that.
        frames[-1].depth[:] = .46
    elif case in ("silhouette_with_gaps", "contradiction_with_gaps"):
        # Both cameras see the released load and the pad gaps. A lone
        # background pixel beside the contour cannot establish free space.
        # Even one supported through-ray on that surface still contradicts it.
        point = probe.local[np.argmin(np.linalg.norm(probe.local, axis=1))]
        uv, _ = frames[-1].project((ORIGIN + point @ R.T)[None])
        x, y = uv[0].astype(int)
        radius = int(case == "contradiction_with_gaps")
        frames[-1].depth[y-radius:y+radius+1, x-radius:x+radius+1] = .46
    elif case == "isolated_background":
        for f in frames:
            uv, _ = f.project(ORIGIN + probe.local @ R.T)
            x, y = uv.astype(int).T
            f.robot_mask[:] = True
            f.robot_mask[y, x] = False
            f.depth[y, x] = .46
    elif case != "observed_gaps":
        site[0] += .021 if case == "overlap" else .035
        if case.startswith("duplicate") or case == "other_copy":
            # A second identical surface away from the hand is harmless.
            # At the predicted grip pose it makes ownership ambiguous.
            center = -.035 if case == "other_copy" else site[0]
            for frame, other in zip(frames, exposure_pair(robot.steps, surface=.5, center=center)):
                mask = other.depth < frame.depth
                frame.rgb[mask], frame.depth[mask] = other.rgb[mask], other.depth[mask]
        if case in ("unknown_current", "origin_conflict", "occluded_origin"):
            for frame in frames:
                frame.robot_mask[frame.depth > .25] = True
                if case == "occluded_origin":
                    frame.robot_mask[:] = True
            if case == "origin_conflict":
                frames[-1].depth[:] = .46
    # A quarter turn puts the distractor along the pads, leaving both test
    # planes between the jaw and the material visibly clear in the duplicate.
    rotation = R @ np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]) if case == "duplicate_with_gaps" else R
    owner._observe_opening(frames, rotation, site, .078, True)
    if case == "observed_gaps" or case.endswith("with_gaps"):
        assert log[0][1]["pad_separation"]
    if released:
        assert rt.release_machine.state == "EMPTY" and rt.h.checker.attached is None
        assert rt.h.held is None and rt.opening_load is None
        assert log[-1][1]["source"] == "observed_separation"
    else:
        assert rt.opened_unconfirmed and rt.opening_load is probe
        assert rt.h.checker.attached is load and rt.h.held == 1
        assert not any(entry.get("source") == "observed_separation" for _, entry in log)


@pytest.mark.parametrize("case", [
    "fresh", "stale_q", "stale_step", "stale_time", "future_time", "invalid_time",
    "no_commit", "wrong_ack", "old_commit", "same_tick", "invalid_gap",
])
def test_static_opening_uses_the_same_post_command_capture_check(case):
    rt, robot, probe, log, _ = opening_runtime(case)
    owner = PayloadOwner()
    owner.h, owner.rb, owner.runtime = rt.h, robot, rt
    owner._release_machine = rt.release_machine
    owner._detach = lambda: None
    rt.h.checker = NS(attached=NS(model_site=probe.local))
    robot.steps = 8
    if case in ("old_commit", "same_tick"):
        rt.release_machine.commit("open", 0 if case == "old_commit" else robot.steps)
    frames = exposure_pair(robot.steps)
    # Both views see clear space at the old grip. One inconsistent camera
    # invalidates this observation even if its peer can see the entire hand.
    if case == "stale_q":
        frames[-1].q[1] += .001
    if case == "stale_step":
        frames[-1].step -= 1
    if case in ("stale_time", "future_time", "invalid_time"):
        frames[-1].t_phys_s = {"stale_time": .35, "future_time": .45, "invalid_time": np.nan}[case]
    width = np.nan if case == "invalid_gap" else .078
    owner._observe_opening(frames, R, ORIGIN, width, True)
    if case == "fresh":
        assert rt.release_machine.state == "RELEASED" and rt.opening_load is None
        assert log[-1][1]["source"] == "observed_separation"
    else:
        assert rt.opened_unconfirmed and rt.opening_load is probe
        assert rt.release_machine.opening_surface is None and not log


@pytest.mark.parametrize("surface", [.485, .45], ids=["near", "descent"])
@pytest.mark.parametrize("case", [
    "fresh", "stale_q", "stale_step", "stale_time", "future_time", "invalid_time",
    "no_commit", "wrong_ack", "old_commit", "opening_again", "same_tick", "invalid_gap",
])
def test_both_release_fits_require_current_encoders_and_post_command_exposures(surface, case):
    rt, robot, probe, log, _ = opening_runtime(case)
    if case == "old_commit":
        rt.release_machine.commit("open", 0)
    if case == "invalid_gap":
        robot.measured_opening = lambda *a, **kw: np.nan
    for step in (8, 12):
        robot.steps = step
        frames = exposure_pair(step, surface=surface)
        if step == 12:
            if case in ("opening_again", "same_tick"):
                rt.release_machine.commit("open", 10 if case == "opening_again" else 12)
            # Both cameras agree with one another even when the pair is stale.
            for f in frames:
                if case == "stale_q":
                    f.q[-1] += .001
                if case == "stale_step":
                    f.step -= 1
                if case in ("stale_time", "future_time", "invalid_time"):
                    f.t_phys_s = {"stale_time": .55, "future_time": .65, "invalid_time": np.nan}[case]
        robot.capture = {f.name: f for f in frames}.__getitem__
        rt.observe_opening()
    if case == "fresh":
        assert "__released_12" in rt.tracks and log[-1][0] == "dyna_observed_release"
    else:
        assert rt.opened_unconfirmed and rt.opening_load is probe
        assert not rt.tracks and not log
        assert probe.previous is None or (case == "opening_again" and probe.previous.step == 12)


@pytest.mark.parametrize("case", [
    "observed", "support_moves", "support_lost", "same_frame", "stale_camera", "stale_q",
    "old_prior", "no_commit", "wrong_ack", "silhouette", "release_hidden", "tracker_refuses",
    "no_tip", "gap", "too_late", "empty_only", "clock_repeated", "too_fast"])
def test_observed_drop_installs_new_obstacle_before_unbinding(case):
    rt, robot, probe, log, reads = opening_runtime(case)
    h = rt.h
    obstacle = rt.tracks["existing"] = NS(anchor_id="existing")
    if case in ("support_moves", "support_lost"):
        obstacle.state = "SE3_POSE" if case == "support_moves" else "UNTRACKED"
        probe.carrier = obstacle
        probe.carrier_start = np.eye(4)
    if case == "tracker_refuses":
        rt.tracker.bind = lambda *a, **kw: NS(state="UNTRACKED")
    if case == "old_prior":
        for old in probe.opening_views:
            old.t_phys_s = 1.
    if case == "no_tip":
        h.gripper_geom.clear()
    if case == "gap":
        robot.measured_opening = lambda *a, **kw: .029
    for step in (8, 14 if case == "too_late" else 12):
        robot.steps = step
        center = 0.
        if probe.carrier:
            center = .002 if step == 8 else .006
            obstacle._frame = NS(step=step, dt_s=.05)
            obstacle.measured_transform = np.eye(4)
            obstacle.measured_transform[0, 3] = center
        if case == "too_fast" and step > 8:
            center = .06
        frames = exposure_pair(step, center=center)
        if case == "same_frame":
            frames = exposure_pair(8)
        if case == "stale_camera":
            frames = exposure_pair(step-1)
        if case == "clock_repeated":
            for frame in frames:
                frame.t_phys_s = .4
        if case == "stale_q":
            for frame in frames:
                frame.q[0] = .1
        if case == "silhouette":
            frames[0].meta["edge_mask"] = frames[0].depth < .4
        if case == "release_hidden":
            frames[0].depth.fill(.20)
        if case == "empty_only":
            for frame in frames:
                frame.depth.fill(.46)
        def sample(name):
            reads.append((name, step))
            return frames[probe.cameras.index(name)]
        robot.capture = sample
        rt.observe_opening()
        rt.observe_opening()
        if step == 8:
            assert rt.opened_unconfirmed
    assert rt.tracks["existing"] is obstacle and len(reads) <= 4
    if case in ("observed", "support_moves"):
        assert not rt.opening_active and rt.opening_load is None
        released = rt.tracks["__released_12"]
        assert released.independent_release
        assert released.release_step == 12
        expected_support = "existing" if case == "support_moves" else None
        assert rt.last_observed_release == (12, "__released_12", expected_support)
        # Voxelization is in world coordinates. The local grid can contain
        # more cells after a sub-voxel translation of exactly the same points.
        def cells(points):
            return {tuple(row) for row in np.floor(points / .002).astype(int)}
        expected = cells(probe.previous.fitted)
        present = cells(released.collision_points)
        assert len(released.collision_points) >= len(expected)
        assert expected <= present
        assert present == expected | cells(probe.previous.points)
        assert cKDTree(released.collision_points).query(probe.previous.fitted)[0].max() < .003
        assert len(reads) == 4 and log[-1][0] == "dyna_observed_release"
        if case == "support_moves":
            assert released.support_id == "existing"
            assert abs(released.linear_velocity[0] - .020) < .012
    else:
        assert rt.opened_unconfirmed and rt.opening_load is probe
        assert rt.last_observed_release is None
        assert set(rt.tracks) == {"existing"}
