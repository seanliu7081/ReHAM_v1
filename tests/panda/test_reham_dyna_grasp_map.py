import numpy as np
from scipy.spatial import cKDTree

from reham.geometry import make_T
from reham.execution.grasp_pose import RegisteredGraspPose
from reham.world.tracker import _chroma
from reham.robots.panda.sim_iface import Frame, HEAD_CAMERA, WRIST_CAMERA
from reham.execution.grasp_map import GraspMapEvidence


def cameras(step, center=None, wall_depth=None):
    pair = []
    for name in (HEAD_CAMERA, WRIST_CAMERA):
        rgb = np.full((55, 71, 3), [155, 130, 100], np.uint8)
        depth = np.full(rgb.shape[:2], .62)
        if center is not None:
            area = np.s_[16:39, center-9:center+10]
            depth[area] = .5
            rgb[area] = [45, 45, 45]
        if wall_depth is not None:
            depth[20:35, 39:50] = wall_depth
            rgb[20:35, 39:50] = [45, 45, 45]
        K = np.array([[1000., 0., 35.5], [0., 1000., 27.5], [0., 0., 1.]])
        T = np.eye(4)
        if name == WRIST_CAMERA:
            T[0, 3] = .002
            K[0, 2] += K[0, 0] * T[0, 3] / .5
        pair.append(Frame(name, rgb, depth, K, T, np.zeros_like(depth, bool), step, np.zeros(9), dt_s=.05))
    return tuple(pair)


def measurements(background=None):
    background = cameras(3) if background is None else background
    before, current = cameras(10, 25), cameras(24, 44)
    original, rc = before[0].backproject(before[0].depth == .5)
    colors = _chroma(before[0].rgb[tuple(rc.T)] / 255.)
    travel = np.array([.0095, 0., 0.])
    local = original + travel
    reference = RegisteredGraspPose(10, np.eye(4), cKDTree(original), colors, .92, .0001, before[1])
    pose = RegisteredGraspPose(24, make_T(np.eye(3), travel), cKDTree(local), colors, .93, .0001, current[1])
    record = GraspMapEvidence()
    record.remember_background(*background)
    assert record.begin_grasp(*before, reference)
    return record, before, current, pose, local


def test_actual_camera_returns_and_material_are_both_required():
    record, _, current, pose, measured = measurements()
    mask = record.surface_mask(*current, pose, measured)
    assert mask[27, 44] and not np.any(mask & (current[0].depth != .5))
    assert not record.surface_mask(*current, pose, measured + [0, 0, .008]).any()
    head, wrist = current
    head.rgb[27, 44] = [205, 20, 25]
    assert not record.surface_mask(head, wrist, pose, measured)[27, 44]


def test_unproven_history_occlusion_and_stationary_neighbor_are_retained():
    no_history = GraspMapEvidence()
    record, before, current, pose, measured = measurements()
    assert not no_history.surface_mask(*current, pose, measured).any()
    blocked, _, current, pose, measured = measurements(background=cameras(3, wall_depth=.499))
    assert not blocked.surface_mask(*current, pose, measured)[27, 44]
    opaque = cameras(24, 44, wall_depth=.492)
    assert not record.surface_mask(*opaque, pose, measured)[27, 44]


def test_dropouts_opening_stale_pose_and_new_grasp_cannot_reuse_material():
    record, before, current, pose, measured = measurements()
    assert not record.surface_mask(*current, None, measured).any()
    assert not record.surface_mask(*current, pose, measured, opening=True).any()
    assert not record.surface_mask(before[0], current[1], pose, measured).any()
    record.reset()
    assert not record.surface_mask(*current, pose, measured).any()


def test_static_background_requires_a_clear_surrounding_depth_neighborhood():
    old = cameras(3)
    old[0].depth[26, 44] = .48
    record, _, current, pose, measured = measurements(background=old)
    assert not record.surface_mask(*current, pose, measured)[27, 44]


def test_stable_return_and_other_camera_rays_veto_an_individual_pixel():
    record, _, current, pose, measured = measurements()
    head, wrist = current
    head.depth[25, 44] += .004
    assert not record.surface_mask(head, wrist, pose, measured)[27, 44]
    assert record.surface_mask(head, wrist, pose, measured)[30, 44]
    wrist.depth[28:33, 42:47] = .62
    assert not record.surface_mask(head, wrist, pose, measured)[30, 44]


def test_only_a_single_common_pigment_sample_can_cover_both_exposures():
    from dataclasses import replace

    record, _, current, pose, measured = measurements()
    # At the central pixel a matching material sample lies beyond the nearest eight.
    center = measured[np.argmin(np.linalg.norm(measured - [.0045, 0, .5], axis=1))]
    distant = np.linalg.norm(measured - center, axis=1) > .002
    pose.colors[~distant] = _chroma(np.array([[1., 0., 0.]]))
    assert record.surface_mask(*current, pose, measured)[27, 44]
    pose.colors[distant] = _chroma(np.array([[1., 0., 0.]]))
    assert not record.surface_mask(*current, pose, measured)[27, 44]

    # A separate grasp can have numerically identical colors without sharing provenance.
    assert not record.surface_mask(*current, replace(pose, colors=pose.colors.copy()), measured).any()


def test_reference_needs_a_prior_and_current_exposure_from_the_same_robot_state():
    from dataclasses import replace

    record, before, current, pose, measured = measurements()
    bad_state = replace(current[1], q=np.ones(9))
    assert not record.surface_mask(*current, replace(pose, wrist=bad_state), measured).any()
    assert not record.surface_mask(*before, replace(pose, step=10, wrist=before[1]), measured).any()


def test_calibrated_surface_keeps_new_parallel_walls_at_depth_edges():
    record, _, current, pose, measured = measurements()
    for gap in (.001, .002, .008):
        head, wrist = cameras(24, 44, wall_depth=.5-gap)
        candidate = record.calibrated_mask(head, wrist, pose, measured, measured)
        assert candidate[27, 36] and not candidate[20:35, 39:50].any()
    assert not record.calibrated_mask(*current, None, measured, measured).any()


def test_same_calibrated_return_can_survive_one_missing_direct_identification():
    from dataclasses import replace

    record, _, first, original, surface = measurements()
    assert record.calibrated_mask(*first, original, surface, surface)[27, 44]
    second = cameras(28, 44)
    second[0].depth[27, 44] += .000017
    pose = replace(original, step=28, wrist=second[1])
    missing = surface + [0., 0., .05]
    assert record.calibrated_mask(*second, pose, missing, missing)[27, 44]
    third = cameras(32, 44)
    assert not record.calibrated_mask(*third, replace(pose, step=32, wrist=third[1]), missing, missing)[27, 44]


def test_repeated_grasp_evidence_preserves_introduced_walls_and_requires_current_registration():
    from dataclasses import replace

    for condition in ('wall_1mm', 'wall_2mm', 'wall_8mm', 'moved', 'new_grasp', 'peer_free', 'stale', 'reset'):
        record, _, first, original, surface = measurements()
        assert record.calibrated_mask(*first, original, surface, surface)[27, 44]
        second = cameras(28, 44)
        pose = replace(original, step=28, wrist=second[1])
        if condition.startswith('wall_'):
            depth = .5 - int(condition.split('_')[1][:-2]) / 1000
            second = cameras(28, 44, wall_depth=depth)
            pose = replace(pose, wrist=second[1])
        elif condition == 'moved':
            slip = np.array([.005, 0., 0.])
            transform = pose.world_from_material.copy()
            transform[:3, 3] += slip
            pose = replace(pose, world_from_material=transform, surface=cKDTree(surface + slip))
        elif condition == 'new_grasp':
            pose = replace(pose, colors=pose.colors.copy())
        elif condition == 'peer_free':
            second[1].depth[:] = .62
        elif condition == 'stale':
            pose = original
        elif condition == 'reset':
            record.reset()
        missing = surface + [0., 0., .05]
        assert not record.calibrated_mask(*second, pose, missing, missing)[27, 44], condition


def test_mixed_depth_cannot_claim_a_grasp_edge_or_robot_pixel():
    record, _, current, pose, measured = measurements()
    head, wrist = current
    # A processed image may contain an interpolated surface one millimetre
    # behind a neighbour. It still has calibrated pinhole intrinsics.
    for frame in current:
        frame.meta.update(metric_center=True, downsample_2x=True, edge_mask=np.zeros_like(frame.robot_mask))
    head.depth[27, 44] += .001
    head.robot_mask[26, 47] = True
    head.meta["edge_mask"][28, 40] = True
    mask = record.calibrated_mask(head, wrist, pose, measured, measured)
    assert mask[31, 44]
    assert not mask[27, 44] and not mask[26, 47] and not mask[28, 40]
    # The suppression applies only to association, leaving measured data intact.
    assert head.depth[27, 44] == .501 and not head.robot_mask[27, 44]
