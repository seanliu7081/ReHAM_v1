"""Offline ablation fixture for wrist-camera phase corrections."""

from __future__ import annotations

from time import perf_counter

import numpy as np
from scipy import ndimage
from reham.geometry import inv_T, rot_err, transform_points
from reham.robots.panda.sim_iface import WRIST_CAMERA


def wrist_phase(anchor, frame, now):
    """Fit one temporal displacement along the externally measured material twist."""
    model = getattr(anchor, "_reference", None)
    rgb = getattr(anchor, "_colors", None)
    if model is None or rgb is None or len(model) < 32 or len(rgb) != len(model):
        return 0.0, {"status": "no_template"}
    if np.linalg.norm(anchor.linear_velocity) < 0.005 and np.linalg.norm(anchor.angular_velocity) < 0.025:
        return 0.0, {"status": "stationary"}
    # A position-only observation cannot supply local angular phase.
    if anchor.state != "SE3_POSE" and np.linalg.norm(anchor.angular_velocity) > 0.025:
        return 0.0, {"status": "unobservable_orientation"}
    if len(model) > 480:
        idx = np.linspace(0, len(model) - 1, 480, dtype=int)
        model, rgb = model[idx], rgb[idx]
    samples = np.arange(-4, 5) * 0.025
    excluded = frame.robot_mask | frame.meta.get("held_mask", False)
    clean = ~ndimage.binary_dilation(excluded, iterations=1) & np.isfinite(frame.depth) & (frame.depth > 0.03)
    costs = []
    usable = []
    distances = []
    pixels = []
    h, w = frame.depth.shape
    for lag in samples:
        world = transform_points(anchor.transform_at(now + lag), model)
        uv, z = frame.project(world)
        uv = np.floor(np.nan_to_num(uv, nan=-1.0, posinf=-1.0, neginf=-1.0)).astype(int)
        x, y = uv.T
        inside = (x >= 1) & (x < w - 1) & (y >= 1) & (y < h - 1) & (z > 0.03)
        u, v = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
        depth = frame.depth[v, u].astype(float)
        dz = depth - z
        measured = frame.rgb[v, u].astype(float) / 255.0
        color = np.mean(np.abs(measured - rgb), axis=1)
        usable.append(inside & clean[v, u] & (dz >= -0.008))
        # Depth is in meters. Texture on an otherwise flat surface distinguishes
        # in-plane phase, subject to the simultaneous metric depth check below.
        costs.append(np.minimum(np.abs(dz), 0.025) + 0.025 * np.minimum(color, 0.5))
        distances.append(dz)
        pixels.append(v * w + u)
    costs = np.asarray(costs)
    distances = np.asarray(distances)
    common = np.all(usable, axis=0) & (np.min(np.abs(distances), axis=0) <= 0.006)
    ids = np.flatnonzero(common)
    if len(ids):
        _, one = np.unique(np.asarray(pixels[4])[ids], return_index=True)
        ids = ids[np.sort(one)]
    info = {"wrist_support": len(ids), "status": "occluded_or_out_of_view"}
    if len(ids) < 28 or np.max(np.ptp(model[ids], axis=0)) < 0.015:
        return 0.0, info
    err = costs[:, ids]
    means = err.mean(axis=1)
    # Quantized projection may create a plateau. Select its smallest correction.
    tied = np.flatnonzero(means <= means.min() + 0.00008)
    best = int(tied[np.argmin(abs(samples[tied]))])
    gain = err[4] - err[best]
    detail = {
        "wrist_support": len(ids),
        "identity_error_m": float(means[4]),
        "fitted_error_m": float(means[best]),
        "wrist_depth_inlier_fraction": float(np.mean(abs(distances[best, ids]) < 0.006)),
    }
    if (
        best == 4
        or np.mean(gain[::2]) < 0.00012
        or np.mean(gain[1::2]) < 0.00012
        or detail["wrist_depth_inlier_fraction"] < 0.65
    ):
        return 0.0, dict(detail, status="no_resolved_residual")
    return float(samples[best]), dict(detail, status="corrected")


def corrected_lead(segment, anchor, future):
    """Compose a bounded local correction before native command prediction and guards."""
    motion = segment.motion
    rt = segment.runtime
    step = motion.rb.steps
    saved = getattr(motion, "_wrist_servo_sample", None)
    if saved is None or saved[0] != anchor.anchor_id or step - saved[1] >= 4:
        start = perf_counter()
        frame = motion.h.capture(WRIST_CAMERA)
        if hasattr(rt, "tag_payload"):
            frame = rt.tag_payload(frame)
        lag, info = wrist_phase(anchor, frame, rt.now)
        saved = (anchor.anchor_id, step, lag)
        motion._wrist_servo_sample = saved
        motion.h.log(
            "dyna_wrist_servo",
            anchor=anchor.anchor_id,
            frame_step=frame.step,
            phase_s=lag,
            observation_wall_s=perf_counter() - start,
            **info,
        )
    lag = saved[2]
    if lag == 0:
        return future
    current = anchor.transform_at(rt.now)
    delta = anchor.transform_at(rt.now + lag) @ inv_T(current)
    point = transform_points(future, motion.rb.eef_pose()[1])
    travel = np.linalg.norm(transform_points(delta, point) - point)
    angle = np.linalg.norm(rot_err(delta[:3, :3], np.eye(3)))
    scale = min(1.0, 0.003 / max(travel, 1.0e-12), 0.015 / max(angle, 1.0e-12))
    correction = anchor.transform_at(rt.now + lag * scale) @ inv_T(current)
    return correction @ future
