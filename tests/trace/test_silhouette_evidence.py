"""An endpoint straddling a pixel boundary needs multiple real rays in every exposure."""
from dataclasses import replace

import numpy as np
import pytest

from reham.execution.carried_face import FaceExposure, match_faces
from reham.execution.grasp_map import _MovingReturns
from test_transfer_sampling import rig


def _side(pair, step, z, last):
    head, wrist = pair(step, z)
    head.rgb[last+1:, :] = (150, 180, 200)
    head.depth[last+1:, :] = .68
    return head, wrist


def _case(defect=None):
    runtime, pair, _ = rig()
    history = []
    x = 23, 22
    # The first view measures all three rows of the strip. The next one
    # observes its end one row earlier, with clear background beyond it.
    for t, z, stop in ((4, .475, 26), (5, .49, 22), (8, .5, 23)):
        if defect == "baseline" and t == 5:
            z = .494
        h, wrist = _side(pair, t, z, stop)
        if t == 4:
            if defect == "first_resampled":
                h.meta["metric_center"] = False
            if defect == "first_missing":
                h.robot_mask[x] = True
            if defect == "first_neighbor":
                h.depth[24, 22] -= .001
            if defect == "first_wall":
                h.depth[x] += .001
        if t == 5:
            if defect == "second_missing":
                continue
            if defect == "foreground":
                h.depth[x] = z - .001
            if defect == "behind_1mm":
                h.depth[x] = z + .001
            if defect == "same_color":
                h.rgb[x] = h.rgb[22, 22]
            if defect == "same_color_wall":
                h.depth[x] = z + .001
                h.rgb[x] = h.rgb[22, 22]
            if defect == "masked":
                h.robot_mask[x] = True
            if defect == "missing_next":
                h.robot_mask[24, 22] = True
            if defect == "one_neighbor":
                h.robot_mask[21, 22] = True
            if defect == "depth_edge":
                h.meta["edge_mask"] = np.zeros_like(h.robot_mask)
                h.meta["edge_mask"][x] = True
            if defect == "not_centered":
                h.meta["metric_center"] = False
            if defect == "unknown":
                h.depth[x] = np.nan
            if defect == "no_return":
                h.depth[x] = 5.
            if defect == "strip":
                h.depth[:23, 22] += .001
        if t == 8:
            if defect == "neighbor_wall":
                h.depth[22, 22] += .001
            if defect == "current_behind":
                h.depth[x] += .001
            if defect == "current_front":
                h.depth[x] -= .001
            if defect == "current_unknown":
                h.depth[24, 22] = np.nan
            if defect == "current_close":
                h.depth[24, 22] = z + .001
            if defect == "wrist_disproves":
                wrist.depth.fill(.68)
        sample = _MovingReturns.measure(runtime, h, wrist)
        if sample is None:
            return False
        if t != 8:
            if t == 5 and defect == "reused":
                sample.time_s = history[0].time_s
            if t == 5 and defect == "no_full_cell":
                sample.faces = tuple(replace(face, sparse=True, edges=()) for face in sample.faces)
            history.append(FaceExposure(sample.step, sample.time_s, sample.faces))
            continue
        mask = np.zeros_like(h.robot_mask)
        match_faces(sample, history[::-1], mask)
        assert not mask[24, 22]  # unobserved or independently occupied pixel beyond the measured strip
        if defect is None:
            current = next(f for f in sample.faces if (f.rc == x).all(1).any())
            j = np.flatnonzero((current.rc == x).all(1))[0]
            assert history[0].faces[0].validate(current)[j]
            assert not history[1].faces[0].validate(current)[j]
        return bool(mask[x])


def test_reciprocal_measured_strip_on_a_moving_silhouette():
    assert _case()


@pytest.mark.parametrize("defect", [
    "first_resampled", "first_missing", "first_neighbor", "first_wall", "second_missing", "foreground", "behind_1mm",
    "same_color", "same_color_wall", "masked", "missing_next", "one_neighbor", "depth_edge",
    "not_centered", "unknown", "no_return", "strip", "neighbor_wall", "current_behind", "current_front",
    "current_unknown", "current_close", "wrist_disproves", "baseline", "reused", "no_full_cell",
])
def test_incomplete_rays_and_other_surfaces_remain_occupied(defect):
    assert not _case(defect)
