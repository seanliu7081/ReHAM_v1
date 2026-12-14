"""Sparse, grazing-angle observations need real rays and independent motion."""

import numpy as np
import pytest

from reham.execution.grasp_map import _MovingReturns
from test_transfer_sampling import rig


def sparse(pair, step, z, case="supported"):
    head, wrist = pair(step, z)
    # Two strips have a common row but no complete 2x2 cell. Adjacent
    # columns are separated by about 6 mm in material space.
    rows = np.r_[np.arange(12, 21), np.arange(20, 29)]
    cols = np.repeat([21, 22], 9)
    head.robot_mask.fill(True)
    head.robot_mask[rows, cols] = False
    if case == "collinear":
        head.robot_mask[:, 22] = True
        head.robot_mask[21:29, 21] = False
    elif case == "thin":
        head.robot_mask[21:, 22] = True
        head.robot_mask[21:29, 21] = False
    elif case == "disconnected":
        head.robot_mask[20, 21] = True
    elif case == "fold":
        # The second strip is a different plane joined at the candidate corner.
        head.depth[20:29, 22] -= .00025*np.arange(9)
    elif case == "corner":
        head.depth[20, 22] -= .001
    elif case == "neighbor":
        head.depth[20:29, 22] -= .001
    elif case == "thin_spur":
        head.robot_mask[:, 22] = True
        head.robot_mask[21:29, 21] = False
        head.robot_mask[20:22, 22] = False
    elif case == "new_color":
        head.rgb[20:29, 22] = [150, 185, 205]
    elif case == "peer_free":
        wrist.depth[:] = .68
    elif case == "not_material":
        head.rgb[12:21, 21] = [150, 185, 205]
    return head, wrist


@pytest.mark.parametrize("case", [
    "supported", "single_history", "repeated_time", "short_baseline", "no_free_ray",
    "collinear", "thin", "thin_spur", "disconnected", "fold", "corner", "neighbor",
    "new_color", "peer_free", "not_material", "new_wall", "missing_now",
])
def test_two_sparse_history_samples_corroborate_only_a_real_current_ray(case):
    rt, pair, _ = rig()
    target = 24, 22
    before = pair(1, .65)
    if case == "no_free_ray":
        before[0].depth[target] = .5
    evidence = rt.grasp_map
    evidence.remember_background(*before)
    first = sparse(pair, 4, .475, case)
    rt.last_head = first[0]
    evidence.held.remember(rt, first[0])
    evidence.remember_transfer(rt, *first)
    if case != "single_history":
        second = sparse(pair, 5, .48 if case == "short_baseline" else .49)
        if case == "repeated_time":
            second[0].t_phys_s = second[1].t_phys_s = .2
        rt.after_step()
    head, wrist = pair(8, .5)
    if case == "missing_now":
        head.robot_mask[target] = True
    if case == "new_wall":
        head.depth[target] -= .001
    # The edge pixel cannot be confirmed directly from the original model.
    observation = _MovingReturns.measure(rt, head, wrist)
    assert observation is not None and not (observation.rc == target).all(1).any()
    mask = evidence._grasp_transfer_mask(rt, head, wrist)
    assert bool(mask is not None and mask[target]) == (case == "supported")
    if case == "supported":
        assert not mask[24, 23]  # adjacent, matching colour but no historical ray


@pytest.mark.parametrize("case", ["collinear", "thin", "thin_spur", "disconnected", "fold", "corner"])
def test_a_line_or_a_depth_discontinuity_cannot_nominate_a_sparse_face(case):
    rt, pair, _ = rig()
    observation = _MovingReturns.measure(rt, *sparse(pair, 4, .475, case))
    assert observation is None or not observation.faces


def test_two_parallel_same_color_strips_do_not_prove_a_tilted_material_face():
    # One horizontal surface is 1 mm in front of the other in every frame.
    # Their two measured lines fit a plane whose normals even agree within
    # the usual cosine tolerance. Each proposal therefore needs a separate
    # exposure with complete raster cells before it can count as ownership.
    rt, pair, _ = rig()
    evidence = rt.grasp_map
    evidence.remember_background(*pair(1, .65))
    for step, z in ((4, .475), (5, .49), (8, .5)):
        head, wrist = sparse(pair, step, z, "neighbor")
        if step == 4:
            evidence.held.remember(rt, head)
        if step < 8:
            evidence.remember_transfer(rt, head, wrist)
    current = _MovingReturns.measure(rt, head, wrist).faces[0]
    target = np.flatnonzero((current.rc == [24, 22]).all(1))[0]
    assert current.sparse and len(evidence._transfer) == 2
    for past in evidence._transfer:
        assert past.faces[0].sparse and past.faces[0].validate(current)[target]
    mask = evidence._grasp_transfer_mask(rt, head, wrist)
    assert mask is None or not mask[24, 22]
