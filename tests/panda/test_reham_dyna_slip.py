from types import SimpleNamespace

import numpy as np

from reham.execution.slip import _material_distance, verify_grasp_shape


def test_displaced_or_differently_colored_sample_keeps_the_surface_unconfirmed():
    x, y = np.mgrid[:9, :9] * .001
    surface = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    pigment = np.tile([.2, .35, .45], (len(surface), 1))
    dense = surface, pigment
    observed = surface[::10].copy()
    colors = pigment[::10].copy()
    observed[:, 2] = .0034
    assert np.isclose(_material_distance(observed, colors, dense), .0034)
    observed[-1, 2] = .00401
    assert _material_distance(observed, colors, dense) is None
    observed[-1, 2] = .0034
    colors[-1] = [.48, .27, .25]
    assert _material_distance(observed, colors, dense) is None


def test_grasp_shape_registration_requires_prior_observations_of_the_held_material():
    empty = SimpleNamespace(motion=SimpleNamespace(close_pose=None))
    assert verify_grasp_shape(empty, None, None, None, None, None, None, None) is None
