"""All callers share the same timestamp and free-ray obligations."""
from dataclasses import replace

import numpy as np
import pytest

from reham.robots.droid.droid_sim import Frame
from reham.world.scene import SceneMap
from reham.world.scene import FREE, OCC, UNKNOWN
from reham.robots.droid.reham import ReHAMHarness


def scene_rig():
    h = ReHAMHarness.__new__(ReHAMHarness)
    scene = h.scene = SceneMap([-.08, -.08, .1], [.08, .08, .32], res=.01)
    scene.robot_zone = (0., 0., .06, .11, .29)
    h.free_mem = np.ones(scene.shape, bool)
    h.log = lambda *args, **kwargs: None
    return h, scene


def frame(step, depth, masked=False):
    K = np.array([[65., 0., 16.], [0., 65., 16.], [0., 0., 1.]])
    return Frame("left", np.zeros((32, 32, 3), np.uint8), np.full((32, 32), depth), K, np.eye(4),
                 np.full((32, 32), masked), step, np.zeros(9))


def lifted_views():
    first, second = frame(5, .275), frame(5, .27)
    second.T_wc[0, 3] = .012
    return first, replace(second, name="right")


def test_intermediate_views_can_retire_exact_returns_without_retiring_other_material():
    from scipy.spatial import cKDTree
    from reham.world.scene import NearField, ObjectModel
    _, scene = scene_rig()
    old, newer, labelled, fixture, edge = np.array([[x, .005, .205] for x in (-.032, -.015, .005, .025, .038)])
    # The final witness lies in the same occupancy cell as the acquired edge.
    neighbor = edge - [.006, 0., 0.]
    obj = ObjectModel(7, "control", "control", "obstacle", .1)
    obj.set_points(fixture[None])
    scene.add_surface([old, newer, labelled, fixture, edge, neighbor], step=2)
    scene.add_surface([newer], step=4)
    scene.label[tuple(scene.index(labelled))] = 4
    near = NearField(lambda: scene, {7: obj})
    source = (3, cKDTree([old, newer, labelled, fixture, edge, neighbor + [.00002, 0., 0.]]))
    before = scene.cloud_version
    assert near.reconcile_grasp_source(source, *lifted_views(), .05) == 2
    assert scene.cloud_version > before
    assert scene.state[tuple(scene.index(old))] == FREE
    for point in (labelled, newer, fixture, neighbor):
        assert np.any(np.all(scene.cloud == point, axis=1))
        assert scene.state[tuple(scene.index(point))] == OCC
    assert np.all(cKDTree(scene.cloud).query([old, edge])[0] > .001)
    scene.add_surface([old], step=6)
    assert near.reconcile_grasp_source(source, *lifted_views(), .05) == 0
    assert scene.state[tuple(scene.index(old))] == OCC


@pytest.mark.parametrize("problem", [
    "same_ray", "old", "stale_map", "unsynchronized", "q", "robot", "occluder", "missing",
    "edge_mask", "held_mask", "dynamic_mask", "cell",
])
def test_one_clear_ray_cannot_remove_an_acquired_surface(problem):
    from scipy.spatial import cKDTree
    from reham.world.scene import NearField
    _, scene = scene_rig()
    old = np.array([.005, .005, .201])
    scene.add_surface([old], step=2)
    first, second = lifted_views()
    if problem == "same_ray":
        second.T_wc[:] = first.T_wc
    elif problem == "old":
        first.step = second.step = 3
    elif problem == "stale_map":
        scene.observation_step = first.step + 1
    elif problem == "unsynchronized":
        second.t_phys_s = .249
    elif problem == "q":
        second.q[2] = .003
    elif problem == "robot":
        second.robot_mask[:] = True
    elif problem == "occluder":
        u, v = second.project([old])[0][0].astype(int)
        second.depth[v + 1, u] = .20
    elif problem == "missing":
        second.depth[:] = np.inf
    elif problem == "cell":
        second.depth[:] = .215  # point is disproved but the cell center lacks the required clearance
    else:
        second.meta[problem] = np.ones_like(second.robot_mask)
    version = scene.version
    near = NearField(lambda: scene, {})
    assert near.reconcile_grasp_source((3, cKDTree([old])), first, second, .05) == 0
    assert scene.version == version
    np.testing.assert_array_equal(scene.cloud, old[None])


def test_held_or_stale_frame_cannot_erase_independent_measurement():
    _, scene = scene_rig()
    wall = np.array([[.005, .005, .205]])
    scene.add_surface(wall, step=7)
    scene.clear_disproved_near([frame(6, .28)], wall, .02)
    scene.integrate(frame(8, .28), extra_mask=np.ones((32, 32), bool))
    scene.merge_cloud()
    np.testing.assert_array_equal(scene.cloud, wall)
    assert scene.state[tuple(scene.index(wall[0]))] == OCC


def test_vacated_payload_requires_a_clear_ray_even_inside_a_prior():
    h, scene = scene_rig()
    old = np.array([.015, .005, .185])
    other = old + [.02, 0., 0.]
    labelled = old - [.03, 0., 0.]
    a, b, c = [tuple(scene.index(p)) for p in (old, other, labelled)]
    scene.add_surface([old, other, labelled], step=2)
    scene.label[c] = 7
    scene.add_surface([other], step=5)
    h._clear_vacated("part", scene.lo, scene.hi, [old, other, labelled], last_step=3)
    h._recall_free()
    scene.finalize()
    assert scene.state[a] == UNKNOWN and scene.vacated_unknown[a] and not h.free_mem[a]
    assert scene.state[b] == scene.state[c] == OCC and scene.label[c] == 7
    assert sorted(scene.cloud_last_step) == [2, 5]
    scene.integrate(frame(6, .28, masked=True))
    scene.finalize()
    assert scene.state[a] == UNKNOWN and scene.vacated_unknown[a]
    scene.integrate(frame(7, .28), confirm_free_rays=True)
    scene.finalize()
    assert scene.state[a] == FREE and not scene.vacated_unknown[a]


def test_measured_fusion_keeps_timestamps_when_only_the_depth_changes():
    _, scene = scene_rig()
    scene.integrate(frame(2, .20))
    scene.integrate(frame(4, .20))
    scene.finalize()
    assert len(scene.cloud) == len(scene.cloud_last_step) == len(scene.cloud_first_step) > 0
    assert np.all(scene.cloud_first_step == 2) and np.all(scene.cloud_last_step == 4)
    scene.integrate(frame(5, .27))
    scene.finalize()
    assert len(scene.cloud) == len(scene.cloud_last_step) > 0
    assert np.all(scene.cloud_last_step[scene.cloud[:,2] > .25] == 5)
    scene.clear_box(np.eye(3), np.zeros(3), scene.lo, scene.hi, 0., scene.cloud,
                    keep_unknown=True, max_step=4)
    assert np.all(scene.cloud_last_step == 5)


def test_pending_payload_excludes_only_newly_reobserved_material_from_its_own_query():
    from scipy.spatial import cKDTree
    from reham.world.scene import NearField, ObjectModel
    _, scene = scene_rig()
    owned, older, independent = np.array([[0., 0., .20], [.015, 0., .20], [.027, 0., .20]])
    other = ObjectModel(7, "fixture", "fixture", "obstacle", .1)
    other.set_points(independent[None])
    scene.add_surface([older], step=2)
    scene.add_surface([owned, independent], step=5)
    scene.finalize()
    measured = (4, cKDTree([owned, older, independent]))
    near = NearField(lambda: scene, {7: other})
    cloud = scene.cloud.copy()
    assert near.distance([owned], unknown=False)[0] < 0.
    protected = near.distance([owned, older, independent], unknown=False, opening_surface=measured)
    assert protected[0] > .003 and protected[1] < 0. and protected[2] < 0.
    np.testing.assert_equal(scene.cloud, cloud)
    assert near.distance([owned], unknown=False)[0] < 0.


def test_measured_load_matches_only_its_own_pre_close_samples():
    from scipy.spatial import cKDTree
    from reham.world.scene import NearField, ObjectModel
    _, scene = scene_rig()
    owned, newer, independent, nearby = points = np.array(
        [[x, .005, .205] for x in (-.036, -.012, .012, .036)])
    other = ObjectModel(7, "fixture", "fixture", "obstacle", .1)
    other.set_points(independent[None])
    scene.add_surface(points, step=3)
    scene.add_surface([newer], step=6)
    scene.finalize()
    source = points.copy()
    source[3, 0] += .0006
    measured = (4, cKDTree(source))
    near = NearField(lambda: scene, {7: other})
    original = scene.cloud.copy()
    assert (near.distance(points, unknown=False) < 0).all()
    guarded = near.distance(points, unknown=False, grasp_surface=measured)
    assert guarded[0] > .003 and (guarded[1:] < 0).all()
    assert (near.distance(points, unknown=False) < 0).all()
    current = near.distance(points, unknown=False, opening_surface=measured)
    assert current[0] < 0 and current[1] < 0  # the later point also has an earlier return
    np.testing.assert_equal(scene.cloud, original)


def test_opening_surface_requires_fresh_unmasked_material():
    from reham.execution.payload import PayloadReleaseMachine
    f = frame(7, .2)
    local = f.backproject()[0][300:350]
    release = PayloadReleaseMachine()
    release.attach()
    release.commit("open", 8)
    release.begin_open(.05, np.eye(3), np.zeros(3))
    release.finish_open()
    release.observe_surface([f], local)
    assert release.opening_surface is None
    release.observe_surface([frame(8, .20, masked=True)], local)
    assert release.opening_surface is None
    release.observe_surface([frame(8, .19)], local)
    assert release.opening_surface is None
    release.observe_surface([frame(8, .20)], local)
    assert release.opening_surface is not None and release.pending
