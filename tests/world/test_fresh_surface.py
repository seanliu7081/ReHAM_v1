"""Fresh occupancy is evidence at the measured coordinates, not at an old sample."""
from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest

from reham.execution.material import MaterialRuntime
from reham.perception.frames import Frame
from reham.world.scene import FREE, OCC, NearField, SceneMap
from scipy.spatial import cKDTree


def returns(x_mm):
    return np.array([[x_mm, y, 45.1] for y in [15.2, 45.2, 75.2]]) / 1000.


def scene_map():
    return SceneMap(np.zeros(3), np.full(3, .1), res=.01)


@pytest.mark.parametrize("representative,latest,confirmed", [
    (15.1, 17.8, False),  # representative 5.9 mm away, actual latest 8.6 mm away
    (17.8, 15.1, False),  # new return on target, collision representation too far
    (15.1, 15.15, True),
])
def test_neither_old_nor_recent_positions_alone_allow_retiring_guard(representative, latest, confirmed):
    scene = scene_map()
    scene.add_surface(returns(representative), step=1)
    scene.add_surface(returns(latest), step=2)
    events = []
    body = SimpleNamespace(collision_points=returns(9.2), settled_map_step=None)
    hand = SimpleNamespace(rb=SimpleNamespace(steps=2), scene=scene, log=lambda name, **kw: events.append(name))
    world = SimpleNamespace(h=hand, now=.1, tracks={"a": body}, stationary_tracks=lambda step: {"a"}, _track_epoch=0)
    MaterialRuntime.confirm_stationary_map(world, {"a"}, 2)
    assert (body.settled_map_step == 2) == confirmed
    assert events == (["stationary_surface"] if confirmed else [])
    assert world._track_epoch == int(confirmed)


@pytest.mark.parametrize("order", list(permutations([15.1, 16.1, 17.8])))
def test_third_camera_and_repeated_views_cannot_hide_a_conflict(order):
    scene = scene_map()
    for x in (*order, order[0], 15.1):
        scene.add_surface(returns(x), step=2)
    scene.add_surface(returns(15.2), step=1)  # out of order
    samples = scene.surface_samples(np.arange(3))
    assert len(scene.cloud) == 3
    for i in range(3):
        assert sorted(samples.xyz[(samples.row == i) & (samples.step == 2), 0]) == pytest.approx([.0151, .0161, .0178])
    np.testing.assert_array_equal(np.sort(samples.step), [1] * 3 + [2] * 9)
    np.testing.assert_array_equal(scene.cloud_first_step, [1] * 3)
    assert not scene.clear_box(np.eye(3), np.zeros(3), scene.lo, scene.hi, 0., returns(11.2), max_step=2)
    near = NearField(lambda: scene, {})
    d = near.distance(returns(17.8), unknown=False, opening_surface=(1, cKDTree(returns(15.1))))
    assert np.all(d < .001)
    # With direct evidence for the entire sample, transfer is allowed.
    measured = np.concatenate([returns(x) for x in order])
    assert scene.clear_box(np.eye(3), np.zeros(3), scene.lo, scene.hi, 0., measured, max_step=2) == 3


def test_selective_deletion_keeps_history_aligned_and_older_exposure_cannot_refresh():
    scene = scene_map()
    scene.add_surface(returns(15.1), step=4)
    scene.add_surface(returns(17.8), step=8)
    scene.add_surface(returns(15.5), step=6)
    scene.withdraw_surface(np.array([False, True, False]))
    np.testing.assert_array_equal(scene.cloud_last_xyz, returns(17.8)[[0, 2]])
    assert scene.clear_box(np.eye(3), np.zeros(3), scene.lo, scene.hi, 0.,
                           np.vstack((returns(15.1)[0], returns(17.8)[0])), max_step=8) == 1
    scene.add_surface(returns(15.9)[1:], step=7)
    np.testing.assert_array_equal(scene.cloud_last_step, [7, 8])
    np.testing.assert_array_equal(scene.cloud_first_step, [7, 4])
    np.testing.assert_array_equal(scene.cloud_last_xyz, [returns(15.9)[1], returns(17.8)[2]])


@pytest.mark.parametrize("full", [False, True])
def test_through_ray_cannot_retire_a_second_masked_observation(full):
    scene = scene_map()
    a, b = returns(15.1)[:1], returns(17.8)[:1]
    scene.add_surface(a, step=1)
    scene.add_surface(b, step=2)
    cell = tuple(scene.index(a)[0])
    T = np.eye(4)
    T[:2, 3] = a[0, :2]
    K = np.array([[120., 0., 16.5], [0., 120., 16.5], [0., 0., 1.]])
    for step, expected in [(3, OCC), (4, FREE)]:
        frame = Frame("head", np.zeros((32, 32, 3), np.uint8), np.full((32, 32), .08), K, T,
                      np.zeros((32, 32), bool), step, np.zeros(9))
        if step == 3:
            x, y = frame.project(b)[0][0].astype(int)
            frame.robot_mask[y, x] = True
        if full:
            scene.integrate(frame)
            scene.merge_cloud()
        else:
            scene.clear_disproved_near([frame], a, .01)
        assert scene.state[cell] == expected


def test_nearest_return_with_distant_representative_does_not_hide_a_valid_bin():
    scene = scene_map()
    # The nearest measurement is 5.90 mm away, but its map point is 8.60 mm away.
    scene.add_surface(returns(17.8), step=1)
    scene.add_surface(returns(15.1), step=2)
    # A separate bin provides both measurement and map coverage at 5.95 mm.
    valid = returns(3.25)
    scene.add_surface(valid, step=2)
    body = SimpleNamespace(collision_points=returns(9.2), settled_map_step=None)
    hand = SimpleNamespace(rb=SimpleNamespace(steps=2), scene=scene, log=lambda *args, **kw: None)
    world = SimpleNamespace(h=hand, now=.1, tracks={"a": body}, stationary_tracks=lambda step: {"a"}, _track_epoch=0)

    MaterialRuntime.confirm_stationary_map(world, {"a"}, 2)

    assert body.settled_map_step == 2
    assert len(body.pre_motion_pts) == 3
    np.testing.assert_allclose(cKDTree(body.pre_motion_pts).query(valid)[0], 0., atol=1.e-12)


@pytest.mark.parametrize("order", list(permutations([1, 2, 3])))
def test_repeated_position_does_not_erase_independent_intermediate_surface(order):
    scene = scene_map()
    direct, separate = returns(15.1), returns(17.8)
    for step in order:
        scene.add_surface(separate if step == 2 else direct, step=step)
    seen = scene.surface_samples(np.arange(3))
    assert len(scene.cloud) == 3 and len(seen.xyz) == 6
    np.testing.assert_allclose(cKDTree(seen.xyz[seen.step == 2]).query(separate)[0], 0.)
    np.testing.assert_allclose(cKDTree(seen.xyz[seen.step == 3]).query(direct)[0], 0.)
    for kind, step in (("grasp_surface", 3), ("opening_surface", 1)):
        near = NearField(lambda: scene, {})
        distance = near.distance(separate, unknown=False, **{kind: (step, cKDTree(direct))})
        assert np.all(distance < .001)
    assert not scene.clear_box(np.eye(3), np.zeros(3), scene.lo, scene.hi, 0., direct, max_step=3)
    assert scene.clear_box(np.eye(3), np.zeros(3), scene.lo, scene.hi, 0.,
                           np.vstack((separate, direct)), max_step=3) == 3


@pytest.mark.parametrize("measured", [15.1, 16.45, 17.8])
def test_a_single_grasp_ray_cannot_own_two_distinct_views_of_one_bin(measured):
    scene = scene_map()
    for x in (15.1, 17.8):
        scene.add_surface(returns(x), step=2)
    assert not scene.clear_box(np.eye(3), np.zeros(3), scene.lo, scene.hi, 0., returns(measured), max_step=2)


def test_scalar_sampling_matches_lexicographic_reference_across_occupancy_faces():
    scene = SceneMap([-.2, -.2, -.1], [.2, .2, .3], res=.01)
    rng = np.random.default_rng(7)
    points = rng.uniform(scene.lo, scene.hi, size=(20000, 3))
    faces = np.array([[-.1001, -.015, .02], [-.0999, -.015, .02]])
    points = np.concatenate((faces, points, points[::2], points[::2] + .000001))
    _, take = np.unique(np.floor(points / .003).astype(np.int64), axis=0, return_index=True)
    cells = np.ravel_multi_index(scene.index(points).T, scene.shape)
    occupied, first = np.unique(cells, return_index=True)
    required = first[~np.isin(occupied, cells[take])]
    np.testing.assert_array_equal(scene._downsample_cloud(points), points[np.r_[take, required]])
    assert scene._downsample_cloud(points[:0]).shape == (0, 3)
