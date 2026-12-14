from types import SimpleNamespace

import numpy as np
from .servo import jaw_encoder
from scipy.spatial.transform import Rotation

from reham.execution import payload_fit as fit
from reham.geometry import transform_points
from reham.perception.frames import Frame


def test_measured_rigid_consensus_rejects_outliers_and_degenerate_tracks():
    rng = np.random.default_rng(23)
    src = rng.normal(0, .018, (90, 3)) + [.2, .1, .99]
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler('y', 7, degrees=True).as_matrix()
    T[:3, 3] = [-.09, .001, .02]
    dst = transform_points(T, src) + rng.normal(0, .00015, src.shape)
    dst[:20] += .015
    estimate, n, error = fit._consensus(src, dst)
    assert n == 70 and error < .0005
    assert np.linalg.norm(transform_points(estimate, src)-transform_points(T, src), axis=1).max() < .0002
    line = np.column_stack((np.arange(30)*.002, np.zeros((30, 2))))
    assert fit._consensus(line, line+.001) is None


def test_every_surface_sample_requires_independent_material_evidence(monkeypatch):
    size = 80
    K = np.array([[200., 0, 40], [0, 200, 40], [0, 0, 1.]])
    depth = np.ones((size, size))
    robot = np.zeros((size, size), bool)
    q = np.r_[np.zeros(7), .004, 0.]
    colors = np.random.default_rng(12).integers(15, 240, size=(size, size, 3), dtype=np.uint8)
    def camera(name, image, step):
        intrinsics, T = K.copy(), np.eye(4)
        if name == "wrist":
            T[0, 3] = .002
            intrinsics[0, 2] += K[0, 0] * T[0, 3]
        return Frame(name, image, depth, intrinsics, T, robot, step, q, dt_s=.05)

    before = [camera(n, colors, 4) for n in ("head", "wrist")]
    after = [camera(n, np.roll(colors, 3, axis=1), 8) for n in ("head", "wrist")]
    mask = np.zeros((size, size), bool)
    mask[18:57, 15:52] = True
    cloud, coords = before[0].backproject(mask)
    y, x = coords.T
    patch = (y >= 30) & (y < 35) & (x >= 35) & (x < 40)
    reference = cloud[patch]
    T = np.eye(4)
    T[0, 3] = .015
    part = SimpleNamespace(_reference=reference, _colors=colors[y[patch], x[patch]]/255.,
                           points=transform_points(T, reference), _poses={4:np.eye(4)},
                           measured_transform=T, _capture=before[0])
    h = SimpleNamespace(rb=SimpleNamespace(measured_opening=jaw_encoder()), rm=SimpleNamespace(site_pose=lambda q: ([np.eye(3)], [np.zeros(3)])),
                        gripper_geom={'pad_inner_open': .04})
    seeds = cloud[(x >= 18) & (x < 23) & (y >= 32) & (y < 37)]
    point = SimpleNamespace(predict=lambda rgb, click: [(mask, 1.)])
    rt = SimpleNamespace(h=h, tracker=SimpleNamespace(_point=point), grip_template=seeds)
    monkeypatch.setattr(fit, '_pad_seeds', lambda *args: seeds)
    monkeypatch.setattr(fit, '_optical_motion', lambda a,b,k,c: (T,40,.0002) if a.name=='wrist' else None)
    def identify():
        return fit.fit_held_surface(rt, part, before, after, np.eye(3), np.zeros(3), .004)

    evidence = identify()
    assert evidence['supported_samples'] == len(reference)
    part.points = np.vstack((part.points, [.115, .05, 1.]))
    assert identify() is None
    part.points = transform_points(T, reference)
    after[0] = camera("head", colors, 8)
    assert identify() is None


def test_visible_extension_requires_a_measured_path_through_each_pixel():
    K = np.array([[400., 0, 8], [0, 400., 8], [0, 0, 1.]])
    depth = np.ones((16,16))
    robot = np.zeros(depth.shape, bool)
    frame = Frame('head', np.full((16,16,3), 80, np.uint8), depth, K, np.eye(4), robot, 4, np.zeros(9))
    surface, _ = frame.backproject()
    p = surface.reshape((16, 16, 3))
    anchor, nearby = p[7,6][None], p[7,8][None]
    assert fit._visible_extension(frame, anchor, nearby).tolist() == [True]
    robot[7,7] = True
    assert fit._visible_extension(frame, anchor, nearby).tolist() == [False]
    robot[7,7] = False
    depth[7,7] -= .02
    assert fit._visible_extension(frame, anchor, nearby).tolist() == [False]
