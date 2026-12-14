from types import SimpleNamespace

import numpy as np

from reham.execution.window import departure_evidence, passed_window
from reham.robots.panda.sim_iface import Frame, HEAD_CAMERA


def evidence(depth=0.7, covered=False, reverse=False, far=False, *, hz=20, name=HEAD_CAMERA, mismatch=False):
    K = np.array([[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1.0]])

    def camera(step, d):
        return Frame(
            "other" if mismatch and step > hz else name,
            np.zeros((100, 100, 3), np.uint8),
            np.full((100, 100), d, np.float32),
            K,
            np.eye(4),
            np.full((100, 100), covered),
            step,
            np.zeros(9), dt_s=1./hz,
        )

    poses = {}
    for i, x in enumerate(np.linspace(0.15, 0.239, 6)):
        T = np.eye(4)
        T[0, 3] = x
        poses[i * (hz // 5)] = T
    if reverse:
        poses[4*(hz // 5)][0, 3] = 0.40
    yy, xx = np.meshgrid(np.linspace(-0.02, 0.02, 10), np.linspace(0.229, 0.249, 10))
    live = np.column_stack((xx.ravel(), yy.ravel(), np.full(100, 0.50)))
    if far:
        live[:, 0] -= 0.15
    a = SimpleNamespace(
        _frame=camera(hz, 0.5),
        ever_moved=True,
        live_points=live,
        _poses=poses,
        _origin=np.array([0.0, 0.0, 0.50]),
        current_time=1.0,
        position_sigma=0.0005,
    )
    obs = [camera(k, depth) for k in range(hz + hz // 5, 5 * hz + 1, hz // 5)]
    return departure_evidence(a, obs, ([-0.5, -0.5, 0], [0.4, 0.5, 1.0]))


def test_current_pass_requires_a_clear_exit_and_outward_window_crossing():
    proof = evidence()
    assert proof and passed_window(proof, 5.0)
    assert not passed_window(proof, 1.7)
    assert not evidence(depth=0.49)
    assert not evidence(covered=True)
    assert not evidence(reverse=True)
    assert not evidence(far=True)


def test_passage_evidence_preserves_physical_time_across_frame_rates_and_requires_one_sensor():
    first = evidence(hz=15, name="rgb_front")
    second = evidence(hz=20, name="fixed")
    assert first["last_step"] != second["last_step"]
    for k in ("last_time_s", "end_time_s", "speed_lower_m_s"):
        assert np.isclose(first[k], second[k])
    for now in (1.3, 2., 4., 6., 25.):
        assert passed_window(first, now) == passed_window(second, now)
    assert evidence(hz=15, mismatch=True) is None
