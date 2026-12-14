"""Run the same physical scenes at two rates, including movement smaller than a tick threshold."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from reham.world.dynamics import MotionEvidence


def pose(x=0., yaw=0., pivot=None):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
    if pivot is not None:
        T[:3, 3] = pivot - T[:3, :3] @ pivot
    T[0, 3] += x
    return T


@pytest.mark.parametrize("hz", (15, 20))
def test_exact_twelve_mm_boundary_and_abrupt_stop(hz):
    evidence = MotionEvidence()
    period = round(.2 * hz) / hz
    statuses = []
    for i in range(7):
        t = i * period
        T = pose(.060 * min(.6, t))
        statuses.append(evidence.sample(t, T))
        if i == 1:
            assert evidence.reason == "strong_residual"
        assert evidence.sample(t, pose(.3)) == statuses[-1]
    assert statuses == ["unknown", "moving", "moving", "moving", "moving", "stationary", "stationary"]
    assert evidence.stable_s == pytest.approx(.6)


@pytest.mark.parametrize("hz", (15, 20))
@pytest.mark.parametrize("speed,yaw", ((.005, 0.), (0., 2.5)))
def test_slow_drift_does_not_look_stationary_at_high_frame_rates(hz, speed, yaw):
    evidence = MotionEvidence()
    pivot = np.array([.3, .2, .8])
    states = []
    for tick in range(round(1.2 * hz) + 1):
        t = tick / hz
        states.append(evidence.sample(t, pose(speed * t, yaw * t, pivot), pivot))
    assert states[0] == "unknown"
    assert "stationary" not in states
    assert "suspect" in states and states[-1] == "moving"
    assert evidence.reason == "consistent_drift"


def test_loss_does_not_convert_old_motion_into_a_fresh_or_static_observation():
    e = MotionEvidence()
    e.sample(0., pose())
    assert e.sample(.2, pose(.02)) == "moving"
    e.missing(.6)
    assert e.t == .2 and e.horizon_s == 0.
    assert e.sample(.4, pose(.04)) == "lost"
    assert e.sample(.8, pose(.04)) == "unknown"
    assert e.reason == "reacquired" and e.horizon_s == .4
    assert e.sample(1., pose(.04)) == "unknown"
    assert e.sample(1.2, pose(.04)) == "stationary"
    assert e.sample(3., pose(.04)) == "unknown"


def test_contact_motion_and_synchronous_path_conflict():
    e = MotionEvidence()
    e.sample(0., pose())
    assert e.sample(.2, pose(.03), contact=True) == "contact"
    assert e.reason == "hand_driven"
    assert e.sample(.4, pose(.06)) == "moving"
    assert e.sample(.4, pose(.06), conflict=True) == "suspect"
    assert e.reason == "path_conflict" and e.horizon_s == .4
    with pytest.raises(ValueError):
        e.sample(.3, pose())
    with pytest.raises(ValueError):
        e.missing(float("nan"))


def test_calibrated_noise_and_duplicate_views_cannot_simulate_a_quiet_window():
    e = MotionEvidence()
    for i in range(10):
        assert e.sample(.0, pose(i * .02)) == "unknown"
    assert e.sample(.2, pose(.012), sigma=.006) == "suspect"
    assert e.sample(.4, pose(.0), sigma=.006) == "suspect"
    assert e.sample(.6, pose(.0001)) == "suspect"
    assert e.sample(.8, pose(-.0001)) == "stationary"
