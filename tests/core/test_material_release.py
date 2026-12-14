"""A lift can begin before a transit has assigned an object ID."""
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from reham.execution.material import MaterialRuntime
from reham.execution.grip import companion_returns
from reham.execution.motion import attached_exclusion
from reham.execution.observation import LoadObservation
from reham.execution.payload import PayloadOwner, PayloadReleaseMachine, release_command
from reham.execution.tracked_motion import MaterialMotion
from reham.perception.frames import Frame


class Drive(PayloadOwner, LoadObservation):
    def _detach(self):
        return self._clear_payload()


class Manipulator(MaterialMotion, Drive):
    @release_command
    def drive(self, action, *, accept):
        if not accept:
            return False, "refused"
        self.rb.steps += 1
        self._accept_gripper(action["gripper"], "sample", self.rb.eef_pose())
        return True, "stable_gap"


def test_acquisition_requires_same_material_and_independent_synchronized_rays():
    from dataclasses import replace

    k = np.array([[150., 0., 14.], [0., 150., 14.], [0., 0., 1.]])
    rgb = np.zeros((28, 28, 3), np.uint8)
    rgb[:] = [92, 55, 21]
    d = np.full((28, 28), .3)
    source = Frame("source", rgb, d, k, np.eye(4), np.zeros_like(d, bool), 8, np.zeros(9), dt_s=.05)
    mask = np.zeros_like(d, bool)
    mask[7:21, 11:23] = True
    side = np.eye(4)
    side[0, 3] = .011
    wrist = replace(source, name="wrist", T_wc=side, meta={})
    good = companion_returns(source, mask, [source, wrist], .05)
    assert len(good) > 50
    np.testing.assert_allclose(cKDTree(wrist.backproject()[0]).query(good)[0], 0.)
    assert np.min(cKDTree(source.backproject()[0]).query(good)[0]) > .0005
    for invalid in (replace(wrist, step=9), replace(wrist, t_phys_s=.39),
                    replace(wrist, q=np.ones(9)), replace(wrist, T_wc=np.eye(4)),
                    replace(wrist, depth=d - .0025), replace(wrist, rgb=rgb[:, :, ::-1]),
                    replace(wrist, robot_mask=np.ones_like(d, bool)),
                    replace(wrist, meta={"edge_mask": np.ones_like(d, bool)}),
                    replace(wrist, meta={"dynamic_mask": np.ones_like(d, bool)})):
        assert not len(companion_returns(source, mask, [invalid], .05))


def test_load_needs_an_ack_and_separate_time_consistent_measurements():
    m = PayloadReleaseMachine()
    samples = np.eye(3) * .009
    assert not m.secure_material(samples, samples, 6)
    m.commit("close", 6)
    assert not m.secure_material(samples, samples, 5)
    for bad in (samples[:1], samples * np.nan, samples.ravel(), np.zeros((10, 3))):
        assert not m.secure_material(bad, samples, 6)
        assert m.state == "CLOSING" and m.measured_load is None
    assert not m.secure_material(samples, np.full((2, 3), np.inf), 6)
    assert m.secure_material(samples, samples, 6)
    assert m.state == "HELD"
    assert not m.secure_material(samples, samples, 7)


def test_pre_transit_load_guards_until_observed_separation():
    events = []
    pose = np.eye(3), np.array([0., 0., .2])
    robot = SimpleNamespace(steps=5, q=lambda: np.zeros(9), eef_pose=lambda: pose, finger_opening=lambda: .018)
    h = SimpleNamespace(rb=robot, checker=SimpleNamespace(attached=None), held=None,
                        log=lambda event, **kw: events.append((event, kw)))
    m = Manipulator()
    m.h, m.rb, m.gap_floor, m.gaps = h, robot, None, []
    rt = m.runtime = MaterialRuntime(h, dt_s=.05, views=("left", "right"), camera_pair=("left", "right"))
    rt.motion, rt.release_machine = m, m.release_machine
    release = m.release_machine
    m.drive({"skill": "set_gripper", "gripper": "close"}, accept=True)
    sample = np.array([[x, y, 0.] for x in (-.009, .009) for y in np.linspace(-.005, .005, 4)])
    guard = rt.payload_local = np.vstack((sample, [[0., .04, 0.]]))
    assert release.secure_material(sample, guard, 6)
    release.grasp_surface = (5, cKDTree(sample + pose[1]))
    bound = m._contact_checker().attached
    assert h.checker.attached is None and bound is release.measured_load
    assert attached_exclusion(bound) == ()
    assert release.self_surfaces(bound) == {"grasp_surface": release.grasp_surface}
    assert not release.self_surfaces(None)
    np.testing.assert_equal(rt.observed_payload_points(), pose[1] + bound.model_site)
    assert len(bound.model_site) == len(sample) and len(bound.pts_site) > len(sample)
    opening = {"skill": "set_gripper", "gripper": "open"}
    assert not m.drive(opening, accept=False)[0]
    assert release.state == "HELD" and release.last_committed == "close"
    assert release.last_intent == "open" and release.measured_load is bound
    assert m.drive(opening, accept=True)[0]
    assert release.state == "RELEASE_UNCONFIRMED" and release.last_committed_step == 7
    assert not m._attach("sample")
    m._detach()
    assert m._contact_checker().attached is bound
    K = np.array([[80., 0., 16.], [0., 80., 16.], [0., 0., 1.]])
    for step, masked in ((6, False), (7, True), (8, False)):
        frame = Frame("left", np.zeros((32, 32, 3), np.uint8), np.full((32, 32), .32), K, np.eye(4),
                      np.full((32, 32), masked), step, robot.q())
        robot.steps = max(robot.steps, step)
        m._observe_opening([frame], *pose, .075, True)
        if step < 8:
            assert release.pending and m._contact_checker().attached is bound
            assert rt.payload_local is guard
    assert release.state == "EMPTY" and release.evidence_step == 8
    assert m._contact_checker().attached is rt.payload_local is release.grasp_surface is None
    assert [row["source"] for kind, row in events if kind == "payload_evidence"] == [
        "actuator_ack", "actuator_ack", "open_end", "observed_separation"]
