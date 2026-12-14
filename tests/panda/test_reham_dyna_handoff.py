from types import SimpleNamespace

import numpy as np
import pytest

from .test_reham_dyna_intercept import FlightProbe

from .material_rig import PandaRuntime
from reham.execution.intercept import InterceptScheduler
from reham.world.tracker import SE3_POSE, TrackedAnchor


TRANSIT = {"object": "container", "candidates": [{"profile": "transit", "skill": "move_to_pose", "anchor_id": "box"}]}
LOWER = {"object": "container", "candidates": [{"profile": "contact", "skill": "move_relative", "xyz_m": [0, 0, -.02]}]}


def station():
    measured = np.array([.012, 0., 0.])  # Inside native settle tolerance but outside the 10 mm handoff.
    anchor = TrackedAnchor("box", state=SE3_POSE, ever_moved=True, points=np.zeros((1, 3)))
    robot = SimpleNamespace(steps=16, realtime_factor=0., q=lambda: np.zeros(9), joint_vel=lambda: np.zeros(9),
                            eef_pose=lambda: (np.eye(3), measured.copy()), compensate=lambda *args: 0)
    submitted = []
    tm = FlightProbe(execute=lambda *args: submitted.append(robot.steps), move=lambda *args: None,
                         cfg={"q_tol": .02})
    h = SimpleNamespace(rb=robot, tm=tm, held=None, dyna_parts={"reloc", "twist", "cert4d", "replan"},
                        ex=SimpleNamespace(), checker=SimpleNamespace(), log=lambda *a, **kw: None)
    rt = PandaRuntime(h)
    rt.frame, rt.tracker = anchor, SimpleNamespace(anchors={"box": anchor})
    rt.binding = np.eye(4), np.zeros(3), np.eye(3)
    rt.sync = lambda force=False: setattr(anchor, "current_time", rt.now)
    rt.record_interruption = lambda result: None
    timed = SimpleNamespace(t=np.array([0., .05]), q=np.zeros((2, 7)), p=np.zeros((2, 3)),
                            R=np.tile(np.eye(3), (2, 1, 1)), tube=np.full(2, .02))
    req = SimpleNamespace(request_id="T", start_q=np.zeros(7))

    def native(goals, name):
        tm.submit(req, SimpleNamespace(timed=timed, standoff=0.), None, -1., .04)
        return True, "arrived", {"candidate": 0}

    scheduler = InterceptScheduler(rt)
    # This fixture supplies already checked paths to isolate handoff correction.
    scheduler._launch_certificate = lambda *args: rt.now
    scheduler._preview = lambda *args: None

    def transit(following):
        ok, why, detail = scheduler.transit(native, [(0, np.eye(3), np.zeros(3))], "container", following=following)
        result = dict(detail, ok=ok, reason=why)
        rt.record_segment(None, TRANSIT, result)
        return result
    return rt, robot, measured, submitted, transit


@pytest.mark.parametrize("following", [[], [TRANSIT]])
def test_finished_flight_preserves_measured_handoff_for_a_later_contract(following):
    rt, robot, measured, flights, transit = station()
    result = transit(following)
    assert result["ok"] and result["reason"] == "trajectory_complete_handoff_pending"
    assert not result["handoff_ok"] and result["position_error_m"] == pytest.approx(.012)
    assert flights == [16] and rt.handoff[0] == "box"
    robot.steps += 17
    # An explicitly bound next contact may specify a different physical goal.
    # A correction must target the transit's original nominal position.
    incoming = np.eye(4), np.array([0., 0., -.065]), np.eye(3)
    rt.binding = incoming
    goals = []
    def refuse(targets, name, *, next_segment):
        assert next_segment is LOWER
        goals.extend(targets)
        return False, "no_path", {}
    refused = rt.recheck_handoff(SimpleNamespace(_transit=refuse), LOWER, [])
    assert not refused["ok"] and refused["actions"] == 0 and rt.handoff is not None
    assert rt.binding is incoming and rt.frame.current_time == rt.now
    np.testing.assert_allclose(goals[0][2], [0., 0., 0.])

    def correct(targets, name, *, next_segment):
        assert next_segment is LOWER
        assert rt.following == [LOWER]
        robot.steps += 2
        measured[:] = targets[0][2]
        rt.sync(force=True)
        return True, "arrived", dict(handoff_ok=True, anchor_id="box", standoff_rotation=np.eye(3),
                                     standoff_target_m=measured, nominal_pose_m=measured)
    assert rt.recheck_handoff(SimpleNamespace(_transit=correct), LOWER, []) is None
    assert rt.binding is incoming and rt.handoff[1] == robot.steps
    rt.record_segment(None, LOWER, dict(candidate=0, ok=True))
    assert rt.handoff is None and rt.standoff is not None


def test_contact_in_same_contract_requires_handoff_within_two_corrections():
    _, _, _, flights, transit = station()
    result = transit([LOWER])
    assert not result["ok"] and not result["handoff_ok"] and result["reason"] == "handoff_reobserve"
    assert len(flights) == 3  # Initial flight and its two permitted corrections.


def test_interrupted_flight_cannot_authorize_contact_at_a_previously_visited_pose():
    rt, robot, measured, _, transit = station()
    transit([])
    previous = rt.handoff
    rt.record_segment(None, TRANSIT, dict(ok=False, reason="no_path", actions=0))
    assert rt.handoff is previous
    measured[:] = 0.  # Even exact agreement with the abandoned previous waypoint is insufficient.
    rt.record_segment(None, TRANSIT, dict(ok=False, reason="dynamic_stop", actions=3))
    refusal = rt.recheck_handoff(None, LOWER, [])
    assert refusal["interrupted_transit"] and refusal["actions"] == 0 and rt.standoff is None
    assert transit([])["handoff_ok"]  # Newly authorized transit clears the interruption.
    assert rt.recheck_handoff(None, LOWER, []) is None


def test_new_observation_or_certified_correction_is_required_before_contact():
    rt, robot, _, _, transit = station()
    transit([])
    robot.steps += 4
    rt.sync = lambda **kwargs: None  # Neither camera supplied a more recent pose.
    assert rt.recheck_handoff(None, LOWER, [])["reason"] == "anchor_tracking_lost"
    rt.sync = lambda **kwargs: setattr(rt.frame, "current_time", rt.now)
    def stopped(goals, name, *, next_segment):
        assert next_segment is LOWER
        robot.steps += 3
        return False, "anchor_jump", {}
    result = rt.recheck_handoff(SimpleNamespace(_transit=stopped), LOWER, [])
    assert result["reason"] == "anchor_jump" and result["actions"] == 3
    assert rt.recheck_handoff(None, LOWER, [])["interrupted_transit"]
