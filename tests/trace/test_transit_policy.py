"""One ranked proposal and measured handoff policy, with either drive calibration."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.execution.handoff import Handoff
from reham.execution.contact_brake import finish_contact_motion
from reham.execution.steps import issue_step
from reham.execution.transit import TransitPolicy, compile_ends, contact_target
from reham.world.scene import SceneMap, OCC, FREE
from reham.world.spatial_validity import mark_interaction
from reham.world.tracker import SE3_POSE, TrackedAnchor


def motion_rig(cls=TransitPolicy):
    motion = cls.__new__(cls)
    motion.gripper_command = "open"
    motion._refresh = lambda: None
    motion._attach = lambda name: True
    motion.trace_ladder = {"tube0":.004, "tube_k":.022, "v_min":.05, "guard":{"finger":.005}}
    rb = NS(steps=0, dt_s=.05, grip_cmd=-1., q=lambda: np.r_[np.zeros(7), .04, -.04])
    rb.eef_pose = lambda: (np.eye(3), np.array([0.,0.,-.02]))
    def ik(R, p, q, **kw):
        # Only the first upright pose lacks an IK posture away from limits.
        return np.full((1,7), 2.99 if p[0] == 0. and R[0,0] > 0 else 0.)
    tm = NS(_snapshot=lambda tag: NS(entities={}))
    rm = NS(limits=np.tile([-3.,3.],(9,1)), solve_ik=ik)
    motion.h = NS(rb=rb, held=None, checker=NS(attached=None), rm=rm, tm=tm, log=lambda *a,**kw:None)
    motion.rb = rb
    motion.bridge = NS(pose_wxyz=lambda R,p: [*p,1.,0.,0.,0.])
    return motion


def contact(p):
    return dict(skill="move_to_pose", profile="contact", xyz_m=p, quaternion_wxyz=None)


def test_drive_classes_share_posture_search_and_guarded_handoff():
    pytest.importorskip("mujoco")
    from reham.robots.panda.servo import PandaServo
    from reham.robots.droid.reham import ReHAMMotion
    for fn in ("_transit", "_transit_grip", "_recert_standoff", "_stabilize_grip", "candidate_pose"):
        assert getattr(PandaServo, fn) is getattr(ReHAMMotion, fn) is getattr(TransitPolicy, fn)
    receipts = []
    for cls in (PandaServo, ReHAMMotion):
        motion = motion_rig(cls)
        tm = motion.h.tm
        def move(ends, tag, **kw):
            chosen = next((e for e in ends if e.standoff == (.02,.02)), None)
            if chosen is None:
                return None
            tm.last_end = chosen
            tm.last_executed = NS(), NS(standoff=.02), chosen
            return NS(status="done")
        tm.move = move
        nxt = dict(candidates=[contact([0.,0.,.075])], _candidate_indices=[17])
        ok, why, detail = motion._transit([(5,np.eye(3),np.zeros(3))],None,next_segment=nxt)
        assert ok and why == "arrived" and detail["candidate"] == 5
        assert detail["next_entry"]["eligible_candidate_indices"] == [17]
        assert motion._last_handoff is motion._standoff_relay
        assert motion._last_handoff.valid_for(motion, 17)
        assert not motion._last_handoff.valid_for(motion, 0)
        receipts.append(detail)
    assert receipts[0] == receipts[1]


@pytest.mark.parametrize("with_audit", [False, True])
@pytest.mark.parametrize("phase", ["clock_wait", "retreat", "contact", "gripper"])
def test_both_drives_use_only_confirmed_receipts_for_recert_interaction_and_brake(with_audit, phase):
    pytest.importorskip("mujoco")
    from reham.robots.panda.servo import PandaServo
    from reham.robots.droid.reham import ReHAMMotion

    for cls in (PandaServo, ReHAMMotion):
        motion = motion_rig(cls)
        rb = motion.rb
        rb.step_queue, rb.step_segment_id = 1, "s"
        motion.bridge.site_rotation = lambda quat: np.eye(3)
        motion._contact_checker = lambda: motion.h.checker
        motion._contact_clearances = lambda *args: {}
        motion.h.ex = NS(_stop=lambda *args: "stopped")
        motion.h.cm = object()
        # Deliberately contradictory audit data cannot override the shared ledger.
        if with_audit:
            rb.step_audit = [dict(step_id=1, segment_id="s", pre_status="ok",
                                  phase="clock_wait" if phase != "clock_wait" else "gripper")]

        def refused(*args, **kwargs):
            issue_step(rb, [0.], lambda: None, phase)
            rb.step_ledger.receipts[-1].post_status = "ok"
            return False, "no_path", {}

        motion._transit = refused
        request = dict(candidate=0, requested_pose_wxyz=[0., 0., 0., 1., 0., 0., 0.])
        successor = dict(candidates=[contact([0., 0., .075])])
        ok, why, detail = motion._recert_standoff(dict(object="cup"), successor, request)
        stationary = phase == "clock_wait"
        assert (ok, why) == (stationary, "arrived" if stationary else "no_path")
        check = detail["local_standoff_recert"]
        assert (check["clock_wait_steps"], check["motion_steps"]) == (int(stationary), int(not stationary))

        def evidence():
            grip = dict(id="s", object="cup", candidates=[dict(skill="set_gripper", gripper="close")])
            anchor = dict(xyz_m=[0., 0., 0.])
            result = dict(actions=1, reason="obstacle_clearance", candidate=0)
            mark_interaction(motion, grip, result, {"cup": anchor})
            finish_contact_motion(motion, contact([0., 0., .01]), result, 0)
            return anchor.get("needs_reverify", False), result.get("brake")

        assert evidence() == (phase == "gripper", "stopped" if phase == "contact" else None)
        rb.step_ledger.receipts[-1].interrupted = True
        assert evidence() == (False, None)
        rb.step_ledger.receipts.clear()
        if with_audit:
            rb.step_audit[0]["phase"] = "contact"
        assert evidence() == (False, None)


def test_symmetric_wrist_is_last_and_requires_open_unloaded_hand():
    motion = motion_rig()
    goals = [(5,np.eye(3),np.zeros(3)), (7,np.eye(3),np.ones(3)*.01)]
    def proposals():
        return compile_ends(motion, goals, None, motion.rb.q(), .04, None)
    layers, events = proposals()
    assert [[e.v3_index for e in row] for row in layers] == [[5,5,7,7],[5,5]]
    assert events[0]["candidate"] == 5 and events[0]["upright_ends_before"] == 4
    assert events[0]["flipped_safe_ik"] and events[0]["original_ik_margin_rad"] < .1
    motion.gripper_command = "close"
    assert not proposals()[1]
    motion.gripper_command, motion.h.held = "open", 1
    assert not proposals()[1]


@pytest.mark.parametrize("change", ["anchor", "payload", "deadline", "shift", "missing", "jaw"])
def test_handoff_does_not_extend_contact_after_an_invalidating_event(change):
    motion = motion_rig()
    anchor = TrackedAnchor("bound", state=SE3_POSE, points=np.zeros((1,3)))
    motion.runtime = NS(frame=anchor, now=.2)
    motion.release_machine = NS(state="EMPTY")
    result = dict(standoff_target_m=[0.,0.,-.020], nominal_pose_m=[0.,0.,0.],
                  standoff_m=.020, standoff_rotation=np.eye(3))
    record = Handoff.capture(motion, result, until=.5)
    motion._standoff_relay = record
    R, p = motion.rb.eef_pose()
    candidate = contact([0.,0.,.075])
    assert motion.candidate_pose(candidate,R,p) is not None
    if change == "anchor":
        anchor.measured_transform[0,3] += .003
    if change == "payload":
        motion.h.checker.attached = NS(pts_site=np.zeros((1,3)))
    if change == "deadline":
        motion.runtime.now = .51
    if change == "shift":
        motion.rb.eef_pose = lambda: (R,p+.003)
    if change == "missing":
        anchor.state = "UNTRACKED"
    if change == "jaw":
        motion.release_machine.state = "CLOSING"
    assert not record.valid_for(motion)
    assert motion.candidate_pose(candidate,R,p) is None


def test_temporary_target_restores_prior_mapping_and_keeps_neighbor_on_abort():
    scene = SceneMap([0.,0.,0.], [.25,.25,.25], res=.01, table_z=0.)
    scene.state.fill(FREE)
    scene.state[10,10,10] = scene.state[11,10,10] = OCC
    scene.label[11,10,10] = 6
    points = np.array([[.105,.105,.105], [.115,.105,.105]])
    h = NS(objects={2:object()}, id_map={"part":2}, scene=scene)
    with pytest.raises(RuntimeError):
        with contact_target(h, "part", points):
            assert h.id_map["part"] != 2
            assert scene.label[11,10,10] == 6
            raise RuntimeError
    assert h.id_map == {"part":2} and list(h.objects) == [2]
    assert scene.label[10,10,10] == 0 and scene.label[11,10,10] == 6
