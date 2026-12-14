"""Evidence, review budget and physical time are independent."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from reham.agent.budget import EpisodeBudget
from reham.agent.finish import Finish, held_view, position_changes, relative_positions, release_view
from reham.agent.policy import DEFAULT_POLICY
from reham.execution.engine import GraspHistory
from reham.execution.payload import PayloadReleaseMachine
from reham.execution.steps import StepCommitGate, StepLedger, StepReceipt
from reham.perception.frames import Frame, FrameSet


def exposure(step, dt, *, covered=False, edge=False):
    image = Frame("camera", np.zeros((16, 16, 3), np.uint8), np.ones((16, 16)),
                  np.array([[12., 0., 8.], [0., 12., 8.], [0., 0., 1.]]), np.eye(4),
                  np.full((16, 16), covered), step, np.zeros(9), dt_s=dt)
    image.meta["edge_mask"] = np.full((16, 16), edge)
    return FrameSet(["camera"], [image])


def setup_session(client=None, evaluator=None, *, dt=.05):
    rb = NS(steps=5, max_steps=400, realtime_factor=0., eef_pose=lambda: (np.eye(3), np.array([0., 0., 1.])))
    h = NS(rb=rb, finished=False, elapsed=lambda: 1., max_wall_s=None, log=Mock(), cap_calls=evaluator,
           astra=NS(calls=[{}], max_calls=client))
    def settle(ticks):
        rb.steps += ticks
        return ticks, None
    motion = NS(gripper_command="open", release_machine=PayloadReleaseMachine(),
                clear_view_retract=Mock(return_value=None), settle_hold=Mock(side_effect=settle))
    return NS(h=h, motion=motion, budget=EpisodeBudget(h, dt), policy=DEFAULT_POLICY,
              world=NS(h=h, tracks={}, dt_s=dt, grasped=set(), is_safe_to_wait_world=lambda: True),
              capture=lambda: exposure(rb.steps, dt), observe=Mock())


def record_segment(rb, *phases):
    """Supply the on-wire phases ending at this fixture's last measured step."""
    rb.step_queue, rb.step_segment_id = 1, "segment_01"
    rb.step_ledger = StepLedger([
        StepReceipt(step, rb.step_queue, rb.step_segment_id, 0, phase, (0.,),
                    executed=True, acknowledged=True, post_status="ok")
        for step, phase in enumerate(phases, rb.steps - len(phases) + 1)])
    return rb.step_ledger


@pytest.mark.parametrize("client,evaluator,left", [
    (1, None, 0), (2, 1, 0), (3, 2, 1), (2, 3, 1), (3, None, 2), (None, 3, 2),
    (None, None, None), (0, None, None),
])
@pytest.mark.parametrize("dt", [.05, 1 / 15])
def test_eligibility_after_current_finish_and_masked_release(client, evaluator, left, dt):
    s = setup_session(client, evaluator, dt=dt)
    f = Finish(critical_xyz=np.array([0., 0., 1.]), relevant_step=5, settle_required=True)
    assert s.budget.calls_left == left
    history = GraspHistory(release_settled=True)
    status, feedback = f.decide(s, exposure(5, dt, covered=True), history)
    s.motion.settle_hold.assert_called_once_with(round(2. / dt))
    assert s.observe.call_count == 1 and not s.h.finished
    if left == 0:
        assert status == "finish_unconfirmed" and not f.reviewed
        assert f.unresolved_reason == ("cap_model_calls" if evaluator == 1 else "call_budget")
    else:
        assert f.reviewed and status is None and "occluded_target" in feedback["evidence_changes"]
        s.h.astra.calls.append({})
        assert f.decide(s, s.capture(), history) == ("finished", None)
        assert s.motion.settle_hold.call_count == 1


def test_no_redundant_call_after_visible_settled_release_at_last_budget():
    s = setup_session(1)
    f = Finish(critical_xyz=np.array([0., 0., 1.]), relevant_step=5, settle_required=True)
    assert f.decide(s, s.capture(), GraspHistory()) == ("finished", None)
    assert s.h.finished and not f.reviewed and s.motion.settle_hold.call_count == 1


@pytest.mark.parametrize("interaction", ["push", "close", "held"])
@pytest.mark.parametrize("blocked", ["request", "return", "settled", None])
def test_contact_needs_a_view_at_each_exposure_without_more_calls(interaction, blocked):
    s = setup_session(1)
    f = Finish()
    action = (dict(skill="move_relative", profile="contact") if interaction == "push" else
              dict(skill="set_gripper", gripper="close", profile="contact"))
    record_segment(s.h.rb, *(["contact" if interaction == "push" else "gripper"] * 2))
    f.committed(action, dict(ok=True, actions=2), s.h.rb)
    if interaction != "push":
        machine = s.motion.release_machine
        machine.commit("close", 4)
        if interaction == "held":
            surface = np.array([[i / 12., .01, 0.] for i in range(-2, 3)])
            assert machine.secure_material(surface, surface, 5)
        else:
            machine.attach()
    frames = exposure(5, .05, covered=blocked == "request")
    s.request_held = held_view(s, frames)
    s.h.rb.steps += 2
    s.return_frames = exposure(7, .05, covered=blocked == "return")
    s.capture = lambda: exposure(s.h.rb.steps, .05, covered=blocked == "settled")
    result, feedback = f.decide(s, frames, GraspHistory())
    assert s.h.finished == (blocked is None)
    assert result == ("finish_unconfirmed" if blocked else "finished")
    assert not feedback and not f.reviewed and s.budget.calls == 1


@pytest.mark.parametrize("failure", ["duplicate", "masked_edge", "free_ray", "stale", "lost", None])
def test_carry_projects_actual_measured_surface_at_the_grip_pose_of_each_view(failure):
    s = setup_session(1)
    f = Finish()
    s.h.rb.eef_pose = lambda: (np.eye(3), np.array([2., 0., 1.]))
    record_segment(s.h.rb, "gripper", "gripper", "gripper")
    f.committed(dict(skill="set_gripper", profile="contact", gripper="close"),
                dict(ok=True, actions=3), s.h.rb)
    machine = s.motion.release_machine
    machine.commit("close", 3)
    surface = np.array([[i / 12., .01, 0.] for i in range(-2, 3)])
    assert machine.secure_material(surface, surface, 5)
    s.h.rb.steps += 1
    s.h.rb.eef_pose = lambda: (np.eye(3), np.array([0., 0., 1.]))
    record_segment(s.h.rb, "trajectory")
    f.committed(dict(skill="move_relative", profile="transit"), dict(ok=True, actions=1), s.h.rb)
    frames = s.capture()
    s.request_held = held_view(s, frames)
    assert s.request_held["pixels"] == {"camera": 5}
    s.h.rb.steps += 1
    s.return_frames = exposure(6 if failure == "stale" else 7, .05, edge=failure == "masked_edge")
    if failure == "duplicate":
        machine.measured_load.model_site[:] = 0.
    elif failure == "free_ray":
        # A clear line of sight through the predicted load is not a material observation.
        s.return_frames["camera"].depth[:] = 1.03
    elif failure == "lost":
        machine.reset()
    status, _ = f.decide(s, frames, GraspHistory())
    assert status == ("finish_unconfirmed" if failure else "finished")
    assert s.h.finished == (failure is None)


def test_withdrawal_does_not_replace_the_release_with_an_empty_visible_site():
    s, f = released_fixture()
    s.world.last_observed_release = None
    s.h.rb.eef_pose = lambda: (np.eye(3), np.array([0., 0., 1.]))
    record_segment(s.h.rb, "contact")
    f.committed(dict(skill="move_relative", profile="contact"), dict(ok=True, actions=1), s.h.rb)
    assert f.decide(s, s.capture(), GraspHistory())[0] == "finish_unconfirmed"
    assert not s.h.finished


def test_motionless_wait_does_not_invent_a_contact_region():
    s = setup_session(1)
    f = Finish()
    record_segment(s.h.rb, "contact")
    f.committed(dict(skill="wait"), dict(actions=1), s.h.rb)
    assert f.decide(s, exposure(5, .05, covered=True), GraspHistory()) == ("finished", None)
    s.motion.settle_hold.assert_not_called()


@pytest.mark.parametrize("phases", [("clock_wait",) * 44, ("clock_wait", "safe_wait"),
                                    ("contact", "clock_wait"), ("settle", "brake")])
def test_failed_transit_after_compensation_cannot_grant_another_review(phases):
    s = setup_session()
    f = Finish(critical_xyz=np.array([0., 0., 1.]), relevant_step=5, settle_required=True)
    assert f.decide(s, exposure(5, .05, covered=True), GraspHistory())[0] is None
    assert f.reviewed
    rb = s.h.rb
    rb.steps += len(phases)
    record_segment(rb, *phases)
    f.committed(dict(profile="transit", skill="move_to_pose"),
                dict(ok=False, reason="expired_prediction", actions=len(phases)), rb)
    assert f.reviewed and f.relevant_step == 5
    assert f.decide(s, exposure(rb.steps, .05, covered=True), GraspHistory()) == ("finish_unconfirmed", None)
    assert f.unresolved_reason == "review_unresolved"
    s.motion.settle_hold.assert_called_once()


@pytest.mark.parametrize("invalid", ["pending", "interrupted", "refused", "missing", "unacknowledged",
                                    "unchecked", "stale", "other_queue", "other_segment"])
def test_only_reconciled_correction_receipts_can_renew_review(invalid):
    rb = setup_session().h.rb
    ledger = record_segment(rb, "clock_wait", "contact")
    last = ledger.receipts[-1]
    if invalid == "pending":
        ledger.pending = last
    elif invalid == "interrupted":
        last.interrupted = True
    elif invalid == "refused":
        last.executed = False
    elif invalid == "missing":
        del rb.step_ledger
    elif invalid == "unacknowledged":
        last.acknowledged = False
    elif invalid == "unchecked":
        last.post_status = "pending"
    elif invalid == "stale":
        last.step -= 1
    elif invalid == "other_queue":
        last.queue += 1
    elif invalid == "other_segment":
        last.segment = "previous"
    f = Finish(reviewed=True, relevant_step=2)
    f.committed(dict(skill="move_relative", profile="contact"), dict(actions=2), rb)
    assert f.reviewed and f.relevant_step == 2 and not f.settle_required


@pytest.mark.parametrize("skill,phase", [("wait", "retreat"), ("wait", "escape"),
                                          ("move_relative", "contact"), ("move_to_pose", "trajectory")])
def test_real_correction_counts_even_inside_wait_or_before_measured_stop(skill, phase):
    rb = setup_session().h.rb
    ledger = record_segment(rb, "safe_wait", phase, "clock_wait")
    ledger.receipts[1].post_status = "joint_limit"
    f = Finish(reviewed=True, relevant_step=1)
    f.committed(dict(skill=skill, profile="transit" if phase == "trajectory" else "contact"),
                dict(ok=False, reason="joint_limit", actions=3), rb)
    assert not f.reviewed and f.relevant_step == 4
    assert f.settle_required == (phase != "trajectory")


def test_open_requires_actual_gripper_phase_and_uses_its_own_step():
    rb = setup_session().h.rb
    action = dict(skill="set_gripper", profile="contact", gripper="open")
    f = Finish(reviewed=True, relevant_step=1)
    record_segment(rb, "clock_wait", "retreat")
    f.committed(action, dict(actions=2, ok=False), rb)
    assert not f.reviewed and f.release_after_step is None and f.critical_xyz is None
    rb.steps += 3
    record_segment(rb, "clock_wait", "gripper", "retreat")
    f.committed(action, dict(actions=3, ok=True), rb)
    assert f.release_after_step == 6 and f.relevant_step == 8


def test_clock_escape_after_exposure_requires_fresh_view_and_is_consumed_once():
    s = setup_session()
    f = Finish(reviewed=True, relevant_step=5)
    frame = s.capture()
    rb = s.h.rb
    rb.steps += 1
    rb.step_ledger = StepLedger([StepReceipt(rb.steps, 2, None, None, "escape", (0.,), clock_reason="model",
                                             executed=True, acknowledged=True, post_status="ok")])
    status, review = f.decide(s, frame, GraspHistory())
    assert status is None and "pre_action_exposure" in review["evidence_changes"]
    assert f.reviewed and f.relevant_step == 6
    assert f.decide(s, s.capture(), GraspHistory()) == ("finished", None)
    s.motion.settle_hold.assert_called_once()


@pytest.mark.parametrize("reason", ["pre_action_exposure", "occluded_target", "gripper_unconfirmed",
                                     "relative_drift", "grip_lost", "view_changed"])
def test_evidence_changes_trigger_only_one_review_before_correction(reason):
    s = setup_session()
    f = Finish(critical_xyz=np.array([0., 0., 1.]), relevant_step=5, settle_required=True)
    if reason == "view_changed":
        s.motion.clear_view_retract.return_value = dict(steps=1)
    elif reason == "gripper_unconfirmed":
        s.motion.release_machine.uncertain(5)
    elif reason == "grip_lost":
        s.motion.settle_hold.side_effect = lambda n: (n, {"measured_gap_mm": 1.5})
    elif reason == "relative_drift":
        s.return_changes = (reason,)
    frame = exposure(4 if reason == "pre_action_exposure" else 5, .05, edge=reason == "occluded_target")
    _, reply = f.decide(s, frame, GraspHistory())
    assert reason in reply["evidence_changes"]
    f.committed({"skill": "wait"}, {"actions": 1}, s.h.rb)
    f.committed({"skill": "move_relative", "profile": "contact"}, {"actions": 0}, s.h.rb)
    assert f.reviewed
    blocked = exposure(s.h.rb.steps, .05, covered=True)
    assert f.decide(s, blocked, GraspHistory())[0] == "finish_unconfirmed"
    assert f.unresolved_reason == "review_unresolved"
    record_segment(s.h.rb, "contact", "contact")
    f.committed({"skill": "move_relative", "profile": "contact"}, {"actions": 2}, s.h.rb)
    assert not f.reviewed and f.settle_required


@pytest.mark.parametrize("constraint,reason", [
    ("settle", "settle_window_short"), ("steps", "step_budget"), ("wall", "timeout"),
    ("unsafe", "unsafe_to_wait"), ("interrupt", "settle_interrupted"),
    ("pending_command", "unreconciled_command"),
])
def test_budget_must_cover_checked_hold_review_and_reserved_terminal_window(constraint, reason):
    s = setup_session(2)
    s.h.terminal_observation_steps = 10
    s.h.rb.max_steps = 5 + 40 + 10 + 2
    s.h.rb.sim_model_latency = .15
    if constraint == "settle":
        s.h.rb.max_steps -= 3
    elif constraint == "wall":
        s.budget.expected_wait_s = 1.
        s.h.max_wall_s = 1.5
    elif constraint == "interrupt":
        s.motion.settle_hold.side_effect = lambda n: (n - 1, None)
    elif constraint == "steps":
        s.h.rb.realtime_factor = 1.
    elif constraint == "unsafe":
        s.h.rb.realtime_factor = 1.
        s.h.rb.max_steps += 9
        s.world.is_safe_to_wait_world = lambda: False
    else:
        s.h.rb.step_ledger = NS(pending=object())
    f = Finish(relevant_step=6)
    assert f.decide(s, s.capture(), GraspHistory())[0] == "finish_unconfirmed"
    assert f.unresolved_reason == reason
    assert not f.reviewed and not s.h.finished and s.budget.calls == 1


def test_support_relative_drift_and_aliases_are_distinct():
    world = setup_session().world
    support = NS(state="SE3_POSE", center=np.zeros(3), measured_transform=np.eye(4))
    box = NS(state="R3_POSITION", center=np.array([0., 0., .02]), support_id="tray")
    world.tracks.update(box=box, tray=support)
    before = relative_positions(world)
    support.center[0] = support.measured_transform[0, 3] = box.center[0] = .1
    assert not list(position_changes(before, world))
    box.center[0] += .01
    assert list(position_changes(before, world)) == ["relative_drift"]
    support.state = "UNTRACKED"
    assert list(position_changes(before, world)) == ["lost_reference"]


@pytest.mark.parametrize("key", ["item", "support"])
def test_same_name_and_pose_cannot_substitute_for_a_lost_material(key):
    from copy import deepcopy
    world = setup_session().world
    world.tracks.update(support=NS(state="SE3_POSE", center=np.zeros(3), measured_transform=np.eye(4)),
                        item=NS(state="R3_POSITION", center=np.array([0., 0., .02]), support_id="support"))
    before = relative_positions(world)
    world.tracks[key] = deepcopy(world.tracks[key])
    assert list(position_changes(before, world)) == ["lost_reference"]


@pytest.mark.parametrize("hz", [15, 20])
@pytest.mark.parametrize("case", ["reranked", "slip", "absent", "stale", "wrong_plane", "short_history",
                                  "other_carrier", "other_material", "new_carrier"])
def test_reranking_two_views_never_substitutes_an_alias_for_the_original_carrier(hz, case):
    from copy import deepcopy
    from reham.geometry import make_T
    from reham.world.tracker import TrackedAnchor

    world = setup_session().world
    world.now, world.dt_s = .8, 1. / hz
    world.aliases = {"partial": "carrier"}
    x, y, z = np.mgrid[-.018:.018:6j, -.014:.014:6j, 0:.032:5j]
    block = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    x, y = np.mgrid[-.067:.067:17j, -.065:.065:17j]
    deck = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])

    def body(key, cloud):
        obj = TrackedAnchor(key, state="SE3_POSE", ever_moved=True, current_time=world.now,
                            points=cloud, live_points=cloud, center=cloud.mean(0), dt_s=world.dt_s)
        obj._poses = {k: make_T(np.eye(3), [0., .06*(k/hz-.8), 0.]) for k in range(int(.8*hz)+1)}
        obj.linear_velocity = np.array([0., .06, 0.])
        world.tracks[key] = obj
        return obj

    part, carrier, partial = body("item", block), body("carrier", deck), body("partial", deck)
    partial.live_points = deck[::2]
    baseline = relative_positions(world)
    assert baseline["item"].support == "carrier"
    # Newly visible points reverse the ranking. The alias uses a different
    # local origin so substituting its coordinates would fabricate a slide.
    partial.live_points, carrier.live_points = deck, deck[::2]
    partial.measured_transform[0, 3] = .02
    assert relative_positions(world)["item"].support == "partial"
    if case == "slip":
        part.center[0] += .009
    elif case == "absent":
        del world.tracks["carrier"]
    elif case == "stale":
        carrier.current_time -= world.dt_s
    elif case == "wrong_plane":
        carrier.live_points = deck + [.2, 0., 0.]
    elif case == "short_history":
        carrier._poses = dict(list(carrier._poses.items())[-3:])
    elif case == "other_carrier":
        world.aliases.clear()
    elif case == "other_material":
        world.tracks["item"] = deepcopy(part)
    elif case == "new_carrier":
        world.tracks["carrier"] = deepcopy(carrier)
    expected = [] if case == "reranked" else ["relative_drift" if case == "slip" else "lost_reference"]
    assert list(position_changes(baseline, world)) == expected


@pytest.mark.parametrize("hz", [15, 20])
@pytest.mark.parametrize("condition", ["coupled", "slip", "alias", "stale", "short", "asynchronous",
                                        "lost", "hand", "released", "not_under"])
def test_motion_needs_a_measured_shared_support_before_it_can_cancel_drift(hz, condition):
    from reham.geometry import make_T
    from reham.world.tracker import TrackedAnchor
    world = setup_session().world
    x, y, z = np.mgrid[-.018:.018:6j, -.014:.014:6j, 0:.032:5j]
    block = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    x, y = np.mgrid[-.067:.067:17j, -.065:.065:17j]
    deck = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    world.aliases = {}
    world.now, world.dt_s = .8, 1. / hz

    def track(key, points):
        body = TrackedAnchor(key, state="SE3_POSE", ever_moved=True, current_time=world.now)
        body.points = body.live_points = points
        body.center = points.mean(0)
        body.dt_s = world.dt_s
        body.linear_velocity = np.array([0., .06, 0.])
        body._poses = {k: make_T(np.eye(3), [0, .06*(k / hz - .8), 0]) for k in range(0, int(.8*hz)+1)}
        world.tracks[key] = body
        return body

    part, support = track("part", block), track("support", deck)
    if condition == "alias":
        world.aliases["part"] = "support"
    if condition == "stale":
        part.current_time = support.current_time = .6
    if condition == "short":
        part._poses = dict(list(part._poses.items())[-3:])
    if condition == "asynchronous":
        support.current_time -= world.dt_s
    if condition == "released":
        part.independent_release = True
    if condition == "not_under":
        support.live_points = deck + [.2, 0., 0.]
    if condition == "hand":
        world.grasped.add("support")
        world.h.rb.eef_pose = lambda: (np.eye(3), np.zeros(3))
    before = relative_positions(world)
    for body in (part, support):
        body.center[1] += .012
        body.measured_transform[1, 3] += .012
    if condition in ("coupled", "slip", "lost"):
        assert list(before) == ["part"] and before["part"][0] == "support"
        assert not list(position_changes(before, world))
        if condition == "slip":
            part.center[1] += .009
            assert list(position_changes(before, world)) == ["relative_drift"]
        if condition == "lost":
            support.state = "UNTRACKED"
            assert list(position_changes(before, world)) == ["lost_reference"]
    else:
        assert before["part"][0] is None
        assert "relative_drift" in position_changes(before, world)


def released_fixture():
    s = setup_session(1)
    world = s.world
    # The hand's former opening position is outside the view. The released
    # body is now at the centre and has a fresh, independently tracked patch.
    s.h.rb.eef_pose = lambda: (np.eye(3), np.array([1., 0., 1.]))
    finish = Finish()
    record_segment(s.h.rb, "gripper", "gripper")
    finish.committed(dict(skill="set_gripper", profile="contact", gripper="open"),
                     dict(ok=True, actions=2), s.h.rb)
    s.h.rb.steps = 6
    points = np.array([[i / 12., .01, 1.] for i in range(-2, 3)])
    patch = NS(state="R3_POSITION", center=np.array([0., 0., 1.]), support_id="tray",
               release_step=6, independent_release=True, current_time=.30, live_points=points)
    carrier = NS(state="SE3_POSE", center=np.zeros(3), measured_transform=np.eye(4), current_time=.30)
    alias = NS(state="SE3_POSE", center=carrier.center.copy())
    world.tracks.update(item=patch, tray=carrier, anonymous=alias)
    world.last_observed_release = (6, "item", "tray")
    world.aliases = {"anonymous": "tray"}
    return s, finish


def test_finish_uses_actual_released_surface_at_each_exposure_including_model_return():
    s, f = released_fixture()
    frames = s.capture()
    s.request_release = release_view(s.world, frames)
    assert s.request_release["pixels"] == {"camera": 5}
    before = relative_positions(s.world)
    assert set(before) == {"item"}

    def advance(frames):
        item, tray, alias = s.world.tracks.values()
        item.current_time = tray.current_time = frames.t_phys_s
        item.live_points[:, 0] += .12
        item.center[0] += .12
        tray.center[0] += .12
        tray.measured_transform[0, 3] += .12
        alias.center[0] += .12

    s.observe = advance
    s.h.rb.steps += 5
    advance(s.capture())
    s.return_release = release_view(s.world, s.capture())
    s.return_changes = tuple(position_changes(before, s.world))
    assert s.return_changes == ()
    assert f.decide(s, frames, GraspHistory()) == ("finished", None)
    assert s.h.finished and not f.reviewed
    assert s.request_release["frame_step"] == 6 and s.return_release["frame_step"] == 11
    # A different body moving by the same amount without a measured support
    # relation must still be reviewed.
    s.world.aliases.clear()
    before = relative_positions(s.world)
    advance(s.capture())
    assert list(position_changes(before, s.world)) == ["relative_drift"]


@pytest.mark.parametrize("failure", ["masked", "edge", "depth", "duplicate", "stale", "missing",
                                      "support_lost", "rebound", "return_occluded", "old_release"])
def test_observed_release_must_still_be_visible_and_fresh_on_review(failure):
    s, f = released_fixture()
    f.reviewed = True
    frame = exposure(6, .05, covered=failure == "masked", edge=failure == "edge")
    patch = s.world.tracks["item"]
    if failure == "depth":
        frame["camera"].depth[:] = 1.02
    elif failure == "duplicate":
        patch.live_points[:] = patch.live_points[0]
    elif failure == "stale":
        patch.current_time -= .05
    elif failure == "missing":
        del s.world.tracks["item"]
    elif failure == "support_lost":
        s.world.tracks["tray"].state = "UNTRACKED"
    elif failure == "rebound":
        patch.support_id = "anonymous"
    elif failure == "return_occluded":
        s.return_release = release_view(s.world, exposure(6, .05, covered=True))
    elif failure == "old_release":
        f.release_after_step = 7
    s.request_release = release_view(s.world, frame)
    assert f.decide(s, frame, GraspHistory())[0] == "finish_unconfirmed"
    assert f.unresolved_reason == "review_unresolved" and not s.h.finished


@pytest.mark.parametrize("failure", ["different_support", "different_body", "old_frame", "missing", "settled"])
def test_visible_hand_cannot_substitute_for_the_released_track_after_a_wait(failure):
    session, finish = released_fixture()
    # The old hand site is visible. The independent release observation must survive.
    finish.critical_xyz = np.array([0., 0., 1.])
    frames = session.capture()
    session.request_release = release_view(session.world, frames)
    session.h.rb.steps += 1
    session.return_frames = session.capture()
    session.return_release = dict(session.request_release, frame_step=session.h.rb.steps)
    finish.reviewed = failure != "settled"
    if failure == "different_support":
        session.return_release["support"] = "other"
    elif failure == "different_body":
        session.return_release["track"] = "alias"
    elif failure == "old_frame":
        session.return_release["frame_step"] -= 1
    elif failure == "missing":
        session.return_release = None
    else:
        session.world.last_observed_release = None
    assert finish.decide(session, frames, GraspHistory())[0] == "finish_unconfirmed"
    assert not session.h.finished


def test_hard_reserve_applies_to_each_native_tick_and_only_postchecked_steps_count():
    rb = NS(steps=5, max_steps=15, terminal_observation_steps=10)
    tick = StepCommitGate(rb).commit_one(None, "contact")
    assert not tick.executed and tick.reason == "step_budget"
    ledger = StepLedger()
    for step in range(1, 11):
        ledger.receipts.append(StepReceipt(step, None, None, None, "terminal_settle", (0.,),
                                           executed=True, acknowledged=True,
                                           post_status="ok" if step < 10 else "joint_limit"))
    assert ledger.checked_terminal_steps() == 9
    assert ledger.summary()["executed"] == 10
