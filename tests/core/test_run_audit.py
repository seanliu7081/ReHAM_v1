"""Tamper tests for the offline closed-loop run auditor."""
import runpy
import json
from copy import deepcopy
from hashlib import sha256

import pytest

from reham.runtime.config import ROOT


audit = runpy.run_path(str(ROOT / "scripts" / "validate_one_system.py"))


@pytest.mark.parametrize("bad", ["count", "reversed", "negative", "nonfinite", "component", "total"])
def test_only_observed_control_latencies_are_reported(bad):
    check = audit["check_gate_timing"]
    assert check(dict(step=2)) is None
    assert check(dict(step=0, gate_timing_ms={"samples": 0})) == {"samples": 0}
    timing = dict(samples=2, admission=dict(p50=2., p95=3.), postcheck=dict(p50=1., p95=2.),
                  checks=dict(p50=3., p95=5.), transport=dict(p50=10., p95=20.), total=dict(p50=13., p95=25.))
    event = dict(step=2, gate_timing_ms=timing)
    assert check(event) == timing
    if bad == "count":
        timing["samples"] = 3
    elif bad == "reversed":
        timing["postcheck"]["p95"] = .1
    elif bad == "negative":
        timing["admission"]["p50"] = -.1
    elif bad == "nonfinite":
        timing["total"]["p95"] = float("inf")
    elif bad == "component":
        timing["checks"]["p50"] = 1.
    else:
        timing["total"]["p95"] = 19.
    with pytest.raises(ValueError):
        check(event)


def test_only_the_separate_failed_timed_trial_can_stop_before_review_or_settle():
    summary = dict(terminal_observation_steps=0, settle_steps=0, status="unsafe_to_wait",
                   strict_dynamic_success=False, success=False, sim_steps=5,
                   policy_active_steps=5, policy_finished=False)
    events = [dict(event="policy_end", step=5, status="unsafe_to_wait", finished=False)]
    terminal = audit["terminal_window"]
    assert terminal(summary, events, allow_stop=True).executed == 0
    for override in (dict(strict_dynamic_success=True), dict(status="finished"), dict(settle_steps=10)):
        with pytest.raises(ValueError):
            terminal(dict(summary, **override), events, allow_stop=True)
    with pytest.raises(ValueError):
        terminal(summary, events)
    wire = ROOT / "tests/fixtures" / audit["MOVING_REVIEW"].fixture
    model = dict(calls=1, replayed=1, live_model_calls=0, replay_sha256=sha256(wire.read_bytes()).hexdigest())
    replay = audit["check_replay"]
    replay(model, wire, interrupted=True)
    with pytest.raises(ValueError):
        replay(model, wire, interrupted=False)
    for override in (dict(live_model_calls=1), dict(calls=0, replayed=0), dict(calls=4, replayed=4)):
        with pytest.raises(ValueError):
            replay(dict(model, **override), wire, interrupted=True)


@pytest.mark.parametrize("bad", ["order", "charge", "clock", "protocol", "queue", "exposure", "budget"])
def test_model_requests_are_audited_against_exposures_and_native_steps(bad):
    policy = dict(dt_s=.05, protocol_sha256="shared")
    events = [dict(event="model_request", protocol_sha256="shared", frame_id=5, step=5),
              dict(event="model_return", start_step=5, step=9, t_phys_s=.45, budget=dict(calls_used=1)),
              dict(event="observation_window", start=5, end=9, step=9, exposure_s=.25, at_return_s=.45),
              dict(event="v3_contract", queue=1, step=15)]
    extra = dict(model=4, perception=6)
    check = audit["check_model_windows"]
    check(events, policy, 1, extra)
    if bad == "order":
        events.reverse()
    elif bad == "charge":
        extra["model"] += 1
    elif bad == "clock":
        events[1]["t_phys_s"] += .05
    elif bad == "protocol":
        events[0]["protocol_sha256"] = "unrelated"
    elif bad == "queue":
        events[-1]["queue"] += 1
    elif bad == "exposure":
        events[0]["frame_id"] -= 1
    else:
        events[1]["budget"]["calls_used"] -= 1
    with pytest.raises(ValueError):
        check(events, policy, 1, extra)


@pytest.mark.parametrize("bad", ["other", "reason", "event", "window", "unattributed"])
def test_escape_in_a_model_window_counts_once_and_only_with_evidence(bad):
    steps = [dict(phase=p, step=i, clock_reason=reason)
             for i, (p, reason) in enumerate([("escape", None), ("escape", "model"),
                                             ("clock_wait", "planning")], 1)]
    events = [dict(event="dyna_clock_escape", step=2), dict(event="observation_window", start=1, end=2)]
    extra = dict(model=1, planning=1)
    check = audit["check_compensation"]
    assert check(steps, events, extra) == 2
    if bad == "other":
        steps[1]["phase"] = "contact"
    elif bad == "reason":
        steps[2]["clock_reason"] = "perception"
    elif bad == "event":
        events[0]["step"] = 1
    elif bad == "window":
        events[1]["end"] = 3
    else:
        steps[2]["clock_reason"] = None
        extra.pop("planning")
    with pytest.raises(ValueError):
        check(steps, events, extra)


@pytest.mark.parametrize("previous", [True, False])
@pytest.mark.parametrize("post", [False, True])
def test_terminal_refusal_after_policy_finish_is_kept_but_never_counted(post, previous):
    reason = "dynamic_obstacle_clearance"
    count = 9 + int(post)
    s = dict(terminal_observation_steps=count, settle_steps=9, status=reason, sim_steps=40 + count,
             strict_dynamic_success=False, success=False, policy_active_steps=40, policy_finished=True)
    events = [dict(event="end" if previous else "policy_end", step=40, status="finished", finished=True),
              dict(event="terminal_settle_stop", step=40 + count, reason=reason, passed=9)]
    if previous:
        del s["terminal_observation_steps"], s["policy_active_steps"]
    check = audit["terminal_window"]
    expected = (count, 9, True, reason if post else None)
    assert check(s, events, allow_stop=True, previous=previous) == expected
    with pytest.raises(ValueError):
        check(s, events, previous=previous)
    for bad in (events[:1], events[::-1], events + events[-1:], events[:1] + [dict(events[-1], passed=10)]):
        with pytest.raises(ValueError):
            check(s, bad, allow_stop=True, previous=previous)
    for override in (dict(policy_finished=False), dict(success=True), dict(status="finished"), dict(settle_steps=10)):
        with pytest.raises(ValueError):
            check(dict(s, **override), events, allow_stop=True, previous=previous)


def test_unaudited_terminal_failure_cannot_be_accepted_as_an_expected_refusal():
    steps, _ = transfer()
    ledger = dict(issued=5, executed=5, acknowledged=5, unresolved=0)
    steps[-1]["post_status"] = "dynamic_obstacle_clearance"
    check = audit["check_receipts"]
    assert check(steps, 4, 1, ledger, failed_terminal_post="dynamic_obstacle_clearance")
    for reason in (None, "tracking_error"):
        with pytest.raises(ValueError):
            check(steps, 4, 1, ledger, failed_terminal_post=reason)


def transfer():
    steps = [dict(episode=0, step=i, queue=1, segment=f"s{i}", candidate=0, acknowledged=True,
                  executed=True, interrupted=False, phase=phase, post_status="ok",
                  command=[0.] * 8, posture=[0.] * 7, predicted=[0.] * 7, measured=[i * .02] * 9)
             for i, phase in enumerate(("gripper", "contact", "trajectory", "gripper", "terminal_settle"), 1)]
    evidence = [dict(event="payload_evidence", step=i, state=state, source=source,
                     committed="open" if i >= 4 else "close", committed_step=4 if i >= 4 else 1,
                     material_bound=False, attached=i in (2, 4), evidence_step=i if i in (2, 5) else None)
                for i, state, source in [(1, "CLOSING", "actuator_ack"), (2, "HELD", "bound_geometry"),
                                        (4, "OPEN_REQUESTED", "actuator_ack"), (5, "EMPTY", "observed_separation")]]
    return steps, evidence


@pytest.mark.parametrize("field,bad", [
    ("episode", None), ("step", 2), ("post_status", "pending"), ("candidate", None),
    ("measured", []), ("command", [float("nan")] * 8), ("predicted", []),
    ("interrupted", True), ("executed", None), ("phase", "terminal_settle"),
])
def test_audit_detects_incomplete_or_nonmonotonic_receipts(field, bad):
    steps, _ = transfer()
    ledger = dict(issued=5, executed=5, acknowledged=5, unresolved=0)
    assert audit["check_receipts"](steps, 4, 1, ledger)["contact"] == 1
    steps[2][field] = bad
    with pytest.raises(ValueError):
        audit["check_receipts"](steps, 4, 1, ledger)


@pytest.mark.parametrize("bad", ["release", "immobile", "uncertain", "no_body", "wrong_ack", "premature",
                                 "still_attached", "old_exposure"])
def test_audit_requires_motion_and_observed_separation(bad):
    steps, events = transfer()
    steps[-1]["phase"] = "gripper"
    assert audit["check_carry"](events, steps) == dict(close=1, held=2, opening=4, separated=5)
    if bad == "release":
        events[-1]["source"] = "open_end"
    elif bad == "immobile":
        steps[2]["measured"] = steps[1]["measured"]
    elif bad == "no_body":
        events[1]["attached"] = False
    elif bad == "wrong_ack":
        events[2]["committed_step"] -= 1
    elif bad == "premature":
        events[-1].update(step=4, evidence_step=4)
    elif bad == "still_attached":
        events[-1]["material_bound"] = True
    elif bad == "old_exposure":
        events[-1]["evidence_step"] = 3
    else:
        events.insert(2, dict(event="payload_evidence", step=3, state="UNCERTAIN"))
    with pytest.raises(ValueError):
        audit["check_carry"](events, steps)


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("bad", ["wire", "refused", "retreat", "skipped", "reordered", "postcheck", "no_motion",
                                 "contract", "intent", "goal", "extra_motion", "downward"])
def test_transfer_requires_every_scripted_segment_including_withdrawal(joint, bad):
    steps, events = transfer()
    steps[-1].update(phase="gripper", segment="s4")
    steps.append(dict(steps[1], segment="s5", step=6, measured=[.16] * 9))
    steps[0]["command"][-1] = 1.
    for row in steps[3:5]:
        row["command"][-1] = 0. if joint else -1.
    replies = [dict(s="exec", why="test", ops=["close", "C d 0,0,.01", "T .1,0,.1", "open", "C d 0,0,.07 @rel"])]
    answer = dict(frame_id=0, status="execute", why="test", segments=[])
    events.extend([dict(event="model_request", frame_id=0, step=0),
                   dict(event="v3_contract", step=0, queue=1, answer=answer)])
    for i, (lo, hi) in enumerate(((0, 1), (1, 2), (2, 3), (3, 5), (5, 6))):
        candidate = dict(skill="set_gripper" if i in (0, 3) else "move_to_pose" if i == 2 else "move_relative",
                         gripper="close" if i == 0 else "open" if i == 3 else "keep",
                         profile="transit" if i == 2 else "contact", anchor_id=None, offset_xyz_m=None,
                         quaternion_wxyz=None, xyz_m={1: [0., 0., .01], 2: [.1, 0., .1], 4: [0., 0., .07]}.get(i))
        plan = dict(id=f"s{i+1}", candidates=[candidate], object=None, checkpoint="released" if i == 4 else "none")
        answer["segments"].append(deepcopy(plan))
        action = dict(queue=1, index=i, segment=plan)
        events.extend((dict(action, event="v3_segment_start", step=lo),
                       dict(action, event="v3_segment_end", step=hi, robot_pose_wxyz=[0., 0., .07 if i == 4 else 0.],
                            result=dict(ok=True, candidate=0, actions=hi - lo))))
    def check():
        return audit["check_manipulation"](events, steps, replies, joint_drive=joint)
    assert check()["withdrawn"] == 6
    if bad == "wire":
        steps[3]["command"][-1] = 1.
    elif bad == "refused":
        events[-1]["result"]["ok"] = False
    elif bad == "retreat":
        steps[-1]["phase"] = "retreat"
    elif bad == "skipped":
        del events[-2:]
    elif bad == "reordered":
        events[-1], events[-2] = events[-2], events[-1]
    elif bad == "contract":
        events[:] = [e for e in events if e["event"] != "v3_contract"]
    elif bad == "intent":
        replies[0]["ops"][1] = "wait 1"
    elif bad == "goal":
        events[-1]["segment"]["candidates"][0]["xyz_m"][0] = .05
    elif bad == "extra_motion":
        steps.append(dict(steps[0], step=7))
    elif bad == "downward":
        events[-1]["robot_pose_wxyz"][2] = -.07
    elif bad == "postcheck":
        steps[2]["post_status"] = "joint_limit"
    else:
        steps[-1]["measured"] = steps[4]["measured"]
    with pytest.raises(ValueError):
        check()


@pytest.mark.parametrize("bad", ["extra_ack", "unchecked", "duplicate", "no_execution", "invented_post", "no_wire"])
def test_host_freeze_only_accounts_for_the_final_missing_ack(bad):
    steps, _ = transfer()
    steps.append(dict(steps[-1], step=6, interrupted=True, acknowledged=False, measured=None,
                      post_status="interrupted"))
    ledger = dict(issued=4, executed=4, acknowledged=4, unresolved=0)
    host = dict(issued=2, executed=2, acknowledged=1, unresolved=0)
    def check():
        return audit["check_receipts"](steps, 4, 0, ledger, host_tail=2, host_summary=host, host_checked=1)
    assert check()["terminal_settle"] == 2
    if bad == "extra_ack":
        host["acknowledged"] = 2
    elif bad == "unchecked":
        steps[-2]["post_status"] = "blocked"
    elif bad == "duplicate":
        steps[-1]["step"] -= 1
    elif bad == "no_execution":
        steps[-1]["executed"] = False
    elif bad == "invented_post":
        steps[-1]["measured"] = [0.] * 9
    else:
        steps[-1]["predicted"] = None
    with pytest.raises(ValueError):
        check()


@pytest.mark.parametrize("bad", ["unlogged", "aborted", "wrong_count", "shifted", "extra_step", "queue",
                                 "grip", "extra_motion", "feedback", "wrong_response", "candidate", "duplicate"])
def test_review_retract_requires_matching_open_hand_receipts(bad):
    def step(phase):
        return dict(phase=phase, queue=2, segment=None, candidate=None, command=[-1.],
                    clock_reason="model" if phase == "clock_wait" else None)

    steps = [step(phase) for phase in ("contact", "clock_wait", "retreat", "retreat", "review_hold", "clock_wait")]
    retract = dict(steps=2, result="arrived", rise_m=.008)
    feedback = dict(held_steps=1, clear_view_retract=retract)
    events = [dict(event="v3_contract", queue=2, step=2, answer=dict(status="finish")),
              dict(event="v9_p2_retract_start", step=2, requested_m=.01),
              dict(event="v9_p2_clear_view_retract", step=4, ok=True, **retract),
              dict(event="v3_finish_settle_review", step=5, queue=2, feedback=feedback)]
    check = audit["check_after_withdrawal"]
    check(events, steps, 1, moving=True)
    with pytest.raises(ValueError):
        check(events, steps, 1, moving=False)
    if bad == "unlogged":
        events.pop(1)
    elif bad == "aborted":
        events[2]["ok"] = False
    elif bad == "wrong_count":
        events[2]["steps"] = 1
    elif bad == "shifted":
        events[1]["step"] = 1
    elif bad == "extra_step":
        steps.insert(2, step("retreat"))
    elif bad == "queue":
        steps[3]["queue"] = 1
    elif bad == "grip":
        steps[3]["command"][-1] = 1.
    elif bad == "extra_motion":
        steps.append(step("contact"))
    elif bad == "feedback":
        retract["rise_m"] = .005
    elif bad == "wrong_response":
        events[0]["answer"]["status"] = "blocked"
    elif bad == "candidate":
        steps[3]["candidate"] = 0
    else:
        events.append(events[2])
    with pytest.raises(ValueError):
        check(events, steps, 1, moving=True)


def test_high_clear_finish_does_not_invent_a_review_retract():
    hold = dict(phase="review_hold", queue=2, segment=None, candidate=None, command=[-1.])
    wait = dict(hold, phase="clock_wait", clock_reason="model")
    skipped = dict(skipped="high_clear")
    events = [dict(event="v3_contract", queue=2, step=2, answer=dict(status="finish")),
              dict(event="v9_p2_clear_view_retract", step=2, **skipped),
              dict(event="v3_finish_settle_review", step=3, queue=2,
                   feedback=dict(held_steps=1, clear_view_retract=skipped))]
    check = audit["check_after_withdrawal"]
    check(events, [hold, wait, hold, wait], 1, moving=True)
    events.insert(1, dict(event="v9_p2_retract_start", step=2, requested_m=.01))
    with pytest.raises(ValueError):
        check(events, [hold, wait, hold, wait], 1, moving=True)


@pytest.mark.parametrize("bad", ["launch", "other_target", "failed_handoff", "large_error", "premature", "no_gap",
                                 "missing_hold", "old_review", "occluded", "alias", "no_return"])
def test_timed_trial_needs_a_real_handoff_and_an_independent_review(bad):
    steps = [dict(phase="trajectory") for _ in range(100)]
    for row in steps[40:80]:
        row["phase"] = "review_hold"
    transfer = dict(held=5, opening=20, separated=25, withdrawn=30)
    patch = dict(frame_step=80, release_step=25, pixels={"front": 10}, track="released",
                 support="box", reason="visible")
    events = [
        dict(event="dyna_transit_certificate", step=10, launch=.5, arrive=.75, cert4d=True,
             entities=["box"], samples=4),
        dict(event="dyna_handoff", step=17, anchor_id="box", position_error_m=.002, rotation_error_rad=0.,
             joint_speed_rad_s=0., handoff_ok=True),
        dict(event="dyna_observed_release", step=25, anchor="released", samples=200, pad_clearance_m=.025),
        dict(event="v3_finish_settle_review", step=80, queue=2, feedback=dict(held_steps=40)),
        dict(event="model_request", step=80, frame_id=80),
        dict(event="finish_visibility", step=100, request=patch, at_return=dict(patch, frame_step=100)),
    ]
    check = audit["check_interception"]
    assert check(events, steps, transfer, .05) == dict(launch=10, handoff=17, error_m=.002,
                                                        review=80, settled_steps=40, reviewed_return=100)
    if bad == "launch":
        events[0]["launch"] -= .05
    elif bad == "other_target":
        events[0]["entities"] = ["different"]
    elif bad == "large_error":
        events[1]["position_error_m"] = .5
    elif bad == "failed_handoff":
        events[1]["handoff_ok"] = False
    elif bad == "premature":
        events[2]["step"] -= 1
    elif bad == "no_gap":
        events[2]["pad_clearance_m"] = 0.
    elif bad == "missing_hold":
        steps[40]["phase"] = "trajectory"
    elif bad == "old_review":
        events[4]["frame_id"] -= 1
    elif bad == "occluded":
        events[5]["request"]["pixels"] = {"front": 1}
    elif bad == "alias":
        events[5]["at_return"]["track"] = "box"
    else:
        events[5]["step"] -= 1
    with pytest.raises(ValueError):
        check(events, steps, transfer, .05)


@pytest.mark.parametrize("bad", ["missing", "phase", "post", "different_plan", "charged"])
def test_one_control_tick_must_be_the_requested_wait(bad):
    plan = dict(id="s", candidates=[dict(skill="wait", max_steps=1)])
    events = [dict(event="v3_segment_start", queue=1, index=0, step=4, segment=plan),
              dict(event="v3_segment_end", queue=1, index=0, step=5, segment=plan,
                   result=dict(actions=1, ok=True, reason="wait_elapsed", candidate=0))]
    steps = [dict(step=i, phase="clock_wait", clock_reason="model", post_status="ok") for i in range(1, 5)]
    steps.append(dict(phase="contact", segment="s", step=5, candidate=0, queue=1, post_status="ok"))
    check = audit["check_wait"]
    check(events, steps)
    if bad == "missing":
        events.clear()
    elif bad == "phase":
        steps[-1]["phase"] = "escape"
    elif bad == "post":
        steps[-1]["post_status"] = "joint_limit"
    elif bad == "different_plan":
        events[-1]["segment"] = dict(plan, id="other")
    else:
        steps[-1]["clock_reason"] = "model"
    with pytest.raises(ValueError):
        check(events, steps)


def test_unrelated_or_missing_model_archive_cannot_pass_on_a_replay_digest_alone(tmp_path):
    check = audit["check_recorded_replies"]
    root = tmp_path / "model"
    root.mkdir()
    reply = dict(s="exec", ops=["wait 1"])
    response = dict(record=dict(n=1, kind="reham_action_batch", status="replayed"), output=reply)
    with pytest.raises(ValueError):
        check(tmp_path, [reply])
    path = root / "01_reham_action_batch.response.json"
    path.write_text(json.dumps(response))
    check(tmp_path, [reply])
    with pytest.raises(ValueError):
        check(tmp_path, [dict(reply, ops=["close"])])
    response["record"]["status"] = "live"
    path.write_text(json.dumps(response))
    with pytest.raises(ValueError):
        check(tmp_path, [reply])


def test_panda_receipt_requires_finger_feedback_and_episode_identity():
    steps, _ = transfer()
    for step in steps:
        step["command"] = [0.] * 7
    ledger = dict(issued=5, executed=5, acknowledged=5, unresolved=0)
    def check():
        audit["check_receipts"](steps, 4, 1, ledger, episode=0, command_size=7)
    check()
    for step in steps:
        step["episode"] = 1
    with pytest.raises(ValueError):
        check()
    for step in steps:
        step["episode"] = 0
    steps[0]["measured"] = [0.] * 7
    with pytest.raises(ValueError):
        check()
