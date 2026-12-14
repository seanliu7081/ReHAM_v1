"""A prior checkout may be used for evaluation, never as part of the policy."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

import pytest

from reham.runtime.config import ROOT

compare = runpy.run_path(str(ROOT / "scripts" / "compare_dynamic.py"))
CASES = compare["CASES"]


@pytest.mark.parametrize("bad", ["actor", "endpoint", "missing", "prior", "success", "wrong_grip", "ticks",
                                 "rotation", "site", "action", "latch", "stale", "brake_state", "closure"])
def test_contact_brake_stop_requires_the_measured_endpoint_and_terminal_latch(bad):
    check = compare["check_guard_stop"]
    status = "no_feasible_brake"
    mount = [[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]]
    evaluator = dict(step=1, status=status, site_xyz_m=[.1, .2, .3], gripper_command=1.,
                     site_rotation=[[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
    summary = dict(sim_steps=1, policy_finished=False, status=status, evaluator_safety_brake=evaluator)
    brake = dict(brake_state=status, latched_terminal=True, brake_ticks=0)
    result = dict(ok=False, reason=status, actions=1, latched_terminal=True, brake=brake)
    pose = [.1, .2, .3, 0., 1., 0., 0., .67]
    segment = dict(event="v3_segment_end", step=1, result=result, robot_pose_wxyz=pose)
    events = [dict(event="session", step=0, geometry=dict(hand_to_site=mount)), segment,
              dict(event="policy_end", step=1, status=status)]
    steps = [dict(command=[0.] * 6 + [1.])]
    check(summary, events, steps)
    if bad == "actor":
        evaluator["status"] = "unsafe_to_wait"
    elif bad == "endpoint":
        events[-1]["step"] = 0
    elif bad == "missing":
        events.remove(segment)
    elif bad == "prior":
        segment["step"] = 0
    elif bad == "success":
        result["ok"] = True
    elif bad == "wrong_grip":
        steps[0]["command"][-1] = -1.
    elif bad == "ticks":
        brake["brake_ticks"] = 2
    elif bad == "rotation":
        pose[4:6] = [0., 1.]
    elif bad == "site":
        evaluator["site_xyz_m"][0] += .001
    elif bad == "action":
        result["reason"] = "obstacle_clearance"
    elif bad == "latch":
        result["latched_terminal"] = False
    elif bad == "stale":
        events[1:] = events[1:][::-1]
    elif bad == "brake_state":
        brake["brake_state"] = "stopped"
    else:
        pose[7] = 1.1
    with pytest.raises(ValueError):
        check(summary, events, steps)


@pytest.mark.parametrize("case", CASES)
def test_fixed_pairs_only_translate_the_view_and_reserve_one_review(tmp_path, case):
    folder = Path("suites/reham_dyna")
    (tmp_path / folder).mkdir(parents=True)
    source = (ROOT / folder / f"{case}.json").read_text()
    old = tmp_path / folder / f"{case}.json"
    old.write_text(source.replace(": external ", ": ext "))
    replies = compare["paired_inputs"](tmp_path, ROOT, case)
    a, b = [json.loads(x) for x in replies.values()]
    assert len(a) == len(b) == 3 and a[0]["ops"] == b[0]["ops"]
    assert a[1:] == b[1:] and [row["s"] for row in b] == ["exec", "done", "done"]
    assert all(not r["meas"] and not r["ops"] for r in b[1:])
    if case == "ce3_elbow_crossing":
        # The obstacle geometry and motion are not part of either response.
        data = json.loads(source)
        assert set(data.keys()).isdisjoint(a[0]) and str(data["velocity_m_s"]) not in str(a)
        assert compare["latency"](case) == 0.
        return
    assert compare["latency"](case) == 4.
    old.write_text(old.read_text().replace("down0", "down1").replace("0,0,", "0,0.01,"))
    with pytest.raises(ValueError, match="response content"):
        compare["paired_inputs"](tmp_path, ROOT, case)


@pytest.mark.parametrize("bad", ["task", "wire", "clock", "model", "ledger", "guard", "strict", "terminal"])
def test_comparison_cannot_count_a_false_success_or_incomplete_ledger(tmp_path, bad):
    d = tmp_path / "current"
    d.mkdir()
    case = "belt_pick_init0"
    wire = compare["paired_inputs"](ROOT, ROOT, case)["current"]
    (tmp_path / "current.json").write_bytes(wire)
    s = dict(task="belt_pick", init=0, sim_steps=33, status="finished", scene_collision_free=True,
             policy_active_steps=23, terminal_observation_steps=10,
             strict_dynamic_success=True, success=True, policy_finished=True, settle_steps=10,
             carrier_score=dict(final_stable_10=True, scene_collision_free=True),
             wall_s_policy=1., policy=dict(policy_sha256="shared"),
             step_ledger=dict(issued=33, executed=33, acknowledged=33, unresolved=0),
             step_audit=dict(actual_steps=33, receipts=33, unguarded_steps=0, pending_postchecks=0),
             model=dict(live_model_calls=0, replay_sha256=sha256(wire).hexdigest(), calls=2, replayed=2),
             clock=dict(realtime_factor=1., sim_model_latency=4., extra_steps={}))
    (d / "events.jsonl").write_text('{"event":"trace_result","solve_ms":30}\n'
                                     '{"event":"policy_end","step":23,"status":"finished","finished":true}\n')

    def read():
        (d / "summary.json").write_text(json.dumps(s))
        return compare["summary_result"](tmp_path, case, "current", wire, s, compare["rows"](d / "events.jsonl"))
    assert read()["strict"] and read()["solver_ms"] == [30]
    # The first terminal precheck may reject a hold after a complete policy
    # turn. Only an interrupted policy turn can have an incomplete contract.
    events = compare["rows"](d / "events.jsonl")
    events.append(dict(event="terminal_settle_stop", step=23, reason="unsafe_to_wait", passed=0))
    refused = dict(s, status="unsafe_to_wait", success=False, strict_dynamic_success=False,
                   sim_steps=23, settle_steps=0, terminal_observation_steps=0,
                   step_ledger=dict(issued=23, executed=23, acknowledged=23, unresolved=0),
                   step_audit=dict(actual_steps=23, receipts=23, unguarded_steps=0, pending_postchecks=0))
    negative = compare["summary_result"](tmp_path, case, "current", wire, refused, events)
    assert negative["terminal"] == 0 and not negative["policy_stopped"] and not negative["strict"]
    events[1].update(status="unsafe_to_wait", finished=False)
    guarded = compare["summary_result"](tmp_path, case, "current", wire, dict(refused, policy_finished=False),
                                         events[:-1])
    assert guarded["policy_stopped"] and not guarded["strict"]
    if bad == "task":
        s["task"] = "belt_place"
    elif bad == "wire":
        (tmp_path / "current.json").write_bytes(b"[]")
    elif bad == "clock":
        s["clock"]["sim_model_latency"] = 0.
    elif bad == "model":
        s["model"]["live_model_calls"] = 1
    elif bad == "ledger":
        s["step_ledger"]["unresolved"] = 1
    elif bad == "guard":
        s["step_audit"]["unguarded_steps"] = 1
    elif bad == "strict":
        s["carrier_score"]["final_stable_10"] = False
    elif bad == "terminal":
        s["settle_steps"] -= 1
    with pytest.raises(ValueError):
        read()


@pytest.mark.parametrize("key,bad", [
    ("step_id", 2), ("cmd_p", [1., 0., 0.]), ("pre_status", "blocked"),
    ("post_status", "unguarded"), ("candidate_index", 1), ("cmd_posture", [1.] * 7),
    ("q_pred", [1.] * 7), ("cmd_grip", 1.), ("phase", "terminal_settle"),
    ("cmd_R", [[0., 0., 0.]] * 3),
])
def test_compare_real_command_evidence_on_every_physical_step(key, bad):
    receipt = dict(step=1, queue=1, segment="s", candidate=0, phase="gripper", executed=True,
                   acknowledged=True, interrupted=False, command=[0.] * 6 + [-1.], posture=[0.] * 7,
                   predicted=[0.] * 7, measured=[.01] * 9, post_status="ok")
    audit = dict(step_id=1, queue=1, segment_id="s", candidate_index=0, phase="gripper",
                 pre_status="ok", post_status="ok", cmd_p=[0.] * 3, cmd_posture=[0.] * 7,
                 cmd_grip=-1., q_pred=[0.] * 7, cmd_R=[[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    check = compare["check_physical_steps"]
    check([receipt], [audit], "current", 1, 0)
    with pytest.raises(ValueError):
        check([receipt], [dict(audit, **{key: bad})], "current", 1, 0)


@pytest.mark.parametrize("mismatch", ["gpu", "trace_budget_ms", "max_wall", "max_calls", "cap_calls"])
def test_compare_both_runs_on_same_hardware_and_budget(tmp_path, mismatch):
    data = dict(gpu=4, max_calls=3, max_wall=900., cap_calls=None, cap_control_s=None,
                trace_device="cuda:0", trace_budget_ms=10000.)
    records = {}
    for side in ("previous", "current"):
        d = tmp_path / side
        d.mkdir()
        (d / "args.json").write_text(json.dumps(data))
        (d / "steps.jsonl").touch()
        (d / "step_audit.jsonl").touch()
        records[side] = dict(steps=0, terminal=0)
    compare["verify_pair"](tmp_path, records, 10000.)
    data[mismatch] = 2
    (tmp_path / "previous" / "args.json").write_text(json.dumps(data))
    with pytest.raises(ValueError):
        compare["verify_pair"](tmp_path, records, 10000.)


def test_previous_source_and_wire_inputs_are_part_of_the_baseline(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "run.py").write_bytes(b"pass")
    origin = compare["source_hash"](tmp_path)
    (tmp_path / "src/policy.py").write_bytes(b"pass")
    changed = compare["source_hash"](tmp_path)
    assert origin != changed
    (tmp_path / "src/policy.py").write_bytes(b"")
    assert changed != compare["source_hash"](tmp_path)
    with pytest.raises(ValueError, match="baseline"):
        compare["check_baseline"](tmp_path)


def test_rotation_vector_matches_only_the_admitted_orientation():
    import math
    R = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
    assert compare["_same_rotation"]([0., 0., math.pi/2], R)
    assert not compare["_same_rotation"]([0., 0., -math.pi/2], R)


def test_identical_wire_cannot_turn_the_current_build_into_a_baseline(tmp_path):
    (tmp_path / "previous").mkdir()
    wire = compare["paired_inputs"](ROOT, ROOT, "ce3_elbow_crossing")
    assert wire["previous"] == wire["current"]
    summary = tmp_path / "previous" / "summary.json"
    summary.write_text(json.dumps(dict(build=compare["runner_build"](ROOT))))
    with pytest.raises(ValueError, match="previous build"):
        compare["result"](tmp_path, "ce3_elbow_crossing", "previous", wire["previous"], build="other")


def test_old_stopped_turn_can_lack_a_contract_but_never_counts_as_a_completed_turn():
    events = [dict(event="v3_request", step=0, frame_id=0)]
    reply = dict(s="exec", why="test", ops=["wait 1"])
    check = compare["check_contracts"]
    assert check(events, [reply], previous=True, interrupted_at=3) == 0
    with pytest.raises(ValueError, match="contract"):
        check(events, [reply], previous=True)
    with pytest.raises(ValueError, match="contract"):
        check(events, [reply, reply], previous=True, interrupted_at=3)


@pytest.mark.parametrize("broken", ["substeps", "endpoints", "separate_file"])
def test_a_clean_summary_cannot_replace_a_missing_physics_tick(tmp_path, broken):
    score = dict(final_stable_10=True, scene_collision_free=True, physics_substeps=75, control_endpoints=3)
    s = dict(task="belt_place", sim_steps=3, sim_time_s=.15, carrier_score=score, post_retreat_settled_goal=True,
             scene_collision_free=True, policy_finished=True, settle_steps=10, success=True,
             collision_free_success=True, strict_dynamic_success=True)
    def check():
        (tmp_path / "contacts.json").write_text(json.dumps(score))
        compare["check_simulator"](tmp_path, s, dynamic=True)
    check()
    if broken == "separate_file":
        score = dict(score, scene_collision_free=False)
    elif broken == "substeps":
        score["physics_substeps"] -= 1
    else:
        score["control_endpoints"] -= 1
    with pytest.raises(ValueError):
        check()


def test_silent_clock_truncation_is_allowed_only_on_a_final_guarded_negative_trial():
    check = compare["check_model_windows"]
    policy = dict(dt_s=.05, protocol_sha256="frozen")
    events = [dict(event="model_request", frame_id=5, step=5, protocol_sha256="frozen"),
              dict(event="model_return", step=7, start_step=5, t_phys_s=.35, budget=dict(calls_used=1))]
    check(events, policy, 1, dict(model=2), interrupted_at=7, model_ticks=4)
    for params in (dict(interrupted_at=8), dict(), dict(interrupted_at=7, model_ticks=1)):
        with pytest.raises(ValueError):
            check(events, policy, 1, dict(model=2), **params)
    with pytest.raises(ValueError):
        check(events, policy, 1, dict(model=1), interrupted_at=7)
