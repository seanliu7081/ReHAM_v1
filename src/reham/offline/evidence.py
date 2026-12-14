"""Read-only, standard-library checks shared by the two independent simulator auditors."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import math

from reham.agent.policy import fingerprint
from reham.agent.wire import FORMAT_NAME, _STATUS


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def single(items, name):
    require(len(items) == 1, f"expected exactly one {name}, found {len(items)}")
    return items[0]


def check_model_windows(events, start, calls, extra, *, interrupted_at=None, model_ticks=None):
    """Check the actual exposures, applied waits and returned physical clock for every reply."""
    expected = ("model_request", "model_return", "observation_window", "v3_contract")
    records = [e for e in events if e["event"] in expected]
    sequence = list(expected) * calls
    # A refusal may interrupt the final model wait or the subsequent perception.
    # No earlier reply, exposure, segment, or step may go missing.
    dropped = len(sequence) - len(records)
    require((not dropped or (interrupted_at is not None and dropped in (1, 2)))
            and [r["event"] for r in records] == sequence[:len(records)], "model events out of order")
    total = previous = 0
    for i in range(calls):
        request, reply, *tail = records[4*i:4*i+4]
        first, last = request["step"], reply["step"]
        dt = start["dt_s"]
        require(previous <= first <= last and request["frame_id"] == reply["start_step"] == first,
                "mismatched request exposure")
        require(request["protocol_sha256"] == start["protocol_sha256"]
                and reply["budget"]["calls_used"] == i + 1, "different model protocol or call count")
        require(math.isclose(reply["t_phys_s"], last * dt, rel_tol=0, abs_tol=1.e-7),
                "model return disagrees with physical time")
        if model_ticks is not None:
            require(last - first == model_ticks or (not tail and last - first < model_ticks),
                    "incorrect simulated model delay")
        total += last - first
        if tail:
            window = tail[0]
            require(window["start"] == first and window["step"] == window["end"] == last
                    and math.isclose(window["exposure_s"], first * dt, rel_tol=0, abs_tol=1.e-7)
                    and math.isclose(window["at_return_s"], last * dt, rel_tol=0, abs_tol=1.e-7),
                    "model window disagrees with physical time")
        if len(tail) == 2:
            contract = tail[1]
            require(last <= contract["step"] and contract["queue"] == i + 1, "mismatched queue")
            previous = contract["step"]
        else:
            require(last <= interrupted_at and (tail or last == interrupted_at), "unexplained interrupted reply")
    require(total == extra.get("model", 0), "model wait does not match charged steps")


def check_compensation(steps, events, extra):
    """Reconcile each reason with executed commands, including a one-tick recovery during a wait."""
    counts = Counter()
    escapes = []
    for row in steps:
        reason = row.get("clock_reason")
        if reason is None:
            require(row["phase"] != "clock_wait", "unattributed wait tick")
            continue
        require(reason and row["phase"] in ("clock_wait", "escape"), "non-clock action charged as a wait")
        if row["phase"] == "escape":
            escapes.append(row["step"])
        counts[reason] += 1
    require(escapes == [e["step"] for e in events if e["event"] == "dyna_clock_escape"],
            "clock recovery and command do not match")
    require(counts == Counter(extra), "clock compensation does not reconcile")
    for window in events:
        if window["event"] in ("observation_window", "model_return"):
            lo, hi = ((window["start"], window["end"]) if window["event"] == "observation_window"
                      else (window["start_step"], window["step"]))
            require(0 <= lo <= hi <= len(steps) and all(r.get("clock_reason") == "model" for r in steps[lo:hi]),
                    "wrong command charged during model request")
    return sum(counts.values())


def _same_rotation(v, matrix):
    """The transport stores a rotation vector, the native audit a rotation matrix."""
    angle = math.hypot(*v)
    if not math.isfinite(angle) or len(matrix) != 3 or any(len(row) != 3 for row in matrix):
        return False
    x, y, z = axis = [d / (angle or 1.) for d in v]
    skew = ((0., -z, y), (z, 0., -x), (-y, x, 0.))
    c, s = math.cos(angle), math.sin(angle)
    return all(abs(matrix[i][j] - (c * (i == j) + (1.-c) * axis[i] * axis[j] + s * skew[i][j])) <= 1.e-10
               for i in range(3) for j in range(3))


def check_gate_timing(end):
    """Timing is diagnostic only. Older checkouts did not record these samples."""
    timing = end.get("gate_timing_ms")
    if timing is None:
        return None
    require(timing["samples"] == end["step"], "gate timing does not cover all active steps")
    if timing["samples"]:
        for name in ("admission", "transport", "postcheck", "checks", "total"):
            row = timing[name]
            require(0 <= row["p50"] <= row["p95"] < math.inf, "invalid control latency")
        for key in ("p50", "p95"):
            require(timing["total"][key] >= max(timing["checks"][key], timing["transport"][key])
                    and timing["checks"][key] >= max(timing["admission"][key], timing["postcheck"][key]),
                    "inconsistent gate latency")
    return timing


def check_guard_stop(summary, events, steps):
    """Reconcile a zero-settle policy stop with the evaluator's final measured site."""
    count, status = summary["sim_steps"], summary["status"]
    record = summary.get("evaluator_safety_brake") or {}
    require(status in ("unsafe_to_wait", "no_feasible_brake") and not summary["policy_finished"]
            and count == len(steps) == record.get("step") and record.get("status") == status
            and (not steps or steps[-1]["command"][-1] == record.get("gripper_command")),
            "missing or inconsistent evaluator stop")
    end = next((i for i, e in enumerate(events) if e["event"] in ("policy_end", "end")), None)
    require(end is not None and events[end]["step"] == count and events[end]["status"] == status,
            "guard stop disagrees with policy endpoint")
    candidates = [e for e in events[:end] if e["step"] == count and e["event"] in
                  ("clock_safety_stop", "dyna_safety_stop", "v3_segment_end")]
    require(candidates, "unexplained guard stop")
    stop = candidates[-1]
    if stop["event"] != "v3_segment_end":
        require(stop.get("reason"), "guard stop without reason")
        return
    # A failed contact brake terminates in the segment, before any clock
    # hold is requested. Neither an ordinary failed segment nor a stale
    # terminal flag is enough to explain this endpoint.
    result = stop["result"]
    brake = result.get("brake") or {}
    require(status == "no_feasible_brake" and result["ok"] is False and result["reason"] == status
            and result.get("latched_terminal") is True and brake.get("latched_terminal") is True
            and brake.get("brake_state") == status and 0 <= brake["brake_ticks"] <= result["actions"],
            "unconfirmed segment brake")
    pose = stop["robot_pose_wxyz"]
    require(len(pose) == 8 and pose[:3] == record["site_xyz_m"] and 0 <= pose[7] <= 1.
            and math.isclose(math.hypot(*pose[3:7]), 1.),
            "brake position differs from final site")
    calibration = single([e for e in events if e["event"] == "session"], "session")["geometry"]["hand_to_site"]
    hand = [[sum(a*b for a, b in zip(row, axis)) for axis in calibration] for row in record["site_rotation"]]
    norm = math.hypot(*pose[4:7])
    scale = 2 * math.atan2(norm, pose[3]) / norm if norm else 0.
    require(_same_rotation([x*scale for x in pose[4:7]], hand), "brake rotation differs from final site")


def check_physical_steps(steps, audit, side, n, terminal, failed_terminal_post=None):
    """Compare the actuator audit against the policy ledger for every actual step."""
    if not 0 <= terminal <= min(n, 10) or n != len(steps) or n != len(audit):
        raise ValueError("physical record count does not reconcile")
    for i, (row, tick) in enumerate(zip(steps, audit), start=1):
        wire = row["command"]
        post = tick["post_status"]
        if not (tick["step_id"] == row["step"] == i and tick["pre_status"] == "ok"
                and tick["queue"] == row["queue"] and tick["segment_id"] == row["segment"]
                and tick["candidate_index"] == row["candidate"] and tick["phase"] == row["phase"]
                and len(wire) == 7 and all(map(math.isfinite, wire))
                and tick["cmd_p"] == wire[:3] and tick["cmd_grip"] == wire[-1]
                and _same_rotation(wire[3:6], tick["cmd_R"])
                and row["executed"] is True and row["acknowledged"] is True and row["interrupted"] is False
                and post and post not in ("pending", "interrupted", "unguarded")
                and (row["phase"] == "terminal_settle") == (i > n - terminal)
                and (i <= n - terminal or post == (failed_terminal_post if i == n and failed_terminal_post else "ok"))):
            raise ValueError(f"unverified physical step {i}")
        if side == "current" and not (
                row["post_status"] == post and row["posture"] == tick["cmd_posture"]
                and row["predicted"] == tick["q_pred"]
                and len(row["posture"]) == len(row["predicted"]) == 7 and len(row["measured"]) == 9
                and all(all(map(math.isfinite, row[k])) for k in ("posture", "predicted", "measured"))):
            raise ValueError(f"missing prediction or feedback at {i}")


def runner_build(root):
    """Match the recorded MuJoCo build without executing either checkout's runner."""
    digest = sha256()
    files = [root / "scripts/run_panda.py"]
    for package in ("reham", "traceplan"):
        files.extend(sorted((root / "src" / package).rglob("*.py")))
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def check_simulator(folder, summary, *, dynamic, previous=False):
    """Cross-check the independent monitor output, including physical substeps.

    Both frozen RoboSuite setups run 25 physics steps per 20 Hz control tick.
    The elbow-crossing monitor has no separate endpoint counter.
    """
    ticks = summary["sim_steps"]
    elapsed = ticks * .05
    require(math.isclose(summary["sim_time_s"], round(elapsed, 1) if previous else elapsed, abs_tol=1.e-7),
            "elapsed physical time does not match the step count")
    if dynamic:
        score = json.loads((folder / "contacts.json").read_bytes())
        goal = summary["policy_finished"] and summary["settle_steps"] == 10 and score["final_stable_10"]
        strict = goal and score["scene_collision_free"]
        require(score == summary["carrier_score"] and score["physics_substeps"] == 25 * ticks
                and (score.get("control_endpoints") == ticks or
                     ("control_endpoints" not in score and summary["task"] == "ce3_elbow_crossing"))
                and score["scene_collision_free"] == summary["scene_collision_free"]
                and summary["success"] == summary["post_retreat_settled_goal"] == goal
                and summary["strict_dynamic_success"] == summary["collision_free_success"] == strict,
                "dynamic contact or physical step evidence does not reconcile")
    else:
        score = json.loads((folder / "collision.json").read_bytes())
        require(score["physics_steps"] == score["inspections_by_phase"]["physics"] == 25 * ticks
                and score["inspections_by_phase"]["endpoint"] == ticks
                and score["raw_goal_success"] == summary["success"]
                and score["scene_collision_free"] == summary["scene_collision_free"]
                and score["collision_free_success"] == summary["collision_free_success"],
                "LIBERO collision or physical step evidence does not reconcile")


def check_session(events, manifest, *, owner, dt, wait_rate):
    start = single([r for r in events if r["event"] == "session"], "session")
    require(start["step"] == 0 and start["session"] == manifest["session"] == "ReHAMSession"
            and start["step_owner"] == owner and math.isclose(start["dt_s"], dt)
            and start["wait_rate"] == wait_rate, "session or clock mismatch")
    require(fingerprint(start["geometry"]) == start["calibration_sha256"]
            and all(math.isclose(start["geometry"][key], dt) for key in ("dt_s", "driver_dt_s", "world_dt_s"))
            and start["geometry"]["components_sha256"], "calibration digest or control period mismatch")
    spec = {k: start[k] for k in ("parameters", "protocol_sha256", "core_sha256")}
    require(fingerprint(spec) == start["policy_sha256"], "invalid session policy hash")
    for k in (*spec, "policy_sha256", "calibration_sha256", "adapter_sha256", "driver_sha256"):
        require(manifest[k] == start[k], f"summary and initial event differ on {k}")
    return start


def check_recorded_replies(folder, replies):
    """Current runs archive every raw replay before parsing, including a stopped final turn."""
    files = sorted((folder / "model").glob("*.response.json"))
    require(len(files) == len(replies), "missing or surplus archived replies")
    for i, (path, reply) in enumerate(zip(files, replies), 1):
        record = json.loads(path.read_bytes())
        require(path.name == f"{i:02d}_{FORMAT_NAME}.response.json" and record["output"] == reply
                and record["record"] == dict(n=i, kind=FORMAT_NAME, status="replayed"),
                "archived model reply differs from the frozen wire")


def check_operation(op, plan):
    """Verify the single-candidate commands used in the fixed fixtures, without running a planner."""
    action = single(plan["candidates"], "fixed candidate")
    motion, tag = op, "none"
    for suffix, checkpoint in ((" @rel", "released"), (" @held", "held")):
        if op.endswith(suffix):
            motion, tag = op.removesuffix(suffix), checkpoint
            break
    motion, _, obj = motion.partition(" obj=")
    require(plan["checkpoint"] == tag and plan["object"] == (obj or None), "wrong object or checkpoint")
    verb, *args = motion.split()
    if verb == "wait":
        require(action["skill"] == "wait" and action["max_steps"] == int(args[0])
                and action["gripper"] == "keep", "wrong wait operation")
    elif verb in ("open", "close"):
        require(action["skill"] == "set_gripper" and action["gripper"] == verb, "wrong gripper intent")
    else:
        relative = args[0] == "d"
        target, *rotation = args[int(relative):]
        anchor, _, offset = target.partition("+") if target.startswith("@") else ("", "", target)
        xyz = list(map(float, offset.split(",")))
        require(verb in ("T", "C") and action["profile"] == ("transit" if verb == "T" else "contact")
                and action["skill"] == ("move_relative" if relative else "move_to_pose")
                and action["gripper"] == "keep" and action["anchor_id"] == (anchor[1:] or None)
                and action["offset_xyz_m"] == (xyz if anchor else None)
                and action["xyz_m"] == (None if anchor else xyz), "wrong motion operation or target")
        q = action["quaternion_wxyz"]
        if not rotation or rotation == ["keep"]:
            require(q is None, "unexpected rotation")
        elif rotation[0].startswith("q="):
            require(q == list(map(float, rotation[0][2:].split(","))), "wrong explicit rotation")
        else:
            # The calibrated down reference depends on the robot's initial hand pose.
            require(rotation[0].startswith("down") and q and len(q) == 4 and math.isclose(math.hypot(*q), 1.),
                    "missing calibrated rotation")


def check_contracts(events, replies, *, previous=False, interrupted_at=None):
    contracts = [r for r in events if r["event"] == "v3_contract"]
    require(len(contracts) == len(replies) or
            (interrupted_at is not None and len(contracts) == len(replies) - 1), "missing model contract")
    requests = [r for r in events if r["event"] == ("v3_request" if previous else "model_request")]
    require(len(requests) == len(replies), "missing model request")
    for i, (entry, reply, request) in enumerate(zip(contracts, replies, requests), 1):
        answer = entry["answer"]
        require(request["frame_id"] == request["step"] <= entry["step"] and entry["queue"] == i
                and (previous or answer["frame_id"] == request["step"])
                and answer["status"] == _STATUS[reply["s"]] and answer["why"] == reply["why"]
                and len(answer["segments"]) == len(reply["ops"]), "wrong replay contract or exposure")
        for op, plan in zip(reply["ops"], answer["segments"]):
            check_operation(op, plan)
    open_segment = None
    for row in events:
        if row["event"] not in ("v3_segment_start", "v3_segment_end"):
            continue
        queue, index = row["queue"], row["index"]
        if row["event"] == "v3_segment_start":
            require(open_segment is None, "overlapping segments")
            open_segment = row
        else:
            require(open_segment is not None and queue == open_segment["queue"]
                    and index == open_segment["index"] and row["step"] >= open_segment["step"],
                    "wrong segment end")
            open_segment = None
        require(1 <= queue <= len(contracts), "invalid segment queue")
        contract = contracts[queue-1]
        plans = contract["answer"]["segments"]
        require(0 <= index < len(plans) and contract["step"] <= row["step"]
                and row["segment"] == plans[index], "segment differs from replay contract")
    require(open_segment is None or (interrupted_at is not None and open_segment["step"] <= interrupted_at),
            "missing segment end")
    return len(contracts)
