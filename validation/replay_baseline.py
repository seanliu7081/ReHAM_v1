#!/usr/bin/env python3
"""Validate the extracted 100 mm harness without any live model request.

contracts: compare prompts, response schemas, constants and recorded responses.
replay: one fresh simulator reset, saved responses, generated policy actions.
This is a deterministic diagnostic, never a new stochastic benchmark result.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "validation/fixtures/t04_baseline.json"


class ReplayMismatch(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise ReplayMismatch(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def image_hash_view(value):
    """Keep every field, replacing each large image URL by its exact SHA256."""
    if isinstance(value, dict):
        return {k: ({"sha256": hashlib.sha256(v.encode()).hexdigest()}
                    if k == "image_url" and isinstance(v, str)
                    else opaque_digest(v) if k == "encrypted_content" else image_hash_view(v))
                for k, v in value.items()}
    if isinstance(value, list):
        return [image_hash_view(x) for x in value]
    return value


def without_images(value):
    if isinstance(value, dict):
        return {k: (opaque_digest(v) if k == "encrypted_content"
                    else "IMAGE_EXCLUDED_FOR_SEPARATE_RENDER_CHECK" if k == "image_url"
                    else without_images(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [without_images(x) for x in value]
    return value


def opaque_digest(value):
    """Never distribute encrypted reasoning; retain only its opaque identity."""
    if not isinstance(value, str) or value.startswith("sha256:"):
        return value
    return "sha256:" + hashlib.sha256(value.encode()).hexdigest()


def normalize_planning_timing(payload):
    """Comparison copy only: exclude the measured routing timer at four paths.

    Never changes the request passed to the policy/client. All other text,
    numeric fields and ordering remain exact, including unknown timing fields.
    """
    result = copy.deepcopy(payload)
    measurements = []
    for message_index, message in enumerate(result.get("input", [])):
        if message.get("role") != "user":
            continue
        for content_index, content in enumerate(message.get("content", [])):
            if content.get("type") != "input_text":
                continue
            text = content.get("text")
            try:
                data = json.loads(text)
            except (ValueError, TypeError):
                continue
            if not isinstance(data, dict):
                continue
            original = copy.deepcopy(data)
            changed = False
            for parts in (("context", "last_feedback", "evidence"),
                          ("context", "execution", "last_result", "evidence")):
                evidence = data
                for key in parts:
                    evidence = evidence.get(key, {}) if isinstance(evidence, dict) else {}
                if not isinstance(evidence, dict):
                    continue
                for collection in ("segments", "segment_trace"):
                    segments = evidence.get(collection, [])
                    if not isinstance(segments, list):
                        continue
                    for segment_index, segment in enumerate(segments):
                        routing = segment.get("routing", {}) if isinstance(segment, dict) else {}
                        if not isinstance(routing, dict) or "planning_s" not in routing:
                            continue
                        measured = routing["planning_s"]
                        require(type(measured) in (int, float) and math.isfinite(measured)
                                and measured >= 0, "Invalid measured routing planning time")
                        path = (f"input[{message_index}].content[{content_index}].text.json."
                                + ".".join(parts) + f".{collection}[{segment_index}].routing.planning_s")
                        measurements.append({"path": path, "value": measured})
                        routing["planning_s"] = "MEASURED_WALL_CLOCK_TIME_EXCLUDED"
                        changed = True
            if changed:
                # The baseline serializer is compact and insertion ordered. Refuse
                # to hide a whitespace/key-order change while replacing timers.
                require(json.dumps(original, separators=(",", ":")) == text,
                        "Unexpected user JSON serialization around planning timer")
                content["text"] = json.dumps(data, separators=(",", ":"))
    return result, measurements


def first_difference(a, b, path="payload"):
    if type(a) is not type(b):
        return path + ": type differs"
    if isinstance(a, dict):
        if set(a) != set(b):
            return path + ": keys differ"
        for key in a:
            result = first_difference(a[key], b[key], path + "." + key)
            if result:
                return result
    elif isinstance(a, list):
        if len(a) != len(b):
            return path + ": length differs"
        for i, (x, y) in enumerate(zip(a, b)):
            result = first_difference(x, y, path + f"[{i}]")
            if result:
                return result
    elif a != b:
        if path.endswith(".text") and isinstance(a, str):
            try:
                return first_difference(json.loads(a), json.loads(b), path + ".json")
            except (ValueError, TypeError):
                pass
        return path + ": value differs"
    return None


def initialize_runtime():
    # Pin before importing action.py, which binds controller conversion constants.
    previous = os.environ.get("GPT_FIELD_USER_CHECK_TRANSIT_ACTION_M")
    require(previous in (None, "0.10", "0.1"), "Conflicting transit command override")
    os.environ["GPT_FIELD_USER_CHECK_TRANSIT_ACTION_M"] = "0.10"
    os.environ["PYTHONPATH"] = str(ROOT / "src")
    os.environ.pop("OPENAI_API_KEY", None)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "src"))
    for name, module in tuple(sys.modules.items()):
        if name.startswith("gpt_field"):
            location = Path(getattr(module, "__file__", "")).resolve()
            require(location.is_relative_to(ROOT / "src"), "Foreign gpt_field import: " + name)


def block_network():
    def denied(*args, **kwargs):
        raise RuntimeError("Network disabled in saved-response validation")
    socket.create_connection = denied
    socket.socket.connect = denied
    socket.socket.connect_ex = denied


def make_clients(fixture, transport=None):
    from gpt_field.astra import AstraConfig
    from gpt_field.agent_speedup_v2_user_check_client import PlanLock, UserCheckV2Client
    from gpt_field.agent_speedup_v2_user_check_agent_client import AgentFirstV2Client
    lock = PlanLock(copy.deepcopy(fixture["approved_plan"]), task_prompt=fixture["task_prompt"],
                    view_frame=copy.deepcopy(fixture["view_frame"]))
    config = AstraConfig(**fixture["api_configuration"])
    kwargs = dict(task_prompt=fixture["task_prompt"], reasoning_effort="high",
                  token_provider=lambda: "offline-replay-placeholder-no-credentials")
    if transport is not None:
        kwargs["transport"] = transport
    plan = UserCheckV2Client(config, **kwargs)
    agent = AgentFirstV2Client(config, approved_plan=fixture["approved_plan"], lock=lock, **kwargs)
    return plan, agent, lock


def contracts(fixture):
    from gpt_field.action import USER_CHECK_TRANSIT_ACTION_M, TRANSLATION_SCALE_M
    from gpt_field.agent_speedup_v2_user_check_fragments import fragment_capabilities
    from gpt_field.agent_speedup_v2_user_check_agent_client import validate_agent_decision
    from gpt_field.agent_speedup_v2_user_check_agent import AgentFirstV2Policy
    from gpt_field.agent_speedup_v2_user_check_plan import parse_plan
    plan, agent, lock = make_clients(fixture)
    policy = AgentFirstV2Policy(agent, lock=lock)
    checks = {
        "transit_command_100mm": USER_CHECK_TRANSIT_ACTION_M == 0.1,
        "osc_scale_100mm": TRANSLATION_SCALE_M == 0.1,
        "fragment_capabilities_exact": fragment_capabilities() == fixture["fragment_capabilities"],
        "initial_plan_instructions_exact": plan._instruction_text["plan"] == fixture["plan_contract"]["instructions"],
        "initial_plan_schema_exact": plan._schemas["plan"] == fixture["plan_contract"]["schema"],
        "executive_instructions_exact": agent._instruction_text["agent"] == fixture["agent_contract"]["instructions"],
        "executive_schema_exact": agent._schemas["agent"] == fixture["agent_contract"]["schema"],
        "initial_plan_round_trips": parse_plan(fixture["approved_plan"]).to_json() == fixture["approved_plan"],
        "model_high_subscription_protocol": agent.config.model == "gpt-6-astra" and agent.reasoning_effort == "high",
        "all_13_recorded_responses_validate": all(validate_agent_decision(x["decision"]) == x["decision"] for x in fixture["responses"]),
        "expected_549_action_trace": len(fixture["steps"]) == 549,
        "policy_initializes_without_simulator_or_credentials": policy.step_index == 0,
        "fixture_initial_identity": fixture["initial_observation_sha256"] == (ROOT / "tasks/t04_can_obstacle/initial_observation.sha256").read_text().strip(),
    }
    for name, expected in fixture["task_input_sha256"].items():
        checks["task_asset_exact_" + name] = file_digest(ROOT / "tasks/t04_can_obstacle" / name) == expected
    return {"passed": all(checks.values()), "checks": checks, "live_model_calls": 0,
            "simulator_resets": 0, "simulator_actions": 0}


class SavedTransport:
    """Returns only frozen responses, after checking the generated request."""
    offline_mock = True

    def __init__(self, fixture):
        self.fixture, self.calls, self.current_step = fixture, 0, None
        self.records = []

    def __call__(self, endpoint, payload, headers, timeout_s):
        require(self.calls < len(self.fixture["responses"]), "Extra model response requested")
        record = self.fixture["responses"][self.calls]
        require(self.current_step == record["step"], f"Model call moved from step {record['step']} to {self.current_step}")
        hashed = image_hash_view(payload)
        full_equal = digest(hashed) == record["payload_sha256"]
        nonimage_equal = digest(without_images(payload)) == record["payload_without_images_sha256"]
        normalized, timings = normalize_planning_timing(payload)
        normalized_full_equal = digest(image_hash_view(normalized)) == record["payload_timing_normalized_sha256"]
        normalized_nonimage_equal = digest(without_images(normalized)) == record["payload_without_images_timing_normalized_sha256"]
        current = hashed["input"][-1]
        error = first_difference(current, record["current_user"], "current_user")
        self.records.append({"call": self.calls + 1, "step": self.current_step,
                             "payload_exact": full_equal, "payload_excluding_images_exact": nonimage_equal,
                             "payload_except_measured_planning_time_exact": normalized_full_equal,
                             "payload_excluding_images_and_measured_planning_time_exact": normalized_nonimage_equal,
                             "planning_time_measurements": {"baseline": record["timing_measurements"], "generated": timings},
                             "first_current_message_difference": error})
        require(normalized_nonimage_equal, f"Generated request differs at call {self.calls + 1}: {error or 'history/header mismatch'}")
        self.calls += 1
        return copy.deepcopy(record["response"])


def replay(fixture, args, report):
    from gpt_field.libero import LiberoConfig
    from gpt_field.agent_speedup_v2_user_check_sim import UserCheckSimProcess
    from gpt_field.agent_speedup_v2_user_check_agent import AgentFirstV2Policy

    task_dir = ROOT / "tasks/t04_can_obstacle"
    sim_config = dict(fixture["simulator_configuration"])
    sim_config.update(libero_root=str(Path(args.libero_root).resolve()),
                      python_executable=str(Path(args.sim_python).expanduser().absolute()),
                      task_bddl_override=str(task_dir / "custom_task.bddl"),
                      initial_state_override=str(task_dir / "initial_state.npy"))
    transport = SavedTransport(fixture)
    _, client, lock = make_clients(fixture, transport)
    policy = AgentFirstV2Policy(client, lock=lock)
    worker = None
    report.update(simulator_resets=0, simulator_actions=0, policy_actions=0,
                  max_action_error=0.0, max_state8_error=0.0, render_mismatch_steps=[],
                  live_model_calls=0, credential_reads=0, task_status="diagnostic_replay",
                  simulator_interpreter=sim_config["python_executable"],
                  process_layout="controller_and_physics_in_separate_package_environments")

    try:
        worker = UserCheckSimProcess(LiberoConfig(**sim_config), monitor_options=fixture["monitor_options"])
        worker.start()
        before = worker.reset(fixture["task_id"], fixture["episode_index"])
        report["simulator_resets"] = 1
        report["simulator_metadata"] = worker.metadata
        report["initial_observation_sha256"] = digest(before.to_dict())
        report["initial_state8"] = list(before.state)
        if args.mode == "reset" or report["initial_observation_sha256"] != fixture["initial_observation_sha256"]:
            snapshot = args.output.with_suffix(".initial_observation.json")
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_text(canonical(before.to_dict()) + "\n")
            report["initial_observation_diagnostic"] = str(snapshot)
        require(report["initial_observation_sha256"] == fixture["initial_observation_sha256"], "Initial RGB/state identity differs; replay stopped before actions")
        if args.mode == "reset":
            report.update(passed=True, task_status="reset_only_diagnostic", policy_actions=0)
            return
        for row in fixture["steps"]:
            index = row["step"]
            transport.current_step = index
            decision = policy.act(before)
            error = max(abs(a - b) for a, b in zip(decision.action, row["action"]))
            report["max_action_error"] = max(report["max_action_error"], error)
            require(list(decision.action) == row["action"], f"Generated action differs at zero-based step {index}: {error}")
            report["policy_actions"] += 1
            after, _ = worker.step(decision.action)
            report["simulator_actions"] += 1
            error = max(abs(a - b) for a, b in zip(after.state, row["next_state"]))
            report["max_state8_error"] = max(report["max_state8_error"], error)
            require(list(after.state) == row["next_state"], f"State8 differs at step {index}: {error}")
            require(worker.status["libero_success"] == row["libero_success"], f"Raw success differs at step {index}")
            require(worker.status["collision"]["counts"] == row["contact_counts"], f"Contact counts differ at step {index}")
            if digest(after.to_dict()) != row["observation_sha256"]:
                report["render_mismatch_steps"].append(index)
            policy.observe_transition(before, decision, after)
            before = after
            if (index + 1) % 50 == 0:
                print(json.dumps({"event": "saved_replay_progress", "steps": index + 1,
                                  "saved_responses": transport.calls}), flush=True)
        require(transport.calls == 13, "Did not consume exactly 13 recorded executive responses")
        report.update(saved_execution_responses=transport.calls, approved_initial_plan_reused=True,
                      generated_request_checks=transport.records,
                      all_generated_payloads_exact=all(x["payload_exact"] for x in transport.records),
                      all_generated_payloads_excluding_images_exact=all(x["payload_excluding_images_exact"] for x in transport.records),
                      all_generated_payloads_except_measured_planning_time_exact=all(x["payload_except_measured_planning_time_exact"] for x in transport.records),
                      raw_libero_success_at_end=worker.status["libero_success"],
                      final_contact_counts=worker.status["collision"]["counts"],
                      render_exact=not report["render_mismatch_steps"], passed=True)
        require(report["all_generated_payloads_except_measured_planning_time_exact"], "Physics replay matched, but model payloads differ beyond measured planning time")
        require(report["render_exact"], "Physics replay matched, but one or more serialized observations differ")
    finally:
        report["generated_request_checks"] = transport.records
        report["saved_execution_responses"] = transport.calls
        if worker is not None:
            worker.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("contracts", "reset", "replay"))
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--libero-root", default=str(ROOT / "third_party/LIBERO"))
    parser.add_argument("--sim-python", default=str(ROOT / ".venv-sim/bin/python"))
    args = parser.parse_args(argv)
    require(not args.output.exists(), "Choose a fresh diagnostic report path")
    initialize_runtime()
    block_network()
    fixture = json.loads(args.fixture.read_text())
    report = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "mode": args.mode,
              "fixture_sha256": file_digest(args.fixture), "interpreter": sys.executable,
              "package_root": str(ROOT), "passed": False,
              "live_model_calls": 0, "simulator_resets": 0, "simulator_actions": 0,
              "payload_comparison": "All fields compared except measured routing.planning_s at the four enumerated user-context evidence paths (last_feedback/execution.last_result, segments/segment_trace); original/generated timers retained in report. Normalization is comparison-only. Image URLs represented by exact SHA256; encrypted reasoning replaced by irreversible SHA256 identity placeholders in both saved responses and expected histories. No encrypted content is distributed.",
              "limitation": "Recorded-response deterministic validation does not establish identical fresh stochastic performance or a new task success rate."}
    began = time.monotonic()
    try:
        report["contracts"] = contracts(fixture)
        require(report["contracts"]["passed"], "Prompt/schema/configuration contract mismatch")
        if args.mode in ("reset", "replay"):
            replay(fixture, args, report)
        else:
            report.update(report["contracts"])
    except Exception as exc:
        report.update(passed=False, error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
    finally:
        imported = {}
        for name, module in tuple(sys.modules.items()):
            path = getattr(module, "__file__", None)
            if name.startswith("gpt_field") and path and Path(path).is_file():
                resolved = Path(path).resolve()
                imported[name] = {"path": str(resolved), "sha256": file_digest(resolved),
                                  "inside_package": resolved.is_relative_to(ROOT)}
        report["imported_runtime_modules"] = imported
        if any(not item["inside_package"] for item in imported.values()):
            report.update(passed=False, import_isolation_error="A gpt_field module came from outside the package")
        report.update(elapsed_s=time.monotonic() - began, finished_at_utc=datetime.now(timezone.utc).isoformat())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"report": str(args.output), "passed": report["passed"], "error": report.get("error")}), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
