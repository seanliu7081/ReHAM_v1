#!/usr/bin/env python3
"""Run fixed responses on two independent source checkouts. No online requests."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from evaluation_plan import DYNAMIC_MAIN, DYNAMIC_STRESS, source_hash
from reham.agent.policy import DEFAULT_POLICY, trace_budget_arg
from reham.offline.evidence import (
    _same_rotation, check_compensation, check_contracts, check_gate_timing, check_guard_stop,
    check_model_windows, check_physical_steps,
    check_recorded_replies, check_session, check_simulator, require, rows, runner_build, single,
)
from reham.offline.terminal import terminal_window


CASES = {**DYNAMIC_MAIN, **DYNAMIC_STRESS}


def check_baseline(previous):
    reference = json.loads((ROOT / "docs/M0_INPUTS.json").read_bytes())["sources"]["v1"]
    if source_hash(previous) != reference["comparison_source_sha256"]:
        raise ValueError(f"baseline is not the recorded checkout {reference['commit']}")


def common_checkpoint(current):
    override = os.environ.get("REHAM_SAM3_CHECKPOINT")
    return Path(override or current / "artifacts/models/sam3.1_multiplex.pt").expanduser().resolve(strict=True)


def responses(root, case):
    task, _ = CASES[case]
    if task == "ce3_elbow_crossing":
        # Translate the public displacement instruction, never the obstacle's privileged motion.
        rows = [dict(s="exec", why="Translate in world coordinates.", boxes=None, meas=[],
                     ops=["T d 0.05,0.32,-0.06 keep"]),
                dict(s="done", why="Motion requested.", boxes=None, meas=[], ops=[])]
    else:
        rows = json.loads((root / "suites" / "reham_dyna" / (case + ".json")).read_bytes())
    if len(rows) != 2 or [r["s"] for r in rows] != ["exec", "done"]:
        raise ValueError(f"unexpected fixed queue for {case}")
    # Give either policy one additional response if it requests a settled review.
    return rows + [dict(rows[-1], why="Review the final observation.")]


def paired_inputs(previous, current, case):
    a, b = [responses(root, case) for root in (previous, current)]
    normalized = [dict(r, meas=[line.replace(": ext ", ": external ") for line in r["meas"]]) for r in a]
    if normalized != b:
        raise ValueError(f"different response content for {case}")
    return {key: (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()
            for key, value in (("previous", a), ("current", b))}


def latency(case):
    # CE3's crossing starts at reset. Leave computation compensation active.
    return 0. if case == "ce3_elbow_crossing" else 4.


def run(folder, previous, current, case, gpu, trace_ms=None):
    task, init = CASES[case]
    queues = paired_inputs(previous, current, case)
    dest = folder / case
    dest.mkdir(parents=True, exist_ok=False)
    order = list(queues)
    if list(CASES).index(case) % 2:
        order.reverse()
    for side in order:
        code = previous if side == "previous" else current
        reply = dest / f"{side}.json"
        reply.write_bytes(queues[side])
        command = [sys.executable, str(code / "run.py"), "dynamic", "--task", task, "--init", str(init),
                   "--gpu", str(gpu), "--max-calls", "3", "--sim-model-latency", str(latency(case)),
                   "--replay-responses", str(reply), "--trace-dump-snapshots", "--out", str(dest / side)]
        if trace_ms is not None:
            command.extend(["--trace-budget-ms", str(trace_ms)])
        (dest / f"{side}.argv.json").write_text(json.dumps(command, indent=2))
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
                   CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="4",
                   MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        env.pop("PYTHONPATH", None)
        env["REHAM_SAM3_CHECKPOINT"] = str(common_checkpoint(current))
        print(f"{case} {side} on GPU {gpu}", file=sys.stderr, flush=True)
        with (dest / f"{side}.log").open("xb") as log:
            subprocess.run(command, cwd=code, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def summary_result(dest, case, side, wire, s, events):
    path = dest / side
    n = s["sim_steps"]
    judge = s["carrier_score"]
    clock, replay = s["clock"], s["model"]
    if ((s["task"], s["init"]) != CASES[case] or clock["sim_model_latency"] != latency(case)
            or clock["realtime_factor"] != 1 or replay["live_model_calls"] != 0
            or not 0 < replay["calls"] == replay["replayed"] <= 3
            or replay["replay_sha256"] != sha256(wire).hexdigest() or (dest / f"{side}.json").read_bytes() != wire):
        raise ValueError(f"{path} has mismatched replay, clock or task")
    if (s["step_audit"] != dict(actual_steps=n, receipts=n, unguarded_steps=0, pending_postchecks=0)
            or s["step_ledger"] != dict(issued=n, executed=n, acknowledged=n, unresolved=0)):
        raise ValueError(f"{path} physical step audit failed")
    window = terminal_window(s, events, allow_stop=True, previous=side == "previous")
    goal = s["policy_finished"] and window.passed == 10 and judge["final_stable_10"]
    strict = goal and judge["scene_collision_free"]
    if (s["scene_collision_free"] != judge["scene_collision_free"]
            or goal != s["success"] or strict != s["strict_dynamic_success"]):
        raise ValueError(f"{path} strict result disagrees with endpoint audit")
    stops = [r for r in events if r["event"] == "v3_segment_end" and not r["result"]["ok"]]
    return dict(strict=strict, status=s["status"], stable=judge["final_stable_10"], clean=s["scene_collision_free"],
                calls=replay["calls"], steps=n, terminal=window.executed, terminal_passed=window.passed,
                policy_stopped=window.stopped and not any(e["event"] == "terminal_settle_stop" for e in events),
                policy_finished=s["policy_finished"], failed_terminal_post=window.failed_post,
                compensation=clock["extra_steps"],
                policy_s=s["wall_s_policy"], replay_sha256=replay["replay_sha256"],
                policy_sha256=s.get("policy", {}).get("policy_sha256"),
                driver_sha256=s.get("policy", {}).get("driver_sha256"),
                adapter_sha256=s.get("policy", {}).get("adapter_sha256"),
                detector_assets=s.get("segmenter", {}).get("assets"),
                first_failed_segment=None if not stops else
                dict(time_step=stops[0]["step"], reason=stops[0]["result"]["reason"]),
                solver_ms=[r["solve_ms"] for r in events if r["event"] == "trace_result"],
                material={k: judge[k] for k in ("bilateral_contact", "physically_lifted", "physically_released")
                          if k in judge})


def result(dest, case, side, wire, *, build):
    """Check a side against its independently selected checkout, including failed trials."""
    path = dest / side
    s = json.loads((path / "summary.json").read_bytes())
    require(s["build"] == build, f"{side} build differs from the selected checkout")
    previous = side == "previous"
    events = rows(path / "events.jsonl")
    record = summary_result(dest, case, side, wire, s, events)
    check_simulator(path, s, dynamic=True, previous=previous)
    settings = json.loads((path / "args.json").read_bytes())
    clock = s["clock"]
    require(settings["suite"] == "reham_dyna" and (settings["task"], settings["init"]) == CASES[case]
            and settings["sim_model_latency"] == latency(case) and settings["realtime_factor"] == 1.
            and math.isclose(clock["control_dt_s"], .05), "wrong task settings or physical clock")
    steps = rows(path / "steps.jsonl")
    active = record["steps"] - record["terminal"]
    interrupted = record["policy_stopped"]
    if interrupted:
        check_guard_stop(s, events, steps)
    interrupted_at = active if interrupted else None
    replies = json.loads(wire)[:record["calls"]]
    contracts = check_contracts(events, replies, previous=previous, interrupted_at=interrupted_at)
    require(s["replay_sha256"] == record["replay_sha256"] and
            (not s["policy_finished"] or replies[-1]["s"] == "done"), "mismatched replay endpoint")
    if record["strict"]:
        require(any(r["event"] == "v3_segment_end" for r in events), "no recorded action before success")
    extra = clock["extra_steps"]
    if previous:
        # The fixed baseline only logged a clock_wait phase, not per-step reasons,
        # model-return windows, raw model replies, or predictions in its ledger.
        require(s["placement"] == settings["placement"] == "reham_dyna"
                and s["dyna_parts"] == sorted(settings["dyna_parts"].split(","))
                == ["cert4d", "moving_contact", "reloc", "replan", "twist"]
                and not s["local_standoff_recert"] and not settings["local_standoff_recert"]
                and not s.get("policy") and not any(r["event"] == "session" for r in events),
                "wrong baseline placement or policy")
        budget = round(latency(case) / clock["control_dt_s"])
        expected = budget * record["calls"]
        require(expected - (budget if interrupted and contracts < len(replies) else 0) <= extra.get("model", 0) <= expected
                and sum(r["phase"] == "clock_wait" for r in steps) == sum(extra.values())
                and all(type(value) is int and value >= 0 for value in extra.values()),
                "baseline clock compensation does not reconcile")
        evidence = "build, replay digest, contracts, actuator audit and aggregate clock only"
    else:
        start = check_session(events, s["policy"], owner="policy", dt=.05, wait_rate=1.)
        end = single([r for r in events if r["event"] == "policy_end"], "policy end")
        record["gate_timing_ms"] = check_gate_timing(end)
        require("detector_assets" in end and end["detector_assets"] == record["detector_assets"]
                and all(start["parameters"][k] == settings[k]
                        for k in ("trace_budget_ms", "model", "effort", "service_tier")),
                "current session and runtime settings differ")
        require(all(r["episode"] == s["init"] for r in steps), "mixed episode IDs")
        check_recorded_replies(path, replies)
        check_compensation(steps, events, extra)
        check_model_windows(events, start, len(replies), extra, interrupted_at=interrupted_at,
                            model_ticks=round(latency(case) / start["dt_s"]))
        evidence = "build, session, archived replies, contracts, actuator audit and per-step clock"
    record.update(build=build, contracts=contracts, evidence=evidence)
    return record


def verify_pair(dest, records, trace_ms):
    args = {}
    for side, record in records.items():
        path = dest / side
        args[side] = data = json.loads((path / "args.json").read_bytes())
        # The immutable M0 checkout defaults to 2 s, the unified policy to 10 s.
        expected = trace_ms if trace_ms is not None else (2000. if side == "previous" else DEFAULT_POLICY.trace_budget_ms)
        if (data["max_calls"] != 3 or data["cap_control_s"] is not None or data["cap_calls"] is not None
                or data["max_wall"] != 900. or data["trace_device"] != "cuda:0"
                or data["trace_budget_ms"] != expected):
            raise ValueError("mismatched control or planner budget")
        steps, audit = [[json.loads(line) for line in (path / file).read_bytes().splitlines()]
                        for file in ("steps.jsonl", "step_audit.jsonl")]
        check_physical_steps(steps, audit, side, record["steps"], record["terminal"],
                             record.get("failed_terminal_post"))
        record.update(gpu=data["gpu"], trace_budget_ms=data["trace_budget_ms"],
                      postchecks=dict(Counter(t["post_status"] for t in audit)))
    if args["previous"]["gpu"] != args["current"]["gpu"]:
        raise ValueError("different GPU in a comparison pair")


def check_current(current, trace_ms, records):
    """Resolve the chosen checkout independently of any local package on sys.path."""
    code = """import json, sys
from dataclasses import replace
sys.path.insert(0, 'src')
from reham.agent.policy import DEFAULT_POLICY, source_digest
from reham.perception.assets import SAM_PACKAGE, detector_input
p = DEFAULT_POLICY if sys.argv[1] == 'None' else replace(DEFAULT_POLICY, trace_budget_ms=float(sys.argv[1]))
with detector_input(sys.argv[2], SAM_PACKAGE) as (_, assets):
    print(json.dumps(dict(policy_sha256=p.manifest()['policy_sha256'], detector_assets=assets,
                          driver_sha256=source_digest('src/reham/robots/panda'),
                          adapter_sha256=source_digest('src/reham/benchmarks/mujoco'))))"""
    expected = json.loads(subprocess.check_output(
        [sys.executable, "-I", "-B", "-c", code, str(trace_ms), str(common_checkpoint(current))],
        cwd=current, text=True))
    for record in records:
        if any(record[k] != v for k, v in expected.items()):
            raise ValueError("current policy, driver, adapter or detector differs from the selected checkout")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--previous", required=True, type=Path, help="configured e8c27b9 checkout")
    parser.add_argument("--current", type=Path, default=ROOT)
    parser.add_argument("--case", action="append", choices=CASES, help="repeat for disjoint workers")
    parser.add_argument("--run", action="store_true", help="run the selected pairs before reporting")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--trace-budget-ms", type=trace_budget_arg,
                        help="set and verify a common nominal cap on both sides, otherwise use each default")
    args = parser.parse_args()
    if args.run != (args.gpu is not None) or (args.run and args.gpu < 0):
        parser.error("--run must be paired with a nonnegative --gpu")
    out, previous, current = [p.resolve() for p in (args.folder, args.previous, args.current)]
    cases = args.case or list(CASES)
    if len(cases) != len(set(cases)) or previous == current:
        parser.error("choose distinct cases and source checkouts")
    check_baseline(previous)
    builds = {side: runner_build(folder) for side, folder in (("previous", previous), ("current", current))}
    require(builds["previous"] != builds["current"], "identical builds cannot form an independent comparison")
    records = {}
    for case in cases:
        if args.run:
            run(out, previous, current, case, args.gpu, args.trace_budget_ms)
        records[case] = {k: result(out / case, case, k, wire, build=builds[k])
                         for k, wire in paired_inputs(previous, current, case).items()}
        verify_pair(out / case, records[case], args.trace_budget_ms)
    check_current(current, args.trace_budget_ms, [pair["current"] for pair in records.values()])
    print(json.dumps(records, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
