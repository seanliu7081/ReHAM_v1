#!/usr/bin/env python3
"""Portable launcher for the frozen 100 mm obstacle-map harness."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CUSTOM_TASK = "t04_can_obstacle"
CUSTOM_ALIAS = "t04"


def task_options(name, episode_index, expected=None):
    from gpt_field.agent_speedup_v2_tasks import resolve_v2_task
    if name in (CUSTOM_TASK, CUSTOM_ALIAS):
        if episode_index != 0:
            raise ValueError("The packaged can-obstacle scene contains initial state 0 only.")
        data = ROOT / "tasks" / CUSTOM_TASK
        known = (data / "initial_observation.sha256").read_text().strip()
        if expected is not None and expected != known:
            raise ValueError("The packaged can-obstacle reset hash cannot be overridden.")
        return "libero_10_t4", [
            "--task-bddl-override", str(data / "custom_task.bddl"),
            "--initial-state-override", str(data / "initial_state.npy"),
            "--expected-initial-observation-sha256", known,
        ]
    task = resolve_v2_task(name)
    expected = expected or task.frozen_reset_sha256.get(episode_index)
    if expected is None:
        raise ValueError("This initial state has no reference hash; supply --expected-initial-observation-sha256.")
    return task.key, ["--expected-initial-observation-sha256", expected]


def build_command(args, output=None):
    task, scene = task_options(args.task, args.episode_index, args.expected_initial_observation_sha256)
    command = [sys.executable, "-u", str(ROOT / "scripts/evaluate_agent_speedup_v2_user_check.py"),
               "preflight" if args.preflight else "start", "--task", task,
               "--episode-index", str(args.episode_index), "--sim-python", str(args.sim_python.resolve()),
               "--libero-root", str(args.libero_root.resolve()), "--reasoning-effort", "high",
               "--request-deadline-s", "180", "--stream-progress", *scene]
    if args.no_video:
        command.append("--no-video")
    else:
        command.append("--planning-video")
    if not args.preflight:
        command.extend(["--auto-approve", "--review-dir", str(output / "review"),
                        "--output", str(output / "trial"), "--store-dir", str(args.store_dir.resolve())])
        if args.profile:
            command.extend(["--profile", args.profile])
    return command


def save(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default=CUSTOM_TASK,
                        help="t04_can_obstacle (default), or a name from --list-tasks")
    parser.add_argument("--list-tasks", action="store_true")
    parser.add_argument("--episode-index", type=int, choices=range(50), default=0)
    parser.add_argument("--output", type=Path, help="Fresh run folder; contains review/, trial/, and runner.log")
    parser.add_argument("--gpu", type=int, default=int(os.environ.get("MUJOCO_EGL_DEVICE_ID", "0")),
                        help="Physical EGL GPU index (default: inherited setting or 0)")
    parser.add_argument("--sim-python", type=Path, default=ROOT / ".venv-sim/bin/python")
    parser.add_argument("--libero-root", type=Path, default=ROOT / "third_party/LIBERO")
    parser.add_argument("--store-dir", type=Path, default=ROOT / ".private/chatgpt_plan",
                        help="Private ChatGPT subscription credential store; never committed")
    parser.add_argument("--profile")
    parser.add_argument("--expected-initial-observation-sha256")
    parser.add_argument("--preflight", action="store_true", help="Offline contract check: no simulator or model calls")
    parser.add_argument("--show-command", action="store_true", help="Print the command without running it")
    parser.add_argument("--no-video", action="store_true", help="Disable video; baseline default records planning video")
    args = parser.parse_args(argv)
    if args.list_tasks:
        from gpt_field.agent_speedup_v2_tasks import list_v2_tasks
        print(f"{CUSTOM_TASK:24s} Two mugs to plates, with the recorded can obstacle (alias: t04)")
        for task in list_v2_tasks():
            print(f"{task.key:24s} {task.prompt}")
        return 0
    output = (args.output or ROOT / "runs" /
              (args.task + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))).resolve()
    try:
        command = build_command(args, output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    env = os.environ.copy()
    env.pop("OPENAI_API_KEY", None)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.update(PYTHONPATH=str(ROOT / "src"), PYTHONDONTWRITEBYTECODE="1",
               GPT_FIELD_USER_CHECK_TRANSIT_ACTION_M="0.10", MUJOCO_GL="egl",
               MUJOCO_EGL_DEVICE_ID=str(args.gpu),
               LIBERO_CONFIG_PATH=str(ROOT / ".local/libero_config"))
    if args.show_command:
        print(json.dumps({"command": command, "transit_command_m": 0.10,
                          "contact_command_m": 0.005, "reasoning_effort": "high",
                          "model": "gpt-6-astra", "episode_cap": None,
                          "automatic_retries": 0}, indent=2))
        return 0
    if args.preflight:
        return subprocess.call(command, cwd=ROOT, env=env)
    if output.exists():
        parser.error("Choose a fresh --output directory; existing runs are never overwritten.")
    if not args.sim_python.is_file() or not (args.libero_root / "libero").is_dir():
        parser.error("Simulator setup missing. Run ./setup.sh before launching a task.")
    from gpt_field.chatgpt_auth import AuthError, TokenStore
    try:
        connected = TokenStore(args.store_dir).status(args.profile).get("connected", False)
    except AuthError as exc:
        parser.error(str(exc))
    if not connected:
        parser.error("No subscription login in this store. Run ./login.sh login, or pass --store-dir PATH.")
    output.mkdir(parents=True)
    state = {"status": "starting", "started_at_utc": datetime.now(timezone.utc).isoformat(),
             "task_argument": args.task, "command": command,
             "transit_command_m": 0.10, "contact_command_m": 0.005,
             "model": "gpt-6-astra", "reasoning_effort": "high", "billing": "chatgpt_subscription",
             "automatic_episode_retries": 0, "episode_cap": None,
             "launcher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    save(output / "launch.json", state)
    child = None
    stopped = False
    stop_forwarded = False

    def forward_stop():
        nonlocal stop_forwarded
        if stop_forwarded:
            return
        trial = output / "trial"
        if trial.is_dir():
            save(trial / "operator_stop.request.json", {
                "at_utc": datetime.now(timezone.utc).isoformat(), "reason": "operator signal"})
            stop_forwarded = True
        elif child is not None:
            child.send_signal(signal.SIGINT)
            stop_forwarded = True

    def stop(signum, frame):
        nonlocal stopped
        if stopped:
            return
        stopped = True
        forward_stop()
        print("Stop requested; waiting for the current operation to return.", flush=True)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    print(f"Run directory: {output}", flush=True)
    print(f"Stop: touch {output / 'trial/operator_stop.request.json'}", flush=True)
    if stopped:
        state.update(status="user_stop", returncode=130,
                     finished_at_utc=datetime.now(timezone.utc).isoformat())
        save(output / "launch.json", state)
        return 130
    with (output / "runner.log").open("x") as log:
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
        # A signal can arrive inside Popen, before child is assigned. Forward
        # that pending stop once the process handle is available.
        if stopped:
            forward_stop()
        state.update(status="running", runner_pid=child.pid)
        save(output / "launch.json", state)
        for line in child.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        code = child.wait()
    state.update(status="finished", returncode=code,
                 finished_at_utc=datetime.now(timezone.utc).isoformat())
    save(output / "launch.json", state)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
