"""Launcher behavior checks; no credentials, model calls, or simulator execution."""
from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("standalone_launch_under_test", PACKAGE / "scripts/launch.py")
launch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launch)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    root = tmp_path / "independent package with spaces"
    (root / "tasks/t04_can_obstacle").mkdir(parents=True)
    (root / "tasks/t04_can_obstacle/initial_observation.sha256").write_text("1" * 64 + "\n")
    (root / ".venv-sim/bin").mkdir(parents=True)
    (root / ".venv-sim/bin/python").touch()
    (root / "third_party/LIBERO/libero").mkdir(parents=True)
    monkeypatch.setattr(launch, "ROOT", root)
    return root


def forbid(*args, **kwargs):
    raise AssertionError("Offline launcher mode must not read credentials or launch live work")


@pytest.fixture
def offline_only(monkeypatch):
    import gpt_field.chatgpt_auth as auth
    monkeypatch.setattr(auth, "TokenStore", forbid)
    monkeypatch.setattr(launch.subprocess, "Popen", forbid)
    monkeypatch.setattr(launch.subprocess, "call", forbid)


def read_command(capsys):
    return json.loads(capsys.readouterr().out)["command"]


def value(command, flag):
    return command[command.index(flag) + 1]


@pytest.mark.parametrize("name", ["t04", "t04_can_obstacle"])
def test_custom_task_aliases_keep_exact_scene(workspace, offline_only, capsys, name):
    output = workspace / "new result with spaces"
    assert launch.main(["--task", name, "--show-command", "--output", str(output)]) == 0
    command = read_command(capsys)
    assert value(command, "--task") == "libero_10_t4"
    assert value(command, "--task-bddl-override") == str(workspace / "tasks/t04_can_obstacle/custom_task.bddl")
    assert value(command, "--initial-state-override") == str(workspace / "tasks/t04_can_obstacle/initial_state.npy")
    assert value(command, "--expected-initial-observation-sha256") == "1" * 64
    assert value(command, "--review-dir") == str(output / "review")
    assert value(command, "--output") == str(output / "trial")
    assert not output.exists()
    assert not (workspace / ".private").exists()


@pytest.mark.parametrize("name", ["libero_10_t0", "libero_10_t4", "libero_10_t8", "drawer_bowl"])
def test_official_task_does_not_inherit_can_scene(workspace, offline_only, capsys, name):
    assert launch.main(["--task", name, "--show-command"]) == 0
    command = read_command(capsys)
    assert value(command, "--task") == name
    assert "--task-bddl-override" not in command
    assert "--initial-state-override" not in command
    assert len(value(command, "--expected-initial-observation-sha256")) == 64


def test_default_live_command_retains_recorded_settings(workspace, offline_only, capsys):
    assert launch.main(["--show-command"]) == 0
    report = json.loads(capsys.readouterr().out)
    command = report["command"]
    assert command[3] == "start"
    assert value(command, "--reasoning-effort") == "high"
    assert value(command, "--request-deadline-s") == "180"
    assert value(command, "--episode-index") == "0"
    assert value(command, "--sim-python") == str(workspace / ".venv-sim/bin/python")
    assert value(command, "--libero-root") == str(workspace / "third_party/LIBERO")
    assert all(flag in command for flag in ["--auto-approve", "--planning-video", "--stream-progress"])
    assert "--stop-after-steps" not in command
    assert report["transit_command_m"] == .1
    assert report["contact_command_m"] == .005
    assert report["episode_cap"] is None
    assert report["automatic_retries"] == 0


@pytest.mark.parametrize("extra", [["--episode-index", "1"],
                                  ["--expected-initial-observation-sha256", "2" * 64]])
def test_custom_scene_cannot_silently_change_reset(workspace, offline_only, extra):
    with pytest.raises(SystemExit) as exc:
        launch.main(["--task", "t04", "--show-command", *extra])
    assert exc.value.code == 2


def test_list_tasks_requires_no_runtime_or_auth(workspace, offline_only, capsys):
    assert launch.main(["--list-tasks"]) == 0
    output = capsys.readouterr().out
    assert "t04_can_obstacle" in output
    assert all(f"libero_10_t{i}" in output for i in range(10))
    assert not (workspace / ".private").exists()
    assert not (workspace / "runs").exists()


def test_preflight_is_isolated_and_has_no_credential_arguments(workspace, offline_only, monkeypatch):
    calls = []
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-key")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5")
    monkeypatch.setenv("PYTHONPATH", "/unrelated/source")
    monkeypatch.setenv("GPT_FIELD_USER_CHECK_TRANSIT_ACTION_M", ".02")
    monkeypatch.setattr(launch.subprocess, "call", lambda command, **kwargs: calls.append((command, kwargs)) or 0)
    assert launch.main(["--preflight", "--task", "libero_10_t8", "--gpu", "4"]) == 0
    command, options = calls.pop()
    assert command[3] == "preflight"
    assert all(flag not in command for flag in ["--store-dir", "--profile", "--auto-approve", "--output"])
    env = options["env"]
    assert "OPENAI_API_KEY" not in env and "CUDA_VISIBLE_DEVICES" not in env
    assert env["PYTHONPATH"] == str(workspace / "src")
    assert env["GPT_FIELD_USER_CHECK_TRANSIT_ACTION_M"] == "0.10"
    assert env["MUJOCO_EGL_DEVICE_ID"] == "4"
    assert env["MUJOCO_GL"] == "egl"
    assert env["LIBERO_CONFIG_PATH"] == str(workspace / ".local/libero_config")
    assert options["cwd"] == workspace
    assert not (workspace / ".private").exists()
    assert not (workspace / "runs").exists()


def test_existing_output_is_refused_before_auth(workspace, offline_only):
    output = workspace / "existing"
    output.mkdir()
    marker = output / "keep.txt"
    marker.write_text("unchanged")
    with pytest.raises(SystemExit) as exc:
        launch.main(["--output", str(output)])
    assert exc.value.code == 2
    assert marker.read_text() == "unchanged"


@pytest.fixture
def fake_live(workspace, monkeypatch):
    import gpt_field.chatgpt_auth as auth
    class Store:
        def __init__(self, path):
            self.path = path
        def status(self, profile):
            return {"connected": True}
    monkeypatch.setattr(auth, "TokenStore", Store)
    handlers = {}
    monkeypatch.setattr(launch.signal, "signal", lambda sig, callback: handlers.__setitem__(sig, callback))
    class Child:
        pid = 12345
        stdout = io.StringIO("finished\n")
        def __init__(self):
            self.signals = []
        def send_signal(self, sig):
            self.signals.append(sig)
        def wait(self):
            return 3
    return handlers, Child


def test_signal_before_spawn_prevents_launch(workspace, fake_live, monkeypatch):
    handlers, _ = fake_live
    def register(sig, callback):
        handlers[sig] = callback
        if sig == signal.SIGTERM:
            callback(sig, None)
    monkeypatch.setattr(launch.signal, "signal", register)
    monkeypatch.setattr(launch.subprocess, "Popen", forbid)
    output = workspace / "stopped before launch"
    assert launch.main(["--output", str(output)]) == 130
    state = json.loads((output / "launch.json").read_text())
    assert state["status"] == "user_stop"
    assert "runner_pid" not in state
    assert not (output / "runner.log").exists()


def test_signal_during_popen_is_forwarded_once(workspace, fake_live, monkeypatch):
    handlers, Child = fake_live
    child = Child()
    def start(command, **options):
        assert options["start_new_session"] is True
        handlers[signal.SIGINT](signal.SIGINT, None)
        return child
    monkeypatch.setattr(launch.subprocess, "Popen", start)
    output = workspace / "stopped during spawn"
    assert launch.main(["--output", str(output)]) == 3
    assert child.signals == [signal.SIGINT]
    assert json.loads((output / "launch.json").read_text())["returncode"] == 3


def test_active_trial_signal_uses_boundary_stop_file(workspace, fake_live, monkeypatch):
    handlers, Child = fake_live
    output = workspace / "boundary stop"
    child = Child()
    def lines():
        (output / "trial").mkdir()
        handlers[signal.SIGINT](signal.SIGINT, None)
        handlers[signal.SIGINT](signal.SIGINT, None)
        yield "stopped at feedback boundary\n"
    child.stdout = lines()
    monkeypatch.setattr(launch.subprocess, "Popen", lambda *args, **kwargs: child)
    assert launch.main(["--output", str(output)]) == 3
    assert child.signals == []
    assert json.loads((output / "trial/operator_stop.request.json").read_text())["reason"] == "operator signal"
    assert "stopped at feedback boundary" in (output / "runner.log").read_text()


def test_shell_launches_from_unrelated_directory(tmp_path):
    env = {**os.environ, "SPEEDUP_PYTHON": sys.executable, "PYTHONPATH": "/unrelated/source",
           "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(["bash", str(PACKAGE / "run.sh"), "--task", "libero_10_t8", "--show-command",
                             "--output", str(tmp_path / "output with spaces")],
                            cwd=tmp_path, env=env, text=True, capture_output=True, check=True)
    report = json.loads(result.stdout)
    assert value(report["command"], "--task") == "libero_10_t8"
    assert report["command"][2] == str(PACKAGE / "scripts/evaluate_agent_speedup_v2_user_check.py")
    assert not (tmp_path / "output with spaces").exists()
