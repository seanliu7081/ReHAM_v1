"""Offline checks for the paired live-evaluation inventory. Never launch a worker."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from reham.runtime.config import ROOT


@pytest.fixture
def export(tmp_path):
    # An independent checkout without native packages, a historical repository or credentials.
    for name in ("scripts/evaluation_plan.py", "docs/M0_INPUTS.json", "docs/ROBO_TASKS.json"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / name, tmp_path / name)
    (tmp_path / "run.py").write_text("raise AssertionError('worker started')\n")

    def generate(*args, ok=True):
        cmd = [sys.executable, "-IBS", str(tmp_path / "scripts/evaluation_plan.py"), "--gpu", "4", *args]
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=tmp_path.parent,
                              env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OPENAI_API_KEY="test-secret"))
        assert (proc.returncode == 0) == ok, proc.stderr
        assert "test-secret" not in proc.stdout + proc.stderr
        return proc.stdout if ok else proc.stderr
    return generate


def flag(argv, key):
    assert argv.count(key) == 1
    return argv[argv.index(key) + 1]


def test_fixed_inventory_and_paired_commands(export, tmp_path):
    raw = export("--dry-run")
    assert raw == export()
    p = json.loads(raw)
    assert p["dry_run"] and p["live_calls"] == p["executed"] == 0
    assert not p["previous_verified"] and p["source_sha256"]["previous"] is None
    assert p["previous_commit"] == "e8c27b933e8427cbc830c73b18b79ab6c376bf02"
    assert p["counts"] == dict(libero=100, dynamic=7, dynamic_ce=3, robolab=120)
    assert p["metrics"]["dynamic_ce"] == "stress_only"
    assert p["pair_count"] == len(p["pairs"]) == 230 and p["planned_runs"] == 460
    assert p["env"]["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID" and p["env"]["CUDA_VISIBLE_DEVICES"] == "4"
    pairs = p["pairs"]
    assert [[r["task"], r["settings"]["episode"]] for r in pairs[:100]] == (
        json.loads((ROOT / "docs/M0_INPUTS.json").read_bytes())["cases"]["libero"])
    assert {(r["task"], r["settings"]["init"]) for r in pairs[100:107]} == {
        (t, i) for t in ("belt_place", "belt_pick") for i in range(3)} | {("turntable_slot", 0)}
    assert [r["task"] for r in pairs[107:110]] == ["ce1_move_stop_reach", "ce2_midflight", "ce3_elbow_crossing"]
    tasks = "\n".join(r["task"] for r in pairs[110:])
    assert sha256(tasks.encode()).hexdigest() == "6df7d9cea34ddf9a9aa9e76bafc53e9e443016b9c057658af1fc9ce0edc2c326"

    outputs = set()
    for i, pair in enumerate(pairs):
        sides = ["previous", "current"]
        assert [j["side"] for j in pair["jobs"]] == (sides[::-1] if i % 2 else sides)
        for j in pair["jobs"]:
            a = j["live_argv"]
            assert j["dry_run_argv"] == a[:2] + ["--dry-run"] + a[2:]
            assert Path(a[1]) == Path(j["cwd"]) / "run.py"
            assert a[2] == pair["profile"] and flag(a, "--task") == pair["task"]
            assert not set(a) & {"--replay-responses", "--sim-model-latency", "--instruction", "--dry-run"}
            assert flag(a, "--model") == "gpt-6.2-astra" and flag(a, "--effort") == "high"
            host = a[2] == "robolab"
            if host and j["side"] == "previous":
                assert "--trace-budget-ms" not in a and "--service-tier" not in a
            else:
                assert flag(a, "--trace-budget-ms") == "10000" and flag(a, "--service-tier") == "default"
            if host:
                assert flag(a, "--device") == "cuda:0" and "--kit_args=--/renderer/activeGpu=4" in a
                assert [flag(a, k) for k in ("--seed", "--num-runs", "--instruction-type")] == ["0", "1", "default"]
            else:
                assert flag(a, "--gpu") == "4"
                key = "init" if a[2] == "dynamic" else "episode"
                assert int(flag(a, "--" + key)) == pair["settings"][key]
            assert [flag(a, k) for k in ("--max-calls", "--max-wall")] == (["0", "0"] if host else ["8", "900"])
            assert flag(a, "--output-folder-name" if host else "--out") == j["out"]
            outputs.add(j["out"])
    assert len(outputs) == 460 and not (tmp_path / "runs").exists()


def test_refuse_execution_mismatched_checkout_and_overwrites(export, tmp_path):
    assert "unrecognized arguments" in export("--run", ok=False)
    assert "nonnegative" in export("--gpu", "-1", ok=False)
    assert "distinct" in export("--previous", tmp_path, ok=False)
    old = tmp_path / "old"
    old.mkdir()
    (old / "run.py").write_text("raise AssertionError('old worker started')\n")
    assert "does not match" in export("--previous", old, ok=False)
    output = tmp_path / "plan.json"
    assert not export("--output", output)
    original = output.read_bytes()
    export("--output", output, ok=False)
    assert output.read_bytes() == original
    dest = Path(json.loads(original)["pairs"][0]["jobs"][0]["out"])
    dest.mkdir(parents=True)
    assert "existing result" in export(ok=False)
