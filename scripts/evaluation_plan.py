#!/usr/bin/env python3
"""Export the M6 paired evaluation to JSON. This tool never starts a worker or contacts a model.

Each job has a safe run.py dry_run_argv preview and a separate live_argv for later evaluation.
Both use the job's cwd and the plan's common environment overrides. Execute pairs serially in
the listed order on one machine. A source hash does not verify installed assets or credentials.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
TRACE_MS = 10_000
MODEL = "gpt-6.2-astra"
METRICS = {"libero": "collision_free_success", "dynamic": "strict_dynamic_success",
           "dynamic_ce": "stress_only", "robolab": "official_success"}

# Both fixed-response comparisons and live evaluations use this inventory.
DYNAMIC_MAIN = {f"{task}_init{i}": (task, i) for task in ("belt_pick", "belt_place") for i in range(3)}
DYNAMIC_MAIN["turntable_slot_init0"] = ("turntable_slot", 0)
DYNAMIC_STRESS = {"ce1_move_stop_reach_init0": ("ce1_move_stop_reach", 0),
                  "ce2_midflight": ("ce2_midflight", 0), "ce3_elbow_crossing": ("ce3_elbow_crossing", 0)}


def source_hash(root):
    """Match M0's comparison_source_sha256 without importing either checkout."""
    names = [p.relative_to(root).as_posix() for d in ("src", "scripts", "configs", "suites")
             for p in (root / d).rglob("*") if p.suffix in (".py", ".json")]
    digest = sha256()
    for name in sorted(["run.py", *names]):
        digest.update(name.encode() + b"\0" + sha256((root / name).read_bytes()).digest())
    return digest.hexdigest()


def cases(libero, tasks):
    if libero != [[f"t{t:02d}", e] for e in range(10) for t in range(10)]:
        raise ValueError("unexpected LIBERO episodes or order")
    if len(tasks) != 120 or tasks != sorted(set(tasks)) or not all(
            task.isidentifier() and task.endswith("Task") for task in tasks):
        raise ValueError("unexpected RoboLab manifest")
    for task, episode in libero:
        yield "libero", task, {"episode": episode}
    for group, manifest in (("dynamic", DYNAMIC_MAIN), ("dynamic_ce", DYNAMIC_STRESS)):
        for task, init in manifest.values():
            yield group, task, {"init": init}
    for task in tasks:
        yield "robolab", task, {"num-runs": 1, "seed": 0, "instruction-type": "default"}


def job(side, checkout, gpu, out, profile, task, settings):
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"existing result path {out}")
    entry = [sys.executable, str(checkout / "run.py")]
    args = [profile, "--task", task, "--model", MODEL, "--effort", "high"]
    for flag, value in settings.items():
        args.extend(["--" + flag, str(value)])
    host = profile == "robolab"
    # The old RoboLab CLI has neither switch. C fixes the budget and its client defaults to this tier.
    if not (host and side == "previous"):
        args += ["--service-tier", "default", "--trace-budget-ms", str(TRACE_MS)]
    if host:
        args += ["--max-calls", "0", "--max-wall", "0", "--task-dirs", "benchmark",
                 "--device", "cuda:0", f"--kit_args=--/renderer/activeGpu={gpu}",
                 "--video-mode", "none", "--output-folder-name", str(out)]
    else:
        args += ["--max-calls", "8", "--max-wall", "900", "--gpu", str(gpu), "--out", str(out)]
    return dict(side=side, cwd=str(checkout), out=str(out), dry_run_argv=entry + ["--dry-run"] + args,
                live_argv=entry + args)


def plan(gpu, previous, current, out_root):
    m0 = json.loads((ROOT / "docs/M0_INPUTS.json").read_bytes())
    robo = json.loads((ROOT / "docs/ROBO_TASKS.json").read_bytes())
    reference = m0["sources"]["v1"]
    paths = {"previous": (previous or ROOT / ".cache/one/baseline").resolve(),
             "current": current.resolve()}
    if gpu < 0 or paths["previous"] == paths["current"]:
        raise ValueError("expected a nonnegative GPU and two distinct checkouts")
    old_hash = None
    if previous is not None or paths["previous"].exists():
        old_hash = source_hash(paths["previous"])
        if old_hash != reference["comparison_source_sha256"]:
            raise ValueError(f"previous checkout does not match {reference['commit']}")
    new_hash = source_hash(paths["current"])
    if new_hash == reference["comparison_source_sha256"]:
        raise ValueError("current checkout is also the previous source")
    checkpoint = os.environ.get("REHAM_SAM3_CHECKPOINT") or paths["current"] / "artifacts/models/sam3.1_multiplex.pt"
    env = dict(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="4",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH="", REHAM_SAM3_CHECKPOINT=str(Path(checkpoint).expanduser().absolute()))
    for robot in ("panda", "droid"):
        env[f"REHAM_{robot.upper()}_PYTHON"] = str(paths["current"] / f".venv-{robot}/bin/python")
    pairs = []
    out_root = out_root.resolve()
    for i, (group, task, settings) in enumerate(cases(m0["cases"]["libero"], robo["tasks"])):
        profile = "dynamic" if group == "dynamic_ce" else group
        name = f"{group}/{task}_" + "_".join(f"{k}{v}" for k, v in settings.items())
        order = ("previous", "current") if i % 2 == 0 else ("current", "previous")
        jobs = [job(s, paths[s], gpu, out_root / name / s, profile, task, settings) for s in order]
        pairs.append(dict(id=name, group=group, profile=profile, task=task, settings=settings, jobs=jobs))
    counts = Counter(p["group"] for p in pairs)
    if counts != dict(libero=100, dynamic=7, dynamic_ce=3, robolab=120) or len({p["id"] for p in pairs}) != len(pairs):
        raise ValueError("unexpected paired benchmark inventory")
    return dict(dry_run=True, executed=0, live_calls=0, gpu=gpu, env=env,
                previous_commit=reference["commit"], previous_verified=old_hash is not None,
                source_sha256={"previous": old_hash, "current": new_hash}, robolab_source=robo["source"],
                model=MODEL, effort="high", service_tier="default", nominal_trace_ms=TRACE_MS,
                budgets=dict(
                    previous_panda="10000 ms per TRACE request. Straight and full requests are separate. "
                                   "The search clock restarts after screening and external seeds have 2 s.",
                    previous_robolab="P_TRACE_SEARCH.budget_ms fixes 10000 ms per TRACE request. "
                                     "Straight and full requests are separate. Client tier defaults to default.",
                    current="10000 ms shared across straight, seeds, search and retries. Host limits and "
                            "physical evidence expiry can shorten it. Replayed physics is not double charged.",
                    episode="Panda allows 8 calls and 900 wall seconds. RoboLab uses host limits with no "
                            "additional client caps. Only Dynamic advances simulation for measured waits."),
                metrics=METRICS, robolab_secondary="official Score(total), separate from raw subtask progress",
                counts=counts, pair_count=len(pairs), planned_runs=2 * len(pairs), pairs=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dry-run", action="store_true", help="the only mode, also the default")
    parser.add_argument("--gpu", type=int, required=True, help="physical PCI index for both sides")
    parser.add_argument("--previous", type=Path, help="verify e8c27b9 here, else auto-detect .cache/one/baseline")
    parser.add_argument("--current", type=Path, default=ROOT)
    parser.add_argument("--out-root", type=Path, default=ROOT / "runs/one_system/m6", help="future result paths")
    parser.add_argument("--output", type=Path, help="create one new JSON file instead of printing to stdout")
    args = parser.parse_args()
    try:
        data = json.dumps(plan(args.gpu, args.previous, args.current, args.out_root), indent=2)
        if args.output:
            with args.output.open("x") as stream:
                print(data, file=stream)
        else:
            print(data)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
