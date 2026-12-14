"""Lock the M0 source trees and existing evidence without writing to an original repository."""
from __future__ import annotations

import argparse
from hashlib import sha1, sha256, md5
import json
from pathlib import Path
import subprocess
import tarfile


ROOT = Path(__file__).resolve().parents[3]
FAST = ROOT.parent / "agentic_trace_fast"
DYNA = ROOT.parent / "ReHAM_dyna_exec_fix"
ROBO = ROOT.parent / "ReHAM_Robolab"
V1 = "e8c27b933e8427cbc830c73b18b79ab6c376bf02"
BASELINE = ROOT / ".cache/one/baseline"
SOURCE = {
    "libero": FAST / "runs/v3_p22_gpu_libero10_full_20261206T153211Z",
    "dynamic": DYNA / "runs/p1_p2/stage_c/belt_pick",
    "robolab": ROBO / "runs/wrist_paired_v1",
}
SMOKE = ROOT / "runs/one_system/baseline"


def _read(path):
    return json.loads(path.read_text())


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args]).decode().strip()


def _freeze_sources(out):
    """Record exact source objects. The RoboLab source has local edits beyond Git HEAD."""
    tracked = _git(ROOT, "ls-tree", "-r", V1).splitlines()
    for item in tracked:
        meta, name = item.split("\t")
        data = (BASELINE / name).read_bytes()
        git_blob = b"blob " + str(len(data)).encode() + b"\0" + data
        if sha1(git_blob).hexdigest() != meta.split()[-1]:
            raise ValueError(f"v1 checkout mismatch in {name}")
    c_dirs = sorted(SOURCE["robolab"].glob("*-C"))
    manifests = {_digest(folder / "src_manifest.md5") for folder in c_dirs}
    commits = {(folder / "git-sha.txt").read_text().strip() for folder in c_dirs}
    if len(manifests) != 1 or len(commits) != 1:
        raise ValueError("C captures do not share one source snapshot")
    files = (c_dirs[0] / "src_manifest.md5").read_text().splitlines()
    with tarfile.open(out / "robolab-C-source.tar.gz", "x:gz") as archive:
        for row in files:
            signature, name = row.split(maxsplit=1)
            path = ROBO / name
            if (not path.resolve().is_relative_to(ROBO) or path.suffix not in (".py", ".sh", ".json") or
                    md5(path.read_bytes()).hexdigest() != signature):
                raise ValueError(f"RoboLab C source mismatch in {name}")
            archive.add(path, arcname=name, recursive=False)
    expected = _read(BASELINE / "configs/robolab.json")
    flags, digest = set(expected["flags"]), expected["params_sha256"]
    episodes = [*c_dirs, SMOKE / "robolab"]
    count = 0
    for root in episodes:
        for path in root.rglob("events.jsonl"):
            with path.open() as handle:
                item = next(json.loads(s) for s in handle if '"harness_version"' in s)
            if set(item["v9_flags"]) != flags or item["params_sha256"] != digest:
                raise ValueError(f"wrong feature set for {path}")
            count += 1
    return dict(v1=dict(commit=V1, matched_blobs=len(tracked)), robolab=dict(
        commit=commits.pop(), src_manifest_sha256=manifests.pop(), matched_files=len(files),
        flags=sorted(flags), params_sha256=digest, matching_episode_headers=count))


def freeze(out):
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    sources = _freeze_sources(out)
    cohort = _read(SOURCE["libero"] / "cohort.json")
    arms = _read(SOURCE["dynamic"].parent / "manifest.json")["arms"]
    sources["libero"] = {k: cohort[k] for k in ("commit", "runtime_sha256", "benchmark_commit")}
    sources["dynamic"] = {"commit": _git(DYNA, "rev-parse", "c0c4929")}
    groups = dict(libero=[SOURCE["libero"]], dynamic=[SOURCE["dynamic"]],
                  robolab=sorted(SOURCE["robolab"].glob("*-C")))
    cases = dict(libero=cohort["cases"], dynamic=[dict(arm=arm["id"], commit=arm["commit"],
                 frozen_build=Path(arm["build"]).name, recert=arm["recert"],
                 init=_read(SOURCE["dynamic"] / arm["id"] / "summary.json")["init"]) for arm in arms],
                 robolab={d.name: _read(d / "launch.json") for d in groups["robolab"]})
    sources["libero"]["checkout"] = _git(FAST, "rev-parse", "HEAD")
    pointers = {"libero": [SOURCE["libero"] / "cohort.json"],
                "dynamic": [SOURCE["dynamic"].parent / "manifest.json"],
                "robolab": [p / n for p in groups["robolab"] for n in ("launch.json", "src_manifest.md5")]}
    summaries = {}
    for name, roots in groups.items():
        files = set(pointers[name])
        for root in roots:
            for path in root.rglob("*"):
                if not path.is_file():
                    continue
                if ((path.parent.name == "model" and path.suffix in (".json", ".png")) or
                        path.name in {"events.jsonl", "summary.json", "args.json", "step_audit.jsonl",
                                      "steps.jsonl", "episode_results.jsonl"}):
                    files.add(path)
        files.update(p for p in (SMOKE / name).rglob("*") if p.is_file())
        files.add(SMOKE.parent / ("wait_legacy.jsonl" if name == "robolab" else "wait.jsonl"))
        output = out / (name + ".sha256")
        with output.open("x") as handle:
            for path in sorted(files):
                handle.write(f"{_digest(path)}  {path.relative_to(ROOT.parent)}\n")
        summaries[name] = dict(files=len(files), inventory_sha256=_digest(output))
    manifest = dict(sources=sources, inventories=summaries, cases=cases)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/one_system/m0")
    report = freeze(parser.parse_args().out)
    print(json.dumps(report["inventories"], indent=2))
