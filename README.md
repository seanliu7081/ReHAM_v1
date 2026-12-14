# ReHAM

<p align="left">
  <a href="README.md"><img src="https://img.shields.io/badge/Language-English-2ea44f?style=for-the-badge" alt="English"></a>
  <a href="README_CN.md"><img src="https://img.shields.io/badge/语言-中文%20(CN)-informational?style=for-the-badge" alt="中文"></a>
</p>

LIBERO10-Collision, ReHAM Dynamic, and RoboLab share a single unified runtime built around [ReHAMSession](src/reham/agent/session.py). The three launch profiles only switch the simulator, task suite, and robot hardware interface; prompts, action semantics, motion evidence, TRACE search and certification, manipulation primitives, and recovery rules are all defined once in the shared core.

```mermaid
flowchart TB
    Env["Benchmark Adapter<br/>Tasks, observations, clock, budget"] --> Session["ReHAMSession"]
    Env --> Score["Independent evaluation & termination logs"]
    Session -->|Synchronized observations| World["Perception & World Model"]
    Session -->|Task & budget| Agent["Agent"]
    World -->|Scene evidence| Agent
    World -->|Geometry & motion| Trace["TRACE Planner"]
    Agent <-->|Actions & feedback| Engine["Execution Engine"]
    Trace <-->|Requests & certificates| Engine
    Engine <-->|Per-tick admission & receipts| Robot["Robot Adapter<br/>Calibration, geometry, drive prediction"]
    Robot -->|Native commands| Env
    classDef shared fill:#e5f3ef,stroke:#358477,color:#15483c
    class Session,World,Agent,Trace,Engine shared
```

For example, an environment that pauses simulation while waiting for the model can still detect moving targets during closed-loop execution, and a time-compensated environment can still take the static path once a target is confirmed stationary. Both behaviors are governed by the exact same observation and motion-prediction rules.

See [Validation Results](docs/VALIDATION.md) for the scope of the four cross-validation experiments, replayed-response simulations, paired dynamic benchmarks, and live online evaluations. See [System Architecture](docs/ARCHITECTURE.md) for the adapter contracts required to integrate a new environment or robot.

## Quick Check

Run from the repository root. The top-level launcher uses only the Python standard library and dispatches to the corresponding simulator interpreter.

```bash
python3 run.py libero --check
python3 run.py dynamic --check
python3 run.py robolab --check
python3 run.py dynamic --dry-run --task belt_pick --init 0
```

`--check` verifies local dependencies, assets, and control rates, then prints a policy summary. `optional_compiler` separately reports Numba and coverage versions and import status; when unavailable, near-field and compiled-acceleration paths fall back to reference implementations. Check `trace_warmup.gpu_near` to confirm whether CUDA near-field acceleration is active. `--dry-run` only prints the resolved command. Neither command launches a simulator or sends model requests. Run `python3 run.py <profile> --help` for full options.

| Profile | Tasks | Embodiment & Cameras | Default Clock & Settlement |
| --- | --- | --- | --- |
| [libero](configs/libero.json) | LIBERO10-Collision `t00`–`t09` | Panda 20 Hz, absolute OSC, external + wrist | Pauses during model wait; 10-step checked settle at end |
| [dynamic](configs/dynamic.json) | ReHAM Dynamic | Panda 20 Hz, absolute OSC, external + wrist | Advances by inference, perception, and planning latency; 10-step checked settle at end |
| [robolab](configs/robolab.json) | RoboLab-120 | DROID 15 Hz, compensated joint PD, left/right external + wrist | Official main-thread lockstep; separate host settlement |

All three profiles run the exact same [Policy](src/reham/agent/policy.py). Earlier Fast, Dyna-fixed, and RoboLab C (`full + F7/F8/F9`) variants are kept for historical comparison only. [ARCHITECTURE.md](docs/ARCHITECTURE.md) explains what triggers dynamic prediction, when candidate switching is permitted, and how to audit policy parity across profiles.

## Replayed-Response Runs

The examples below require the real simulators and a compatible GPU. Replay files fix only the model outputs—perception, planning, and execution still run against live observations. Once a replay file is exhausted, the session stops and never falls back to a live model.

```bash
python3 run.py libero --task t00 --episode 0 --gpu 0 \
    --replay-responses tests/fixtures/one_system/wait.jsonl
python3 run.py dynamic --task belt_place --init 0 --gpu 0 --sim-model-latency 0.2 \
    --replay-responses tests/fixtures/manipulation/dynamic_seated.jsonl
python3 run.py robolab --task-dirs benchmark --task BlockStackingOrderAgnosticTask \
    --device cuda:0 --video-mode none --replay-responses tests/fixtures/manipulation/robolab.jsonl
```

- The first fixture waits one tick and requests finish. The other two execute a local pick-and-place sequence and then report `blocked` as scripted. See [VALIDATION.md](docs/VALIDATION.md) for the purpose, evidence, and known limitations of each fixture.
- The unified action format is a JSON array or JSONL where each record contains `s`, `why`, `meas`, `ops`, and `boxes`. Every environment supports combined measure-and-execute turns, measure-only turns, visual checkpoints, rework, and finish verification using the view names listed in the prompt. Legacy log converters live exclusively under [offline](src/reham/offline).
- For Panda, `--gpu` uses physical PCI ordering and exposes the selected device as `CUDA 0` inside the worker process. RoboLab follows Isaac Lab device arguments. Real-time wait compensation is sensitive to host load; fixed simulated inference latency is not a substitute for live online latency.

## Online Policy Evaluation

Removing `--replay-responses` sends live model requests. Authentication supports `OPENAI_API_KEY` or the project's ChatGPT OAuth flow (default store: `~/.config/reham/chatgpt_plan`, override via `REHAM_AUTH_STORE`; login helper: `scripts/chatgpt_login.py`). No credentials are stored in this repository.

```bash
python3 run.py libero --task t00 --episode 0 --gpu 0
python3 run.py dynamic --task belt_pick --init 0 --gpu 0
python3 run.py robolab --task-dirs benchmark --task JugsOnShelfTask --device cuda:0
```

Use `--out` to set the output directory for Panda profiles and `--output-folder-name` for RoboLab (defaults: headless, seed `0`, `default` instruction, one environment at a time, one episode per task). Inspect per-episode `events.jsonl` and `steps.jsonl` to audit policy decisions, camera views, budgets, and per-tick control receipts. Panda aggregates into `summary.json`, while RoboLab writes official aggregates to `episode_results.jsonl`. Policy finish submission, environment termination, and official task success are recorded as separate fields.

## Offline Regression Tests

```bash
python3 scripts/test.py --mesa
python3 scripts/test.py --gpu 0 --mesa
```

CUDA is disabled by default. Use `--only panda` to run shared core, world, TRACE, and Panda tests, or `--only droid` for joint-drive and host tests. `--mesa` adds three OSMesa-based MuJoCo control smoke tests with empty segmentation proposals. Real SAM perception, GPU planning, and official host replays are validated separately; see the [validation matrix and reproduction guide](docs/VALIDATION.md).

## Runtime Setup

External resources are linked via Git-ignored paths. The source tree does not depend on the three legacy algorithm repositories; a fresh checkout only needs the simulators, model checkpoints, and runtime dependencies prepared separately (`pyproject.toml` declares only the base Python package dependencies).

If you already have a configured ReHAM checkout on the same machine, run the following in a new checkout to resolve and link external assets directly (without linking the old checkout's source code):

```bash
python3 scripts/link_runtime.py --from-checkout /path/to/configured/ReHAM_v1
```

You can also link each dependency individually. The script accepts partial flags and aborts without overwriting if an existing link points elsewhere:

```bash
python3 scripts/link_runtime.py \
  --panda-env /path/to/panda-venv --droid-env /path/to/droid-venv \
  --libero /path/to/LIBERO --collision /path/to/Libero10-Collision \
  --robolab /path/to/RoboLab --sam3 /path/to/sam3 \
  --checkpoint /path/to/sam3.1_multiplex.pt
```

- **Panda environment**: Python 3.10, MuJoCo 3.2.6, robosuite 1.4.1, PyTorch 2.10.0+cu128, Triton 3.6.0, with adapted LIBERO and Libero10-Collision assets.
- **DROID environment**: Python 3.12, Isaac Sim 6.0.1.0, Isaac Lab 3.0.0b2.post1, PyTorch 2.11.0+cu128, with a configured RoboLab environment and scene assets.
- Interpreter paths can be overridden via `REHAM_PANDA_PYTHON` and `REHAM_DROID_PYTHON`, and the SAM 3.1 checkpoint path via `REHAM_SAM3_CHECKPOINT`. Precomputed DROID geometry is included in this repository.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for provenance, asset licenses, adapter boundaries, and verified scope.
