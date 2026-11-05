# Agent SpeedUp v2 — obstacle harness, 100 mm transit

An independent extraction of the obstacle-map harness used in the recorded
`agent_speedup_v2_uc71_can_obstacle_transit100_t04_20261103_001` experiment.
It includes the required runtime, the original T04 can-obstacle scene, a pinned
LIBERO source/assets subset, installation scripts, and offline validation.
It does not import code or load scene assets from the original `gpt_field` checkout.

## Install

Linux x86_64, Python **3.12** for the controller, Python **3.10** for physics,
FFmpeg, and working EGL/OpenGL libraries are required. NVIDIA GPU rendering
requires an installed driver. The Python environments are created inside this folder.

```bash
./setup.sh
# If Python is installed at a custom location:
./setup.sh --python-controller /path/to/python3.12 --python-sim /path/to/python3.10
```

The simulator uses MuJoCo 3.2.6 and robosuite 1.4.1. The included LIBERO checkout
is pinned by file hashes because the original checkout had no Git metadata.
No demonstrations, model weights, or training datasets are required. See
`THIRD_PARTY_NOTICES.txt` for provenance and licenses.

Setup also installs a small bundled **CPython 3.10 / Linux x86_64 Pillow wheel**
with the original zlib-ng encoder and its licenses. The standard PyPI wheel
produces identical pixels but different PNG bytes; the bundled encoder preserves
the original strict reset hash. Its native-library paths are relative to the wheel.

## Run

Sign in once using your ChatGPT subscription:

```bash
./login.sh login
```

For a remote host, forward the printed loopback port to your browser. Credentials
stay in the ignored `.private/chatgpt_plan/` directory. An existing compatible
credential store can instead be passed with `--store-dir /path/to/private/store`.
No API key is used, and there is no API-key fallback.

Run the exact can-obstacle task with one command:

```bash
./run.sh --task t04_can_obstacle --gpu 0
```

Choose another task through the same flag:

```bash
./run.sh --list-tasks
./run.sh --task libero_10_t2 --gpu 0
./run.sh --task drawer_bowl --gpu 0
./run.sh --task bowl_plate --gpu 0
```

`t04` is an alias for `t04_can_obstacle`. `libero_10_t4` selects the original
official scene **without the added can**. The package includes all ten LIBERO-10
tasks, all ten LIBERO-Goal tasks, and LIBERO-Spatial task 0 (`bowl_plate`).

Each launch creates a fresh directory under `runs/`. To name it yourself:

```bash
./run.sh --task t04_can_obstacle --gpu 0 --output runs/my_t04_test
```

The output contains `review/` for the initial plan, `trial/` for the episode,
`runner.log`, and `launch.json`. Existing output directories are refused.
Press **Ctrl-C** to request a stop, or create the printed
`trial/operator_stop.request.json` file. No episode is automatically restarted.

Default episode index is 0. The custom can scene contains only that initial
state. Other official initial states require an explicit independently recorded
`--expected-initial-observation-sha256`; the launcher refuses an unverified reset.

## What this version preserves

- GPT-6 Astra, **high** reasoning, ChatGPT subscription transport.
- One model-generated initial plan, automatically approved as in the reference run.
- Persistent execution history and model-estimated reusable obstacle maps.
- Default local routing for transit moves; **0.10 m translation command cap**,
  **0.50 m target envelope**, **0.005 m contact command cap**.
- The native OSC controller with the matching 100 mm translation scale.
- Two upright 512×512 RGB views, measured robot state/joints, synchronized camera
  calibration, and fixed robot geometry.
- Seed 7, ten reset-settling steps, raw LIBERO task completion, record-only
  collision monitoring, and no whole-episode call/action/time cap.
- Planning video and 180-second request deadlines. Inference pauses simulation.

The 100 mm value is a controller command limit, not a promise that each action
travels 100 mm. Obstacle routing uses the model's estimated map; it is not a
collision-free guarantee. The reference run recorded contacts.

## Validate without live GPT calls

The preflight performs no credential reads, network requests, or simulation:

```bash
./run.sh --task t04_can_obstacle --preflight
./run.sh --task t04_can_obstacle --show-command
```

Check the frozen prompts, response schemas, control constants, and task inputs:

```bash
PYTHONPATH=src .venv/bin/python validation/replay_baseline.py contracts \
  --output validation/results/my_contract_check.json
```

The simulator replay uses saved model responses and the extracted policy. It
has no live model calls and is diagnostic only:

```bash
MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH=src \
  .venv/bin/python validation/replay_baseline.py replay \
  --output validation/results/my_replay.json
```

Use a fresh report path for each validation. The compact fixture is used only by
the validator, never by `run.sh` or the live policy. Validation results and the
exact tested commands are recorded in `validation/VERIFICATION.md`.

## Performance reference

The historical T04 can-obstacle run reached raw LIBERO success with **549 control
actions** and **14 model calls** (one initial plan plus 13 execution calls).
Control time excluding video was **287.321 seconds**. The separate initial
planning call took **17.484 seconds**, giving **304.805 seconds** for control
plus initial model planning. Startup/reset and video overhead are outside that
combined figure.

This package preserves the tested algorithm and verifies recorded behavior.
A fresh model episode is stochastic: exact latency, action count, call count,
and success are not guaranteed to repeat. A deterministic saved-response replay
is not a fresh performance benchmark or an estimated success rate.

## Repository contents

- `src/gpt_field/`, `scripts/`: runtime dependency closure, launcher, and login helper.
- `tasks/t04_can_obstacle/`: exact custom scene and reset inputs.
- `third_party/LIBERO/`: required simulator code, assets, task descriptions, and initial states.
- `validation/`, `tests/`: offline contracts, fixed-response replay, and launcher checks.
- `provenance/`: original/package hashes and the two default-path portability edits.

Virtual environments, credentials, generated runs, and raw validation outputs
are ignored by Git. Some older module names remain because the frozen runner
imports their lifecycle/control helpers; they are required dependencies rather
than additional benchmark implementations exposed by this launcher.
