# Verification of the standalone 100 mm harness

The saved-response simulator replay passed on 2026-11-05. It used this package's
controller `.venv`, separate physics `.venv-sim`, and vendored `third_party/LIBERO`.
It made **zero live model calls and zero credential reads**. The portable results
and provenance hashes are in [reference_validation.json](reference_validation.json).

The reference is `agent_speedup_v2_uc71_can_obstacle_transit100_t04_20261103_001`,
with the task sentence:

> put the white mug on the left plate and put the yellow and white mug on the right plate

| Check | Result |
|---|---|
| Initial serialized RGB/state observation | Exact SHA256 `06f623f31ee2ea2e8ef600ce29d299413d81a8647d8f59663f3aff2e660da187` |
| Planning/execution instructions, schemas, fragment capabilities | Exact; all 15 contract checks passed |
| Model/control configuration | Astra high subscription protocol; 0.10 m command cap and matching OSC scale |
| Initial plan | Saved approved plan reused; extended plan parser round-trip passed |
| Execution requests and saved responses | 13 at the same control boundaries |
| Generated and simulated actions | All 549 exactly equal; maximum numeric error 0 |
| Measured state8 | Exact after every action; maximum numeric error 0 |
| Serialized observations, including encoded RGB | All 550 exact: reset plus 549 transitions |
| Raw LIBERO success flags | Exact; first true after completed action 549 |
| Cumulative contact-count dictionaries | Exact after every action |
| Offline tests | 34 passed: 18 validation contracts and 16 launcher checks |

Every execution payload matches after the explicitly documented comparison
normalizations below. Five of 13 payloads also match before timing normalization;
the remaining eight contain the same historical planning timer.

## Comparison scope

Images are represented by exact data-URL SHA256 values in the compact fixture;
the replay also checks each complete serialized observation. Eleven encrypted
reasoning strings are replaced by irreversible SHA256 identity placeholders in
both saved responses and expected request histories. The fixture contains no
ciphertext, credentials, or historical RGB streams.

Only measured `routing.planning_s` values are excluded from payload equality, at
four explicit paths: `context.last_feedback.evidence` and
`context.execution.last_result.evidence`, within `segments` and `segment_trace`.
The comparison handles these paths in current and persistent historical user
messages. The baseline measurement was 0.0011009129229933023 s; the replay
measurement was 0.00040364102460443974 s. Both are retained in the report.
Normalization changes a comparison copy only: actual feedback, model history,
policy logic, budgets, steps, coordinates, and action generation are unchanged.
Tests reject changes to adjacent fields, unknown timers, missing keys, and text
formatting, and verify that input payloads remain untouched.

Contact counts are accumulated contact-point samples, not separate collision
incidents. The final reference contains 3,372 forbidden contact-point samples,
all classified as robot non-finger contact with a manipulated object. Matching
this trace does not establish collision-free behavior. Raw LIBERO success is
the historical endpoint; no additional release/rest test was imposed.

## Environment and source integrity

The controller used Python 3.12.14, NumPy 2.5.3, Pillow 12.3.0, and OpenCV 4.13.0.
The separate simulator used Python 3.10.21, NumPy 1.26.4, MuJoCo 3.2.6,
robosuite 1.4.1, and the bundled Pillow 12.3.0 encoder with zlib 2.3.3.
Both are independent environments inside this package. All imported `gpt_field`
modules came from the package. The vendored LIBERO source and task inputs match
the archived baseline hashes.

The packaging audit verified all 119 frozen runtime files: 117 are byte-identical
and two contain only the documented default-path portability changes. All 389
original project source/script files remained unchanged. Public-file checks
found no credential patterns, symlinks, private environment paths, or private
run paths. Existing upstream whitespace was preserved intentionally.

## Reproduction commands

Run from the package root, after `./setup.sh`. Select an available GPU and use
a fresh output path; existing reports are refused.

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests

MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=4 PYTHONDONTWRITEBYTECODE=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python validation/replay_baseline.py replay \
  --output validation/results/combined_replay_005.json
```

The passing local raw report is `validation/results/combined_replay_005.json`;
raw results are ignored by Git. Earlier failed diagnostics were retained locally:
missing OpenCV failed before reset/actions; the standard Pillow encoder caused a
zero-action reset-hash mismatch despite exact pixels/state; a validator tuple
adapter failed after one action; and an unnormalized measured planning timer
stopped comparison after 163 exact actions. Dependencies and the validator were
corrected without changing policy/runtime behavior or relaxing reset, image,
state, contact, or action equality.

This is deterministic packaging validation using recorded model decisions.
It is not a fresh stochastic test, a success-rate estimate, or a latency
benchmark. Historical speed figures in the README remain historical; a new
model episode can produce different decisions and performance.
