"""Hold one actual arm trajectory fixed across launches of the controlled CE3 crossing."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from reham.benchmarks.mujoco.reham_dyna_ce3 import controlled_box
from reham.execution.intercept import _execution_grid, certify_dynamic_timed
from reham.execution.motion import Checker
from test_kinematic_backend import make_panda


ROOT = Path(__file__).resolve().parents[2]


def test_ce3_arm_crossing_depends_on_launch_time():
    # The oracle motion belongs only to this offline certificate test. It
    # must never enter the camera-driven policy through a benchmark adapter.
    rail = json.loads((ROOT / "suites/reham_dyna/ce3_elbow_crossing.json").read_bytes())
    box = controlled_box(rail)
    run = json.loads((ROOT / "tests/fixtures/one_system/ce3_transit.json").read_bytes())
    rows = np.asarray(run["samples"])
    dt, finger = run["dt_s"], run["finger_m"]
    path = SimpleNamespace(t=rows[:, 0], tube=rows[:, 1], p=rows[:, 2:5], q=rows[:, 5:])
    np.testing.assert_allclose(path.t, np.arange(60) * dt, atol=1.e-12, rtol=0.)

    # Recover the base transform from the start encoders and observed site.
    rm, _, _ = make_panda()
    R, p = rm.site_pose(np.array([run["start_q"]]))
    align = np.array(run["start_R"]) @ R[0].T
    rm.root_R = align @ rm.root_R
    rm.root_p = np.array(run["start_p"]) + align @ (rm.root_p - p[0])
    observed = rm.site_pose(rm.full_q(path.q, finger))[1]
    assert np.max(np.linalg.norm(observed - path.p, axis=1)) < .0002
    checker = Checker(rm, None)
    grid = _execution_grid(path, dt)

    def check(launch):
        return certify_dynamic_timed(checker, grid, launch, [box], finger)

    # The measured run had already waited out the crossing. Replaying
    # exactly the same arm motion at time zero must reject it before issue.
    assert check(run["start_step"] * dt) is None
    hit = check(0.)
    assert (hit["group"], hit["anchor"], hit["path_index"]) == ("arm", "crossing_box", 15)
    assert hit["time_s"] == .75 and hit["clearance"] < hit["need"]
    np.testing.assert_allclose([hit["clearance"], hit["need"]], [.021698, .023433], atol=1.e-6, rtol=0.)
    assert check(.7)["group"] == "arm"
    assert check(.8) is None
