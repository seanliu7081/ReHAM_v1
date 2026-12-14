"""Compare the endpoint safety certificate with StepGuard's measured clearance floor."""
from types import SimpleNamespace

import numpy as np
import pytest

import torch
from traceplan.primitives import Body, EvalContext, Source, pose_tensors
from traceplan.synthetic import default_hand
from traceplan.contract import GROUPS, Spheres, Term
from traceplan.primitives import residual, violation
from traceplan.service import _Plan
from traceplan.synthetic import box_scene

F64 = torch.float64


def _ctx(snap, Rs, ps, start, end, holding=False, bodies=None):
    """EvalContext of explicit poses (one trajectory, one sample per pose), float64 on exact geometry."""
    t = lambda x: torch.as_tensor(np.asarray(x, float))
    z = torch.zeros(1, len(ps), 3, dtype=F64)
    out = {"R": t(Rs)[None], "p": t(ps)[None], "v": z, "acc": z}
    return EvalContext(out, np.linspace(0.0, 1.0, len(ps)), Body(bodies or default_hand(), "cpu", F64),
                       Source(snap, "exact", dtype=F64), pose_tensors(*start, None, F64, "cpu"),
                       pose_tensors(*end, None, F64, "cpu"), holding)



@pytest.mark.parametrize("primitive", ["clearance", "plane_clearance"])
@pytest.mark.parametrize("endpoint", ["start", "end"])
def test_endpoint_safety_tolerance_matches_guard(primitive, endpoint):
    radius = .009
    rotation = np.eye(3)
    table = .100
    distances = np.array([.00279328, .0022, .00172673, .0002])
    poses = np.column_stack((np.full(4, .4), np.zeros(4), table + radius + distances))
    near, far = poses[0], np.array([.4, 0, .30])
    start, end = (near, far) if endpoint == "start" else (far, near)
    bodies = Spheres(np.zeros((1, 3)), np.array([radius]), np.array([GROUPS.index("payload")]))
    scene = box_scene(boxes=[dict(id="support", center=[.4, 0, .05], half=[.15, .15, .05])], table_z=table)
    plan = _Plan.__new__(_Plan)
    plan.req = SimpleNamespace(bodies=bodies, holding="load")
    plan.start, plan.allow, plan.zone_cache = dict(R=rotation, p=start), [], None
    plan.snap, plan.svc = scene, SimpleNamespace(cfg={"z": 1.64, "zone_acceptance": True})
    args = dict(body="payload", zone=.05, margin=.010)
    if primitive == "clearance":
        args["field"] = dict(exclude=[], unknown=False)
    else:
        args["z"] = table
    original = Term("clear", primitive, args, "ineq", "safety", sigma=.002)
    program, _ = plan.program([original], dict(R=rotation, p=end))
    term = program.terms[0]
    ctx = _ctx(scene, [rotation] * len(poses), poses, (rotation, start), (rotation, end), True, bodies=bodies)
    assert term.args["c_" + endpoint] == pytest.approx(distances[0])
    scores = violation(residual(ctx, term)[0], term.shape, term.sigma).numpy()
    np.testing.assert_array_equal(scores <= 1, distances >= distances[0] - .001)
