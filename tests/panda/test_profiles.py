"""Cross-profile contracts that must survive changes to the shared Panda controller."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from reham.benchmarks.mujoco.episodes import settle, task_success
from reham.benchmarks.mujoco.runner import parse_args
from reham.robots.panda.tracemotion import TraceMotion
from reham.agent.actions import compile_dsl
from reham.execution.steps import TickResult

from .p1_release_cases import release_rig


@pytest.mark.parametrize("profile", ["v3_p22_gpu", "reham_dyna"])
def test_panda_trace_configuration(profile):
    cfg = TraceMotion(SimpleNamespace(placement=profile), device="cpu").svc_cfg
    assert cfg["zone_acceptance"] and cfg["contact_companions"] and cfg["clip_standoff"]
    assert "legacy_arm_tube_credit" not in cfg
    assert cfg["allow_flat_harness_terms"]


def test_runner_clock_defaults_are_profile_specific():
    fast = parse_args(["--task", "t00", "--episode", "0"])
    dyna = parse_args(["--task", "belt_pick", "--suite", "reham_dyna"])
    assert fast.realtime_factor == 0. and not hasattr(fast, "placement")
    assert dyna.realtime_factor == 1. and not hasattr(dyna, "local_standoff_recert")
    with pytest.raises(SystemExit):
        parse_args(["--task", "t00", "--episode", "0", "--dyna-parts", "reloc"])


@pytest.mark.parametrize("profile", ["v3_p22_gpu", "reham_dyna"])
def test_inline_anchor_preserves_wire_index_and_successor_policy(profile, monkeypatch):
    wire = dict(s="exec", why="bind", boxes=None, meas=["a: external 23,35", "b: wrist 29,41"],
                ops=["T @a+0,0,.06 | T @b+0,0,.06", "C @b+0,0,0"])
    first, second = compile_dsl(wire, frame_id=19, views={"external": (512, 512), "wrist": (512, 512)})["segments"]
    assert first["candidates"][1]["xyz_m"] is None
    from .test_reham_dyna_candidates import harness
    motion, runtime = harness()
    motion.h.placement = profile  # this obsolete label must be inert
    runtime.tracks["b"] = runtime.tracks.pop("new")
    runtime.tracks["b"].anchor_id = "b"
    runtime.reference["b"] = np.eye(4), np.array([.2, .1, .8])
    drive = Mock(return_value=dict(candidate=0, actions=0, ok=False, reason="no_path"))
    monkeypatch.setattr("reham.execution.material.execute_segment", drive)
    active = {"b": {"xyz_m": [.2, .1, .8]}}
    result = runtime.execute(motion, first, active, [dict(id="a", status="failed", reason="no_depth")], [second])
    assert result["candidate"] == 1 and result["eligible_candidate_indices"] == [1]
    assert result["unavailable_anchors"][0]["reason"] == "no_depth"
    sent = drive.call_args
    assert sent.args[1]["_candidate_indices"] == [1]
    np.testing.assert_allclose(sent.args[1]["candidates"][0]["xyz_m"], [.2, .1, .86])
    assert sent.kwargs["next_segment"] is second
    assert first["candidates"][1]["xyz_m"] is None  # resolve once, on the material's clock
    assert second["candidates"][0]["anchor_id"] == "b"


def test_legacy_label_cannot_detach_before_release_evidence():
    motion = release_rig()
    motion.h.placement = "v3_p22_gpu"
    assert motion.h.checker.attached is not None
    motion._contact({"skill": "set_gripper", "gripper": "open"}, *motion.rb.eef_pose(), "load", step_cap=1)
    assert motion.h.checker.attached is not None and motion.release_machine.pending


def test_evaluator_scoring_and_terminal_policy_are_independent():
    assert task_success(None, 4, False, 0, {})
    assert not task_success("reham_dyna", 4, False, 10, {"final_stable_10": True})
    assert not task_success("reham_dyna", 4, True, 9, {"final_stable_10": True})
    assert not task_success("reham_dyna", 4, True, 10, {"final_stable_10": False})
    assert task_success("reham_dyna", 4, True, 10, {"final_stable_10": True})

    gate = SimpleNamespace(hold_one=Mock(return_value=TickResult(True, True, "ok", {})))
    rb = SimpleNamespace(hold=Mock(), step_gate=gate)
    h = SimpleNamespace(rb=rb, placement="v3_p22_gpu", close_execution=Mock())
    assert settle(h, "finished") == ("finished", 10)
    rb.hold.assert_not_called()
    assert gate.hold_one.call_count == 10
    assert all(c.args == ("terminal_settle",) for c in gate.hold_one.call_args_list)
    h.close_execution.assert_called_once()
