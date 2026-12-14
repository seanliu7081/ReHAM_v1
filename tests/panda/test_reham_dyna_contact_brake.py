from types import SimpleNamespace

import numpy as np
import pytest

from reham.robots.panda.motion import Executor
from .material_rig import PandaRuntime
from reham.robots.panda.step_gate import ProposedCommand, gate_for
from .test_exec_guard_and_handoff import _ServoStand


@pytest.mark.parametrize('reserve,expected', [(.020, 'stopped'), (.00305, 'no_feasible_brake')])
def test_contact_refusal_then_real_brake_and_clock_hold(reserve, expected, monkeypatch):
    rb = _ServoStand(gap=.3, inward=.1, jammed=False)
    gate = gate_for(rb, rb.cm)
    R, p = rb.eef_pose()
    # The previous OSC command is ahead of the measured body and unsafe to hold.
    previous = ProposedCommand(R, p + [.014, 0, 0], rb.posture + .01, rb.grip_cmd)
    motion = SimpleNamespace(h=SimpleNamespace(rb=rb, held=17, cm=rb.cm, ex=Executor(rb, rb.model)), rb=rb)
    motion._contact_checker = lambda: object()
    origin = []
    samples = []
    def measure(checker, exclude, q, finger):
        assert exclude == (17,)
        samples.append(float(q[0]))
        return {'payload': (reserve - (q[0] - origin[-1]), np.zeros(3), .003)}
    motion._contact_clearances = measure
    motion._contact_obstacle = lambda *a: None
    motion.h.dyna_parts = {'reloc'}
    runtime = PandaRuntime(motion.h)
    motion.candidate_pose = lambda candidate, R, p: (R, p)
    segment = {'id': 'blocked_contact', 'candidates': [{'profile': 'contact', 'skill': 'move_to_pose'}]}
    def blocked():
        return {'ok': False, 'reason': 'obstacle_clearance', 'candidate': 0}
    monkeypatch.setattr("reham.execution.material.execute_segment", lambda _, segment: blocked())
    failure = runtime.execute(motion, segment, {}, {}, [])
    assert rb.steps == 0 and 'brake' not in failure

    def move_then_refuse(_, segment):
        assert gate.commit_one(previous, 'contact').ok
        origin.append(rb.q()[0])
        return blocked()

    monkeypatch.setattr("reham.execution.material.execute_segment", move_then_refuse)
    failure = runtime.execute(motion, segment, {}, {}, [])
    assert failure['brake']['brake_state'] == expected
    if expected == 'no_feasible_brake':
        assert rb.steps == 1 and rb.latched_terminal and failure['reason'] == expected
        assert not gate.hold_one('clock_wait').executed
        return
    assert len(samples) > 25 and all(r['post_status']=='ok' for r in rb.step_audit)
    assert rb.step_audit[-1]['phase'] == 'brake'
    stopped_R, stopped_p = rb.eef_pose()
    stopped_q = rb.q()[:7]
    assert max(abs(rb.joint_vel()[:7])) < .05
    assert runtime._world_hold()[0]
    np.testing.assert_array_equal(rb.step_audit[-1]['cmd_p'], stopped_p)
    np.testing.assert_array_equal(rb.step_audit[-1]['cmd_R'], stopped_R)
    np.testing.assert_array_equal(rb.step_audit[-1]['cmd_posture'], stopped_q)
