"""Panda trajectory execution at 20 Hz absolute OSC with posture control."""
from __future__ import annotations

from reham.execution.trajectory import TimedExecutor, BRAKE_ACCEL

import numpy as np

from reham.geometry import rotvec_to_mat
from .step_gate import ProposedCommand, gate_for

TAU_LEAD = 2.0 * np.sqrt(150.0) / 150.0      # OSC kd/kp for kp=150, critically damped
DT = 0.05


class Executor(TimedExecutor):
    @property
    def stage_failure(self):
        from .harness import StageFailure
        return StageFailure

    def _controller(self):
        from .body import ControllerModel
        return ControllerModel(self.rm)

    def _gate(self, cm):
        return gate_for(self.robot, cm)

    def _trajectory_preview(self, cm, cmd):
        if not hasattr(cm, "command_trace"):
            return None, None
        rb = self.robot
        return cm.command_trace(rb.q(), rb.joint_vel(), *rb.eef_pose(), cmd.R, cmd.p, cmd.posture)

    def _waypoint(self, gate, cm, grip, q0, q1, dt, qdd, R, p, v):
        off = cm.command(*cm.coupling(self.robot.q()), v, qdd)
        posture = cm.posture(.5 * (q0 + q1), (q1 - q0) / dt, qdd)
        return ProposedCommand(rotvec_to_mat(off[3:]) @ R, p + off[:3], posture, grip)

    @staticmethod
    def _goal(gate, R, p, q, grip):
        return ProposedCommand(R, p, q, grip)

    def _brakes(self, gate, cm, q, v, limits):
        rb = self.robot
        R, p = rb.eef_pose()
        A, J = cm.coupling(q)
        for span in (.5 * cm.dt, cm.dt):
            accel = -np.clip(v / span, -BRAKE_ACCEL, BRAKE_ACCEL)
            off = cm.command(A, J, J @ v, accel)
            post = np.clip(cm.posture(q[:7], v, accel), *limits.T)
            cmd = ProposedCommand(rotvec_to_mat(off[3:]) @ R, p + off[:3], post, rb.grip_cmd)
            yield cmd, *cm.command_trace(q, v, R, p, cmd.R, cmd.p, cmd.posture)
        cmd = ProposedCommand(R, p, q[:7], rb.grip_cmd)
        yield cmd, *cm.command_trace(q, v, R, p, cmd.R, cmd.p, cmd.posture)
