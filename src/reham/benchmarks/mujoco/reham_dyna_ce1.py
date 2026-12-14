"""Evaluator for a tray displaced during the first model call and then held still."""

from contextlib import contextmanager

import numpy as np

from .reham_dyna_scene import ConveyorAudit, load_dyna


def displacement_command(t, init):
    # A bounded force servo tracks a one-second minimum-jerk push. Its actual
    # position, including settling and any later contact, is independently logged.
    fraction = float(np.clip(t - 2.0, 0.0, 1.0))
    travel = 0.20 * fraction**3 * (10 - 15 * fraction + 6 * fraction**2)
    speed = 0.20 * 30 * fraction**2 * (1 - fraction) ** 2
    return -0.35 + travel, speed


class MoveStopAudit(ConveyorAudit):
    def __init__(self, env, task):
        super().__init__(env, task)
        self.initial = self.d.geom_xpos[self.dest].copy()
        self.samples = []
        slide = env.sim.model.joint_name2id("dyna_slide")
        self.slide_velocity = self.m.jnt_dofadr[slide]

    def sample(self, step):
        super().sample(step)
        if step in (1, 40, 45, 50, 55, 60, 65, 80, 120, 160, 188):
            self.samples.append(
                {
                    "step": step,
                    "time_s": step * 0.05,
                    "measured_translation_m": (self.d.geom_xpos[self.dest] - self.initial).tolist(),
                    "measured_speed_m_s": float(self.d.qvel[self.slide_velocity]),
                }
            )

    def result(self, raw_goal_success=None):
        score = super().result(raw_goal_success)
        score["ce1"] = {
            "box_initial_world_m": self.initial.tolist(),
            "samples": self.samples,
            "final_block_from_box_m": self._relative(self.block)[0].tolist(),
        }
        return score


class ReachAudit(MoveStopAudit):
    """Read-only target predicate for the isolated material-waypoint counterexample."""

    def __init__(self, env, task):
        super().__init__(env, task)
        self.tip = env.sim.model.site_name2id("gripper0_grip_site")

    def relative_tip(self):
        R = self.d.geom_xmat[self.dest].reshape(3, 3)
        return (self.d.site_xpos[self.tip] - self.d.geom_xpos[self.dest]) @ R

    def goal(self):
        p = self.relative_tip()
        height = self.m.geom_size[self.dest, 2] + 0.09
        return bool(np.linalg.norm(p[:2]) < 0.020 and abs(p[2] - height) < 0.012)

    def sample(self, step):
        super().sample(step)
        R = self.d.geom_xmat[self.dest].reshape(3, 3).T @ self.d.site_xmat[self.tip].reshape(3, 3)
        self.history[-1] = (self.goal(), self.relative_tip().copy(), R.copy())

    def result(self, raw_goal_success=None):
        result = super().result(raw_goal_success)
        result["ce1"]["final_tip_from_box_m"] = self.relative_tip().tolist()
        return result


@contextmanager
def load_ce1(task, init=0, render_size=512):
    if task not in ("ce1_move_stop", "ce1_move_stop_reach") or init != 0:
        raise ValueError(f"Unknown CE-1 episode {task!r}, init={init!r}")
    reach = task == "ce1_move_stop_reach"
    with load_dyna(
        "belt_place",
        init,
        render_size,
        motion_command=displacement_command,
        audit_class=ReachAudit if reach else MoveStopAudit,
    ) as (env, obs, base):
        manifest = dict(
            base,
            task=task,
            flow="move_then_stop",
            initial_stratum="reachable",
            line_speed_mps=None,
            push_start_s=2.0,
            push_duration_s=1.0,
            push_displacement_m=[0.0, 0.2, 0.0],
        )
        if reach:
            manifest.update(
                language="Move the open gripper above the center of the blue box, "
                "90 mm above its interior floor, and hold it there.",
                goal="Hold the physical tool over the box center for ten final samples, "
                "within 20 mm laterally and 12 mm vertically of the requested height.",
            )
        yield env, obs, manifest
