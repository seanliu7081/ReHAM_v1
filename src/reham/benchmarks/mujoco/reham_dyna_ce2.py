"""Evaluator-only CE-2. Shift the stationary carrier halfway through a real certified flight."""

from contextlib import contextmanager

import numpy as np

from .reham_dyna_scene import ConveyorAudit, END, load_dyna
from reham.robots.panda.robot_model import GRIP_SITE
from reham.geometry import rot_err


@contextmanager
def load_ce2(task, init=0, render_size=512):
    if task != "ce2_midflight" or init != 0:
        raise ValueError((task, init))

    state = {"rail_y": -END}

    def command(_seconds, _init):
        return state["rail_y"], 0.0

    class MidflightAudit(ConveyorAudit):
        def __init__(self, env, task):
            super().__init__(env, task)
            self.episode = None
            self.jump = None
            self.post = []
            self.site = env.sim.model.site_name2id(GRIP_SITE)
            self.shift = np.array([0.0, 0.20, 0.0])

        def begin(self, robot, timed):
            if self.episode is None:
                self.episode = {
                    "launch_step": robot.steps,
                    "samples": len(timed.t),
                    "midpoint_step": robot.steps + int(np.ceil((len(timed.t) - 1) / 2)),
                    "original_goal": timed.p[-1].copy(),
                    "orientation": timed.R[-1].copy(),
                    "center_before": self.d.geom_xpos[self.ids["dyna_deck"]].copy(),
                }

        def goal(self):
            if self.jump is None:
                return False
            ep, er = self.error()
            return bool(ep <= 0.010 and er <= 0.05 and self.valid_initial_goal())

        def valid_initial_goal(self):
            offset = self.episode["original_goal"] - self.episode["center_before"]
            return np.max(abs(offset[:2])) <= 0.09 and 0.07 <= offset[2] <= 0.17

        def error(self):
            goal = self.episode["original_goal"] + self.shift
            ep = np.linalg.norm(self.d.site_xpos[self.site] - goal)
            er = np.linalg.norm(
                rot_err(self.d.site_xmat[self.site].reshape(3, 3), self.episode["orientation"])
            )
            return float(ep), float(er)

        def sample(self, step):
            if self.episode is not None and step == self.episode["midpoint_step"] and self.jump is None:
                rail = self.env.sim.model.joint_name2id("dyna_slide")
                q, v = self.m.jnt_qposadr[rail], self.m.jnt_dofadr[rail]
                before = self.d.geom_xpos[self.ids["dyna_deck"]].copy()
                self.d.qpos[q] += self.shift[1]
                self.d.qvel[v] = 0.0
                state["rail_y"] += self.shift[1]
                self.env.sim.forward()
                self.jump = {
                    "step": step,
                    "displacement": (self.d.geom_xpos[self.ids["dyna_deck"]] - before).tolist(),
                }
            super().sample(step)
            if self.jump is not None:
                self.post.append((step, *self.error(), self.goal()))

        def result(self, raw_goal_success=None):
            result = super().result(raw_goal_success)
            last = self.post[-10:]
            stable = len(last) == 10 and all(row[3] for row in last)
            ep = self.episode
            return dict(
                result,
                final_stable_10=stable,
                ce2={
                    "flight": {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in ep.items()}
                    if ep
                    else None,
                    "kick": self.jump,
                    "initial_goal_over_box": bool(ep and self.valid_initial_goal()),
                    "final_10": last,
                    "last_error_m_rad": list(self.error()) if self.jump else None,
                },
            )

    with load_dyna("belt_place", init, render_size, motion_command=command, audit_class=MidflightAudit) as (
        env,
        obs,
        manifest,
    ):
        yield env, obs, dict(
            manifest,
            task=task,
            flow="stationary_until_midflight",
            language="Move the gripper above the blue container and hold there.",
            goal="Hold within 10 mm and 0.05 rad of the relocated material waypoint for ten ticks.",
        )
