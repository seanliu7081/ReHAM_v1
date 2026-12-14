"""Controlled rail crossing for the CE-3 physical time-indexed-certificate test."""

from contextlib import contextmanager
from collections import deque
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np

from reham.geometry import make_T, rot_err
from .reham_dyna_scene import SUITE


def box_surface(center, half, spacing=0.006):
    faces = []
    for axis in range(3):
        tangents = [i for i in range(3) if i != axis]
        grids = [np.linspace(-half[i], half[i], int(np.ceil(2 * half[i] / spacing)) + 1) for i in tangents]
        uv = np.stack(np.meshgrid(*grids), -1).reshape(-1, 2)
        for side in (-1, 1):
            points = np.empty((len(uv), 3))
            points[:, axis] = side * half[axis]
            points[:, tangents] = uv
            faces.append(points + center)
    return np.unique(np.vstack(faces), axis=0)


def controlled_box(spec):
    """The declared zero-error prediction in this red-team fixture only."""
    center, half, velocity = (np.asarray(spec[k], float) for k in ("center_m", "half_m", "velocity_m_s"))
    return SimpleNamespace(
        anchor_id="crossing_box",
        state="SE3_POSE",
        current_time=0.0,
        measured_transform=np.eye(4),
        points=box_surface(center, half),
        center=center,
        linear_velocity=velocity,
        angular_velocity=np.zeros(3),
        transform_at=lambda t: make_T(np.eye(3), velocity * t),
    )


class CrossingAudit:
    def __init__(self, env, spec):
        import mujoco

        self.m, self.d = env.sim.model._model, env.sim.data._data
        self.box = self.m.geom("ce3_box_geom").id
        self.mocap = self.m.body_mocapid[self.m.body("ce3_crossing_box").id]
        self.names = [
            mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, i) or str(i) for i in range(self.m.ngeom)
        ]
        self.bodies = [self.m.body(self.m.geom_bodyid[i]).name for i in range(self.m.ngeom)]
        self.robot = [s.startswith(("robot0_", "gripper0_", "mount0_")) for s in self.bodies]
        self.center = np.asarray(spec["center_m"], float)
        self.velocity = np.asarray(spec["velocity_m_s"], float)
        self.start = self.d.time
        self.substeps = 0
        self.max_error = 0.0
        self.max_penetration = {}
        self.onsets = []
        self.active = set()
        self.initial_state = np.r_[self.d.qpos.copy(), self.d.qvel.copy(), self.center, self.velocity]
        self.samples = []
        self.site = self.m.site("gripper0_grip_site").id
        self.goal_p = self.d.site_xpos[self.site].copy() + spec["offset_xyz_m"]
        self.goal_R = self.d.site_xmat[self.site].reshape(3, 3).copy()
        self.final = deque(maxlen=10)
        self.endpoint_steps = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def goal(self):
        p = self.d.site_xpos[self.site]
        R = self.d.site_xmat[self.site].reshape(3, 3)
        return bool(
            np.linalg.norm(p - self.goal_p) <= 0.01 and np.linalg.norm(rot_err(self.goal_R, R)) <= 0.05
        )

    def sample(self, step):
        if step != self.endpoint_steps + 1:
            raise ValueError(f"Missing CE-3 control sample at {step}")
        self.endpoint_steps = step
        self.final.append(self.goal())

    def wrap(self, step):
        def physics(*args, **kwargs):
            t = self.d.time - self.start
            expected = self.center + t * self.velocity
            self.d.mocap_pos[self.mocap] = expected
            result = step(*args, **kwargs)
            # The contact manifold is evaluated at the pre-integration coordinates.
            actual = self.d.geom_xpos[self.box].copy()
            self.max_error = max(self.max_error, float(np.linalg.norm(actual - expected)))
            contacts = set()
            for c in self.d.contact:
                i, j = int(c.geom1), int(c.geom2)
                if self.robot[i] == self.robot[j] or c.dist >= 0:
                    continue
                link, other = (i, j) if self.robot[i] else (j, i)
                name = f"{self.bodies[link]}:{self.names[link]}|{self.names[other]}"
                depth = float(-c.dist)
                self.max_penetration[name] = max(depth, self.max_penetration.get(name, 0.0))
                contacts.add(name)
                if name not in self.active and name not in [
                    e["pair"] for e in self.onsets if e["substep"] == self.substeps
                ]:
                    self.onsets.append(
                        dict(
                            pair=name,
                            time_s=t,
                            substep=self.substeps,
                            depth_m=depth,
                            world_xyz_m=np.asarray(c.pos).tolist(),
                            box_center_m=actual.tolist(),
                        )
                    )
            self.active = contacts
            if self.substeps % 25 == 0:
                self.samples.append([t, *actual, *expected])
            self.substeps += 1
            return result

        return physics

    def result(self, raw_goal_success=None):
        return dict(
            max_prediction_error_m=self.max_error,
            physics_substeps=self.substeps,
            robot_scene_max_penetration_m=self.max_penetration,
            physical_contact_onsets=self.onsets,
            collision_free=not self.onsets,
            scene_collision_free=not self.onsets,
            final_stable_10=len(self.final) == 10 and all(self.final),
            robot_max_depth=self.max_penetration,
            object_max_depth={},
            violations=self.max_penetration,
        )


@contextmanager
def load_ce3(task="ce3_elbow_crossing", init=0, render_size=160, *, witness_camera=False):
    import json
    from libero10_collision.runtime import HOLD, make_env

    if task != "ce3_elbow_crossing" or init != 0:
        raise ValueError(f"Unknown CE-3 {task}, init {init}")
    spec = json.loads((SUITE / "ce3_elbow_crossing.json").read_text())
    env = make_env(SUITE / "tabletop.bddl", seed=7, render_size=render_size)
    try:
        root = ET.fromstring(env.env.model.get_xml())
        if witness_camera:
            ET.SubElement(
                root.find("worldbody"),
                "camera",
                name="ce3_witness",
                pos="-.43 -.83 1.78",
                xyaxes="1 0 0  0 .2 .98",
                fovy="54",
            )
        body = ET.SubElement(
            root.find("worldbody"),
            "body",
            name="ce3_crossing_box",
            mocap="true",
            pos=" ".join(map(str, spec["center_m"])),
        )
        ET.SubElement(
            body,
            "geom",
            name="ce3_box_geom",
            type="box",
            size=" ".join(map(str, spec["half_m"])),
            rgba=".85 .30 .10 1",
            group="1",
            friction=".8 .005 .0002",
        )
        env.reset_from_xml_string(ET.tostring(root, encoding="unicode"))
        for _ in range(10):
            obs, _, _, _ = env.step(HOLD)
        audit = CrossingAudit(env, spec)
        env.sim.step = audit.wrap(env.sim.step)
        env.ce3_audit = env.dyna_monitor = audit
        env.env._check_success = audit.goal
        yield env, obs, spec
    finally:
        env.close()
