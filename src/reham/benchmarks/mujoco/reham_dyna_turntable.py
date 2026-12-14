"""Evaluator-owned hinge-driven turntable, contact audit and material-frame observation."""

from collections import deque
from contextlib import contextmanager
from xml.etree import ElementTree as ET

import numpy as np

from reham.geometry import make_T, inv_T, rot_err
from .reham_dyna_scene import SUITE, BLOCK_HALF, _xyz, _box

TASKS = {
    "turntable_slot": "Move the block into the rotating rectangular slot, align its long edge with the marked long edge, release and withdraw.",
    "turntable_bowl": "Place the wooden block inside the rotating smooth blue round bowl, release it and withdraw.",
    "turntable_unmarked": "Insert the wooden block into the rotating circular socket aligned to its concealed indexing key. Reobserve if the direction cannot be measured.",
}
PIVOT = (-0.065, 0.015)
RADIAL_OFFSET = 0.061
SOURCE_XY = (-0.24, -0.12)
RATE = 0.33
FLOOR_HALF = (0.061, 0.042, 0.003)
RADIUS = 0.050
HEIGHT = 0.031
THICK = 0.004


def drive_state(t, init):
    """Commanded angular position/velocity. Actual motion is solved under torque and contact."""
    if init in (0, 2, 3):
        return RATE * t, RATE
    if init != 1:
        raise ValueError("Turntable init must be 0, 1, 2 or 3")
    turns, ts = divmod(max(0.0, t), 5.0)
    if ts < 1:
        p = 0.5 * (ts - np.sin(np.pi * ts) / np.pi)
        v = 0.5 * (1 - np.cos(np.pi * ts))
    elif ts < 3:
        p, v = ts - 0.5, 1.0
    elif ts < 4:
        a = ts - 3
        p, v = 2.5 + 0.5 * (a + np.sin(np.pi * a) / np.pi), 0.5 * (1 + np.cos(np.pi * a))
    else:
        p, v = 3.0, 0.0
    return (3 * turns + p) * RATE, v * RATE


def cylinder(body, name, radius, half, pos, color, *, visual=False):
    attrs = dict(
        name=name,
        type="cylinder",
        size=_xyz([radius, half]),
        pos=_xyz(pos),
        rgba=color,
        group="1",
        friction="1.0 .008 .0002",
    )
    if visual:
        attrs.update(contype="0", conaffinity="0", mass="0")
    return ET.SubElement(body, "geom", attrs)


def ring(root, target):
    # The visual mesh has a true open interior. Its collision shell is a union of
    # thin convex parts; a MuJoCo mesh collision alone would fill the opening.
    n = 96
    vertices = []
    faces = []
    for i in range(n):
        c, s = np.cos(2 * np.pi * i / n), np.sin(2 * np.pi * i / n)
        for radius, z in ((RADIUS, 0.0), (RADIUS + THICK, 0.0), (RADIUS + THICK, HEIGHT), (RADIUS, HEIGHT)):
            vertices.append((radius * c, radius * s, z))
        for j in range(4):
            a, b, c0, d = (
                4 * i + j,
                4 * i + (j + 1) % 4,
                4 * ((i + 1) % n) + (j + 1) % 4,
                4 * ((i + 1) % n) + j,
            )
            faces.extend(((a, b, c0), (a, c0, d)))
    mesh = ET.SubElement(
        root.find("asset"),
        "mesh",
        name="turntable_round_shell",
        vertex=_xyz(np.asarray(vertices).ravel()),
        face=_xyz(np.asarray(faces).ravel()),
    )
    ET.SubElement(
        target,
        "geom",
        name="tt_rim_visible",
        type="mesh",
        mesh=mesh.attrib["name"],
        mass="0",
        contype="0",
        conaffinity="0",
        group="1",
        rgba=".13 .44 .72 1",
    )
    for i in range(48):
        theta = 2 * np.pi * i / 48
        r = RADIUS + THICK * 0.5
        obj = _box(
            target,
            f"tt_wall_round_{i:02}",
            [r * np.tan(np.pi / 48) + 0.00015, THICK * 0.5, HEIGHT * 0.5],
            "0 0 0 0",
            [r * np.cos(theta), r * np.sin(theta), HEIGHT * 0.5],
        )
        obj.set("quat", _xyz([np.cos((theta + np.pi / 2) / 2), 0, 0, np.sin((theta + np.pi / 2) / 2)]))
        obj.set("group", "0")


def make_xml(xml, task, top, init):
    root = ET.fromstring(xml)
    world = root.find("worldbody")
    station = ET.SubElement(world, "body", name="turntable_station", pos=_xyz([*SOURCE_XY, top + 0.006]))
    _box(station, "tt_source", (0.045, 0.045, 0.006), ".14 .49 .27 1")
    rotor = ET.SubElement(world, "body", name="turntable_rotor", pos=_xyz([*PIVOT, top + 0.012]))
    ET.SubElement(
        rotor, "joint", name="turntable_hinge", type="hinge", axis="0 0 1", limited="false", damping=".008"
    )
    ET.SubElement(rotor, "inertial", pos="0 0 0", mass=".42", diaginertia=".0021 .0021 .0042")
    cylinder(rotor, "tt_platter", 0.139, 0.005, [0, 0, 0], ".18 .22 .28 1")
    # Permanent, independently visible features on the carrier outside the insert.
    colors = (".91 .75 .20 1", ".69 .81 .84 1", ".75 .27 .23 1")
    for i, theta in enumerate((0.0, 0.18, 0.56, 0.99, 1.77, 2.12, 2.77, 3.1, 3.32, 4.12, 4.73, 5.4, 5.74)):
        r = 0.13 if i % 3 else 0.134
        _box(
            rotor,
            f"tt_carrier_mark_{i}",
            (0.0027 + 0.00045 * (i % 3), 0.002, 0.0001),
            colors[i % 3],
            (r * np.cos(theta), r * np.sin(theta), 0.0051),
            visual=True,
        )
    target = ET.SubElement(rotor, "body", name="turntable_target", pos=_xyz([RADIAL_OFFSET, 0, 0.012]))
    if task == "turntable_slot":
        _box(target, "tt_floor", FLOOR_HALF, ".13 .44 .72 1", (0, 0, -FLOOR_HALF[2]))
        for axis in (0, 1):
            for sign in (-1, 1):
                half = np.array([*FLOOR_HALF[:2], HEIGHT / 2])
                half[axis] = THICK / 2
                p = np.zeros(3)
                p[2] = HEIGHT / 2
                p[axis] = sign * (FLOOR_HALF[axis] - THICK / 2)
                _box(target, f"tt_wall_{axis}_{sign}", half, ".13 .44 .72 1", p)
        _box(target, "tt_wall_key", (0.009, 0.006, HEIGHT / 2), ".81 .45 .17 1", (-0.048, -0.033, HEIGHT / 2))
        for i, (x, y, sz) in enumerate(
            (
                (-0.041, 0.019, 0.004),
                (-0.046, 0.011, 0.003),
                (0.026, -0.029, 0.006),
                (0.037, -0.029, 0.0025),
                (0.026, -0.022, 0.002),
            )
        ):
            _box(
                target, f"tt_target_mark_{i}", (sz, 0.002, 0.0001), colors[i % 3], (x, y, 0.0001), visual=True
            )
    else:
        cylinder(target, "tt_floor", RADIUS + THICK, 0.003, (0, 0, -0.003), ".13 .44 .72 1")
        ring(root, target)
        if task == "turntable_unmarked":
            # The solid index key sits underneath the opaque socket floor.
            _box(
                target, "tt_hidden_key", (0.014, 0.002, 0.001), ".1 .18 .2 1", (0.016, 0, -0.007)
            )
    bz = top + (0.024 if init == 2 else 0.012) + BLOCK_HALF[2] + 0.0002
    xy = (PIVOT[0] + RADIAL_OFFSET, PIVOT[1]) if init == 2 else SOURCE_XY
    block = ET.SubElement(world, "body", name="turntable_block", pos=_xyz([*xy, bz]))
    ET.SubElement(block, "freejoint", name="turntable_block_free")
    mass = 0.075 if init in (2, 3) else 0.028
    inertia = mass / 3 * (np.sum(BLOCK_HALF**2) - BLOCK_HALF**2)
    ET.SubElement(block, "inertial", pos="0 0 0", mass=str(mass), diaginertia=_xyz(inertia))
    _box(block, "tt_wood", BLOCK_HALF, ".62 .32 .13 1")
    _box(
        block,
        "tt_wood_grain",
        (0.001, 0.009, 0.0001),
        ".31 .15 .06 1",
        (0.008, 0, BLOCK_HALF[2] + 0.0001),
        visual=True,
    )
    return ET.tostring(root, encoding="unicode")


class TurntableAudit:
    def __init__(self, env, task, init):
        self.env, self.task, self.init = env, task, init
        self.m, self.d = env.sim.model._model, env.sim.data._data
        self.target = self.m.body("turntable_target").id
        self.site = self.m.site("gripper0_grip_site").id
        self.hinge = self.m.jnt_dofadr[self.m.joint("turntable_hinge").id]
        self.block = self.m.geom("tt_wood").id
        self.floor = self.m.geom("tt_floor").id
        self.source = self.m.geom("tt_source").id
        self.names = [
            self.m.geom(i).name or self.m.body(self.m.geom_bodyid[i]).name for i in range(self.m.ngeom)
        ]
        self.bodies = [self.m.body(self.m.geom_bodyid[i]).name for i in range(self.m.ngeom)]
        self.robot = [n.startswith(("robot0_", "gripper0_", "mount0_")) for n in self.bodies]
        self.fingers = {
            g
            for g, n in enumerate(self.bodies)
            if "finger" in n and self.robot[g] and (self.m.geom_contype[g] or self.m.geom_conaffinity[g])
        }
        self.walls = {g for g, n in enumerate(self.names) if n.startswith("tt_wall_")}
        self.finger_q = [self.m.jnt_qposadr[self.m.joint("gripper0_finger_joint" + j).id] for j in ("1", "2")]
        self.history = deque(maxlen=10)
        self.step = self.substeps = 0
        self.total_wall = 0.0
        self.violations = {}
        self.robot_depth, self.object_depth = {}, {}
        self.onsets = []
        self.active = set()
        self.tracking_rows = []
        self.phase = None
        self.start = self.d.time
        self.bilateral = self.lifted = self.released = False
        self.pairs = {}
        self.peak_wall = 0.0
        self.bilateral_substeps = 0
        self.minimum_bilateral_force = float("inf")
        self.last_count = 0

    def __enter__(self):
        self.previous = self.env.sim.step
        self.env.sim.step = self.physics_step
        return self

    def __exit__(self, *exc):
        self.env.sim.step = self.previous

    def material_T(self):
        return make_T(self.d.xmat[self.target].reshape(3, 3), self.d.xpos[self.target])

    def eef_T(self):
        return make_T(self.d.site_xmat[self.site].reshape(3, 3), self.d.site_xpos[self.site])

    def begin_tracking(self, phase, desired_material_site=None):
        if phase not in ("constant", "start_stop", "loaded"):
            raise ValueError(f"Unknown tracking phase {phase}")
        self.phase = phase
        self.desired = (
            inv_T(self.material_T()) @ self.eef_T()
            if desired_material_site is None
            else np.asarray(desired_material_site, float).reshape(4, 4).copy()
        )
        return self.desired.copy()

    def end_tracking(self):
        self.phase = None

    def physics_step(self, *args, **kwargs):
        import mujoco

        result = self.previous(*args, **kwargs)
        self.substeps += 1
        now = set()
        fingers = set()
        finger_force = {}
        for i, c in enumerate(self.d.contact):
            a, b = int(c.geom1), int(c.geom2)
            if c.dist >= 0 or self.bodies[a] == self.bodies[b]:
                continue
            depth = -float(c.dist)
            gs = {a, b}
            robot = self.robot[a] or self.robot[b]
            wall = bool(gs & self.walls) and (robot or self.block in gs)
            grasp = self.block in gs and bool(gs & self.fingers)
            if grasp:
                f = next(iter(gs & self.fingers))
                side = 1 if "left" in self.bodies[f] or "joint1" in self.bodies[f] else 2
                fingers.add(side)
            if wall:
                self.peak_wall = max(self.peak_wall, depth)
                self.total_wall = max(self.total_wall, depth)
            if robot or self.block in gs:
                key = "|".join(sorted((self.names[a], self.names[b])))
                force = np.zeros(6)
                mujoco.mj_contactForce(self.m, self.d, i, force)
                if grasp:
                    finger_force[side] = max(finger_force.get(side, 0.0), float(force[0]))
                pair = self.pairs.setdefault(
                    key,
                    dict(
                        geoms=key.split("|"),
                        normal_force_N=0.0,
                        peak_penetration_m=0.0,
                        gripper_load_contact=grasp,
                        wall_contact=wall,
                    ),
                )
                pair["normal_force_N"] = max(pair["normal_force_N"], float(force[0]))
                pair["peak_penetration_m"] = max(pair["peak_penetration_m"], depth)
                if depth >= 0.001 and (
                    wall
                    or (robot and not grasp)
                    or (not robot and self.block in gs and not gs.intersection((self.floor, self.source)))
                ):
                    violations = self.robot_depth if robot else self.object_depth
                    violations[key] = max(violations.get(key, 0.0), depth)
                    self.violations[key] = max(self.violations.get(key, 0.0), depth)
                    now.add(key)
        bilateral_force = min(finger_force.get(1, 0.0), finger_force.get(2, 0.0))
        self.bilateral_substeps += int(bilateral_force > 0.0)
        self.minimum_bilateral_force = min(self.minimum_bilateral_force, bilateral_force)
        if len(fingers) == 2:
            self.bilateral = True
            support = self.floor if self.init == 2 else self.source
            if self.d.geom_xpos[self.block, 2] - self.d.geom_xpos[support, 2] > BLOCK_HALF[2] + 0.021:
                self.lifted = True
        if (
            self.lifted
            and not fingers
            and self.d.qpos[self.finger_q[0]] - self.d.qpos[self.finger_q[1]] > 0.05
        ):
            self.released = True
        for key in now - self.active:
            self.onsets.append(dict(physics_step=self.substeps, pair=key))
        self.active = now
        return result

    def goal(self):
        M = self.material_T()
        block = inv_T(M) @ make_T(self.d.geom_xmat[self.block].reshape(3, 3), self.d.geom_xpos[self.block])
        floor = any({int(c.geom1), int(c.geom2)} == {self.block, self.floor} for c in self.d.contact)
        ext = np.abs(block[:3, :3]) @ BLOCK_HALF
        if self.task == "turntable_slot":
            inside = np.all(np.abs(block[:2, 3]) + ext[:2] <= np.asarray(FLOOR_HALF[:2]) - THICK)
        else:
            inside = np.linalg.norm(block[:2, 3]) + np.linalg.norm(BLOCK_HALF[:2]) <= RADIUS
        oriented = self.task == "turntable_bowl" or abs(float(block[0, 0])) >= np.cos(np.deg2rad(12))
        withdrawal = all(
            (inv_T(M) @ np.r_[self.d.geom_xpos[g], 1])[2] - self.m.geom_rbound[g] >= HEIGHT + 0.005
            or np.linalg.norm(((inv_T(M) @ np.r_[self.d.geom_xpos[g], 1])[:2])) - self.m.geom_rbound[g]
            > 0.075
            for g in self.fingers
        )
        return bool(self.released and floor and inside and oriented and withdrawal)

    def sample(self, step):
        if step != self.step + 1 or self.substeps - self.last_count != 25:
            raise ValueError(f"Turntable dropped an endpoint or physics audit sample at step {step}")
        self.step = step
        self.last_count = self.substeps
        material = self.material_T()
        block = inv_T(material) @ make_T(
            self.d.geom_xmat[self.block].reshape(3, 3), self.d.geom_xpos[self.block]
        )
        self.history.append((self.goal(), block))
        if self.phase:
            pairs = list(self.pairs.values())
            self.tracking_rows.append(
                dict(
                    phase=self.phase,
                    step=step,
                    time_s=step * 0.05,
                    material_world=material.tolist(),
                    eef_world=self.eef_T().tolist(),
                    desired_material_site=self.desired.tolist(),
                    angular_velocity_rad_s=float(self.d.qvel[self.hinge]),
                    wall_max_penetration_m=self.peak_wall,
                    contact_pairs=pairs,
                    bilateral_load_substeps=self.bilateral_substeps,
                    minimum_bilateral_load_force_N=self.minimum_bilateral_force,
                    load_contact_force_N=max(
                        (p["normal_force_N"] for p in pairs if p["gripper_load_contact"]), default=0.0
                    ),
                    substeps=25,
                )
            )
        self.pairs = {}
        self.peak_wall = 0.0
        self.bilateral_substeps = 0
        self.minimum_bilateral_force = float("inf")

    def result(self, raw_goal_success=None):
        stable = len(self.history) == 10 and all(done for done, _ in self.history)
        pspread = rspread = None
        if self.history:
            orig = self.history[0][1]
            pspread = max(float(np.linalg.norm(T[:3, 3] - orig[:3, 3])) for _, T in self.history)
            rspread = max(float(np.linalg.norm(rot_err(T[:3, :3], orig[:3, :3]))) for _, T in self.history)
        return dict(
            scene_collision_free=not self.violations,
            final_stable_10=bool(stable and pspread <= 0.003 and rspread <= 0.05),
            physically_lifted=self.lifted,
            physically_released=self.released,
            bilateral_contact=self.bilateral,
            max_wall_penetration_m=self.total_wall,
            violations=self.violations,
            onsets=self.onsets,
            robot_max_depth=self.robot_depth,
            object_max_depth=self.object_depth,
            physics_substeps=self.substeps,
            control_endpoints=self.step,
            last10_relative_position_spread_m=pspread,
            last10_relative_rotation_spread_rad=rspread,
        )


@contextmanager
def load_turntable(task, init=0, render_size=512):
    from libero10_collision.runtime import HOLD, make_env

    if task not in TASKS or init not in (0, 1, 2, 3):
        raise ValueError(f"Unknown turntable state {task}/{init}")
    env = make_env(SUITE / "tabletop.bddl", seed=7, render_size=render_size)
    try:
        m, d = env.sim.model._model, env.sim.data._data
        gid = m.geom("table_collision").id
        top = d.geom_xpos[gid, 2] + m.geom_size[gid, 2]
        env.reset_from_xml_string(make_xml(env.env.model.get_xml(), task, top, init))
        m, d = env.sim.model._model, env.sim.data._data
        j = m.joint("turntable_hinge").id
        q, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
        for _ in range(10):
            obs, _, _, _ = env.step(HOLD)
        start = d.time
        d.qvel[v] = drive_state(0.0, init)[1]
        if init == 2:
            bid = m.joint("turntable_block_free").id
            d.qvel[m.jnt_dofadr[bid] + 1] = d.qvel[v] * RADIAL_OFFSET
            d.qvel[m.jnt_dofadr[bid] + 5] = d.qvel[v]
        env.sim.forward()
        previous = env.sim.step

        def drive(*args, **kw):
            angle, speed = drive_state(d.time - start, init)
            d.qfrc_applied[v] = np.clip(8.0 * (angle - d.qpos[q]) + 0.45 * (speed - d.qvel[v]), -1.5, 1.5)
            return previous(*args, **kw)

        env.sim.step = drive
        audit = TurntableAudit(env, task, init)
        env.dyna_monitor = audit
        env.env._check_success = audit.goal
        manifest = dict(
            suite="reham_dyna",
            task=task,
            init=init,
            language=TASKS[task],
            goal="release, withdraw and maintain material-frame placement for ten ticks",
        )
        yield env, obs, manifest
    finally:
        env.close()
