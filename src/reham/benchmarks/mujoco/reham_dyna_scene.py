"""Evaluator-owned MuJoCo conveyor, task predicate and substep contact audit.

The Panda acts through SimRobot. The carrier is a force-driven prismatic body,
and the loose payload is an ordinary free joint. Neither one is repositioned
during an episode. The policy receives its usual camera images and robot I/O.
"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

SUITE = Path(__file__).resolve().parents[4] / "suites" / "reham_dyna"
SPEED = 0.06
END = 0.35                     # constant-speed straight, in each direction
TURN_SECONDS = 0.8             # cosine speed reversal, beyond the straight
TRAVEL_SECONDS = 2 * END / SPEED
BELT_X = -0.035
STATION_XY = (-0.225, -0.025)
BLOCK_HALF = np.array([.018, .014, .016])
DECK_HALF = np.array([.068, .066, .003])
WALL_THICK = .004
WALL_HEIGHT = .032
STATION_HALF = np.array([.062, .066, .006])
INSTRUCTIONS = {
    "belt_place": "Pick up the wooden block from the stationary green pad and place it inside the moving blue box. Open the gripper and withdraw it above the box.",
    "belt_pick": "Pick up the wooden block from the moving blue belt carrier and place it on the stationary green pad. Open the gripper and withdraw it above the pad.",
}


def belt_command(seconds, init):
    """Desired slide displacement and velocity, in meters and m/s."""
    if init == 2:
        return .265 + SPEED * seconds, SPEED
    if init not in (0, 1):
        raise ValueError("Conveyor init must be 0, 1, or 2")
    t = (seconds + (4.0 if init == 1 else 0.0)) % (2 * (TRAVEL_SECONDS + TURN_SECONDS))
    sign = 1.0
    if t >= TRAVEL_SECONDS + TURN_SECONDS:
        sign = -1.0
        t -= TRAVEL_SECONDS + TURN_SECONDS
    if t <= TRAVEL_SECONDS:
        return sign * (-END + SPEED * t), sign * SPEED
    angle = np.pi * (t - TRAVEL_SECONDS) / TURN_SECONDS
    return (sign * (END + SPEED * TURN_SECONDS / np.pi * np.sin(angle)),
            sign * SPEED * np.cos(angle))


def _xyz(v):
    return " ".join(map(str, v))


def _box(body, name, half, color, pos=(0, 0, 0), *, visual=False):
    attrs = dict(name=name, type="box", size=_xyz(half), pos=_xyz(pos),
                 group="1", rgba=color, friction="1.1 .008 .0002")
    if visual:
        attrs.update(contype="0", conaffinity="0", mass="0")
    return ET.SubElement(body, "geom", attrs)


def _add_scene(xml, task, init, top, y0=None):
    root = ET.fromstring(xml)
    world = root.find("worldbody")
    rail = ET.SubElement(world, "body", name="dyna_rail", pos=_xyz((BELT_X, 0, top + .006)))
    _box(rail, "dyna_rail_surface", (.077, .59, .006), ".18 .20 .23 1")
    station_z = top + STATION_HALF[2]
    station = ET.SubElement(world, "body", name="dyna_station", pos=_xyz((*STATION_XY, station_z)))
    _box(station, "dyna_station_surface", STATION_HALF, ".15 .48 .28 1")
    carrier_z = top + .022
    carrier = ET.SubElement(world, "body", name="dyna_carrier", pos=_xyz((BELT_X, 0, carrier_z)))
    ET.SubElement(carrier, "joint", name="dyna_slide", type="slide", axis="0 1 0",
                  limited="false", damping="0.1")
    ET.SubElement(carrier, "inertial", pos="0 0 0", mass=".35", diaginertia=".0006 .0007 .001")
    _box(carrier, "dyna_deck", DECK_HALF, ".13 .43 .71 1")
    if task == "belt_place":
        for axis in (0, 1):
            for side in (-1, 1):
                half = DECK_HALF.copy()
                half[axis] = WALL_THICK / 2
                half[2] = WALL_HEIGHT / 2
                position = np.zeros(3)
                position[axis] = side * (DECK_HALF[axis] - half[axis])
                position[2] = half[2] + DECK_HALF[2]
                _box(carrier, f"dyna_wall_{axis}_{side}", half, ".13 .43 .71 1", position)
    _box(carrier, "dyna_deck_mark", (.009, .003, .0001), ".90 .74 .30 1",
         (.048, -.052, DECK_HALF[2] + .0001), visual=True)
    if y0 is None:
        y0, _ = belt_command(0, init)
    start = ((*STATION_XY, station_z + STATION_HALF[2]) if task == "belt_place" else
             (BELT_X, y0, carrier_z + DECK_HALF[2]))
    block = ET.SubElement(world, "body", name="dyna_block",
                          pos=_xyz((start[0], start[1], start[2] + BLOCK_HALF[2] + .0002)))
    ET.SubElement(block, "freejoint", name="dyna_block_free")
    ET.SubElement(block, "inertial", pos="0 0 0", mass=".028", diaginertia=".0000042 .0000054 .0000049")
    _box(block, "dyna_wood", BLOCK_HALF, ".70 .40 .17 1")
    _box(block, "dyna_wood_grain", (.012, .0015, .0001), ".42 .21 .09 1",
         (.002, .006, BLOCK_HALF[2] + .0001), visual=True)
    return ET.tostring(root, encoding="unicode")


class ConveyorAudit:
    """Samples all physics substeps for violations and each control endpoint for scoring."""
    def __init__(self, env, task):
        self.env, self.task = env, task
        self.m, self.d = env.sim.model._model, env.sim.data._data
        self.gnames = env.sim.model.geom_names
        self.bnames = [env.sim.model.body_id2name(int(b)) or "" for b in self.m.geom_bodyid]
        self.ids = {name: self.gnames.index(name) for name in
                    ("dyna_wood", "dyna_deck", "dyna_station_surface")}
        self.fingers = np.array([i for i, body in enumerate(self.bnames)
                                 if "finger" in body and (self.m.geom_contype[i] or self.m.geom_conaffinity[i])])
        self.robot = np.array([s.startswith(("robot0_", "gripper0_", "mount0_")) for s in self.bnames])
        self.block = self.ids["dyna_wood"]
        self.source, self.dest = self.ids["dyna_station_surface"], self.ids["dyna_deck"]
        if task == "belt_pick":
            self.source, self.dest = self.dest, self.source
        self.lifted = self.bilateral = self.released = False
        self.finger_q = [int(self.m.jnt_qposadr[env.sim.model.joint_name2id(f"gripper0_finger_joint{i}")])
                         for i in (1, 2)]
        self.robot_contacts, self.object_contacts, self.violations = {}, {}, {}
        self.onsets, self.active = [], set()
        self.history = deque(maxlen=10)
        self.physics_steps = self.endpoint_steps = 0

    def __enter__(self):
        self.previous = self.env.sim.step
        self.env.sim.step = self._sample_physics
        return self

    def __exit__(self, *exc):
        self.env.sim.step = self.previous

    def _sample_physics(self, *args, **kwargs):
        result = self.previous(*args, **kwargs)
        self.physics_steps += 1
        now, gripping = set(), set()
        for c in self.d.contact:
            a, b = int(c.geom1), int(c.geom2)
            if c.dist >= 0 or self.bnames[a] == self.bnames[b]:
                continue
            depth = float(-c.dist)
            ra, rb = self.robot[a], self.robot[b]
            ga, gb = self.gnames[a] or self.bnames[a], self.gnames[b] or self.bnames[b]
            key = "|".join(sorted((ga, gb)))
            if ra and rb:
                # Robosuite omits adjacent link and finger/palm contacts in the model.
                violation = self.bnames[a] != self.bnames[b] and depth >= .001
            elif ra or rb:
                arm, scene = (a, b) if ra else (b, a)
                finger = arm in self.fingers
                if scene == self.block and finger:
                    gripping.add(1 if ("leftfinger" in self.bnames[arm] or "joint1" in self.bnames[arm]) else 2)
                self.robot_contacts[key] = max(depth, self.robot_contacts.get(key, 0.))
                violation = depth >= .001 and (scene != self.block or not finger)
            else:
                self.object_contacts[key] = max(depth, self.object_contacts.get(key, 0.))
                # Block contact with either supporting surface is intentional.
                violation = (self.block in (a, b) and self.source not in (a, b)
                             and self.dest not in (a, b) and depth >= .001)
            if violation:
                now.add(key)
                self.violations[key] = max(self.violations.get(key, 0.), depth)
        self.onsets.extend({"physics_step": self.physics_steps, "pair": k} for k in sorted(now - self.active))
        self.active = now
        if len(gripping) >= 2:
            self.bilateral = True
            lift = self.d.geom_xpos[self.block, 2] - self.d.geom_xpos[self.source, 2]
            if lift > self.m.geom_size[self.source, 2] + BLOCK_HALF[2] + .015:
                self.lifted = True
        if self.lifted and not gripping and self.d.qpos[self.finger_q[0]] - self.d.qpos[self.finger_q[1]] > .05:
            self.released = True
        return result

    def _relative(self, geom):
        """Pose in the destination geom frame; MuJoCo positions are world coordinates."""
        R = self.d.geom_xmat[self.dest].reshape(3, 3)
        return ((self.d.geom_xpos[geom] - self.d.geom_xpos[self.dest]) @ R,
                R.T @ self.d.geom_xmat[geom].reshape(3, 3))

    def _withdrawn(self):
        half = self.m.geom_size[self.dest].copy()
        half[0:2] += .003
        half[2] += (WALL_HEIGHT if self.task == "belt_place" else 0.) + .005
        for g in self.fingers:
            p, R = self._relative(g)
            aabb = self.m.geom_aabb[g]
            c = p + R @ aabb[:3]
            ext = np.abs(R) @ aabb[3:]
            if np.all(np.abs(c) <= half + ext):
                return False
        return True

    def goal(self):
        p, R = self._relative(self.block)
        extent = np.abs(R) @ BLOCK_HALF
        pad = WALL_THICK if self.task == "belt_place" else 0.
        half = self.m.geom_size[self.dest]
        inside = np.all(np.abs(p[:2]) + extent[:2] <= half[:2] - pad)
        supported = any({int(c.geom1), int(c.geom2)} == {self.block, self.dest}
                        for c in self.d.contact)
        return bool(self.released and inside and supported and self._withdrawn())

    def sample(self, step):
        if step != self.endpoint_steps + 1:
            raise ValueError(f"Missed conveyor control endpoint at {step}")
        self.endpoint_steps += 1
        p, R = self._relative(self.block)
        self.history.append((self.goal(), p.copy(), R.copy()))

    def result(self, raw_goal_success=None):
        stable = len(self.history) == 10 and all(row[0] for row in self.history)
        pos_spread = angle_spread = None
        if self.history:
            _, p0, R0 = self.history[0]
            pos_spread = max(float(np.linalg.norm(p-p0)) for _, p, _ in self.history)
            angle_spread = max(float(np.arccos(np.clip((np.trace(R0.T @ R)-1)/2, -1, 1)))
                               for _, _, R in self.history)
        clean = not self.violations
        return {"scene_collision_free": clean, "final_stable_10":
                bool(stable and pos_spread <= .003 and angle_spread <= .05),
                "last10_relative_position_spread_m": pos_spread,
                "last10_relative_rotation_spread_rad": angle_spread,
                "physically_lifted": self.lifted, "physically_released": self.released, "bilateral_contact": self.bilateral,
                "robot_max_depth": self.robot_contacts, "object_max_depth": self.object_contacts,
                "violations": self.violations, "onsets": self.onsets,
                "physics_substeps": self.physics_steps, "control_endpoints": self.endpoint_steps}


@contextmanager
def load_dyna(task, init=0, render_size=512, *, motion_command=belt_command, audit_class=ConveyorAudit):
    from libero10_collision.runtime import HOLD, make_env

    prefix = task.partition("_")[0]
    if prefix in ("ce1", "ce2", "ce3", "turntable"):
        from importlib import import_module
        module = import_module(f".reham_dyna_{prefix}", __package__)
        with getattr(module, f"load_{prefix}")(task, init, render_size) as episode:
            yield episode
        return
    if task not in INSTRUCTIONS or init not in (0, 1, 2):
        raise ValueError(f"Unknown conveyor episode {task!r}, init={init!r}")
    env = make_env(SUITE / "tabletop.bddl", seed=7, render_size=render_size)
    try:
        gid = env.sim.model.geom_name2id("table_collision")
        top = float(env.sim.data.geom_xpos[gid, 2] + env.sim.model.geom_size[gid, 2])
        y0, speed0 = motion_command(0., init)
        env.reset_from_xml_string(_add_scene(env.env.model.get_xml(), task, init, top, y0))
        m, d = env.sim.model._model, env.sim.data._data
        slide = env.sim.model.joint_name2id("dyna_slide")
        q, v = m.jnt_qposadr[slide], m.jnt_dofadr[slide]
        d.qpos[q] = y0
        env.sim.forward()
        for _ in range(10):
            obs, _, _, _ = env.step(HOLD)
        start = d.time
        physics_step = env.sim.step

        def drive_belt(*args, **kwargs):
            y, speed = motion_command(max(0., d.time-start), init)
            d.qfrc_applied[v] = np.clip(700 * (y-d.qpos[q]) + 36 * (speed-d.qvel[v]), -12., 12.)
            return physics_step(*args, **kwargs)

        d.qvel[v] = speed0
        if task == "belt_pick":
            j = env.sim.model.joint_name2id("dyna_block_free")
            d.qvel[m.jnt_dofadr[j] + 1] = speed0
        env.sim.forward()
        env.sim.step = drive_belt
        monitor = audit_class(env, task)
        env.dyna_monitor = monitor
        env.env._check_success = monitor.goal
        manifest = {"suite": "reham_dyna", "task": task, "init": init,
                    "language": INSTRUCTIONS[task], "goal": "release, withdraw, and settle on the destination for ten control steps",
                    "flow": "outbound_only" if init == 2 else "periodic",
                    "initial_stratum": "passed_window" if init == 2 else "replenished_window",
                    "line_speed_mps": SPEED, "phase_offset_s": 4.0 if init == 1 else 0.0}
        yield env, obs, manifest
    finally:
        env.close()
