"""MuJoCo implements a checked waiting clock on its native driver."""
from reham.execution.clock import CheckedWaitClock
from .sim_iface import HEAD_CAMERA, SimRobot, WRIST_CAMERA


class RealtimeSimRobot(CheckedWaitClock, SimRobot):
    view_aliases = {"head": HEAD_CAMERA, "ext": HEAD_CAMERA, "external": HEAD_CAMERA, "wrist": WRIST_CAMERA}
