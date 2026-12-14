"""Calibrate the material runtime for standalone Panda fixtures."""
from reham.execution.material import MaterialRuntime
from reham.robots.panda.sim_iface import HEAD_CAMERA, WRIST_CAMERA, SimRobot


class PandaRuntime(MaterialRuntime):
    def __init__(self, harness):
        cameras = (HEAD_CAMERA, WRIST_CAMERA)
        super().__init__(harness, dt_s=SimRobot.dt_s, views=cameras, camera_pair=cameras)
