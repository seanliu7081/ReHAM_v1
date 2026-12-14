"""Calibrated DROID cameras and native joint command interface."""
from reham.agent.session import create_session
from reham.execution.tracked_motion import MaterialMotion
from . import reham as native
from .protocol import calibration


class DroidMotion(MaterialMotion, native.ReHAMMotion):
    interrupts = (native.EpisodeStopped,)


def run_agent(h, left_fr=None, right_fr=None, wrist_fr=None):
    frames = (left_fr, right_fr, wrist_fr)
    if any(f is None for f in frames):
        frames = h.capture_triplet()
    if getattr(h, "scene", None) is None:
        h.build_scene(frames[:2])
    return create_session(h, calibration(h), DroidMotion).run(frames)
