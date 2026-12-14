"""Static compatibility, frame retention, step audit and dynamic-shadow regressions."""
from collections import Counter
import time

import numpy as np
import pytest

from reham.world.scene import FREE, OCC, UNKNOWN, SceneMap
from reham.robots.panda.clock import RealtimeSimRobot
from reham.robots.panda.sim_iface import Frame, HEAD_CAMERA, WRIST_CAMERA


def frame(cam, step, size, depth=.5):
    K = np.array([[size, 0., size / 2], [0., size, size / 2], [0., 0., 1.]])
    return Frame(cam, np.full((size, size, 3), step % 255, np.uint8),
                 np.full((size, size), depth, np.float32), K, np.eye(4),
                 np.zeros((size, size), bool), step, np.arange(9, dtype=float))


def fake_robot(factor, latency):
    rb = RealtimeSimRobot.__new__(RealtimeSimRobot)
    rb.steps, rb.size, rb.realtime_factor, rb.sim_model_latency = 0, 32, factor, latency
    rb._request, rb._fraction, rb._extra = None, 0., Counter()
    rb.last_goal = (np.eye(3), np.zeros(3))
    rb.audited = []
    rb.grip_cmd, rb.posture = -1., np.zeros(7)
    rb.q = lambda: np.zeros(9)
    rb.joint_vel = lambda: np.zeros(9)
    rb.eef_pose = lambda: rb.last_goal
    from types import SimpleNamespace
    from reham.robots.panda.step_gate import gate_for
    gate_for(rb).motion = SimpleNamespace(
        h=SimpleNamespace(rm=SimpleNamespace(limits=np.tile([-2., 2.], (7, 1)))),
        wait_checks=lambda predicted: (None, lambda: None),
        _contact_predictor=lambda q, posture: lambda displacement: q[:7] + np.r_[displacement, 0.])


    def step(*args, **kwargs):
        rb.steps += 1
        rb.audited.append(rb.steps)

    rb.step = step
    rb.capture = lambda cam: frame(cam, rb.steps, rb.size)
    return rb


def test_keyframes_and_both_endpoints_live_until_context_exit():
    rb = fake_robot(1., .51)
    with rb.request_frames(rb.capture(HEAD_CAMERA), rb.capture(WRIST_CAMERA)) as chain:
        assert rb.clocked_model_call(lambda x: x)(23) == 23
        for view in ("ext", "wrist"):
            frames = list(chain.frames(view))
            assert [fr.step for fr in frames] == [0, 4, 8, 10]
            assert [fr.rgb.shape[0] for fr in frames] == [32, 16, 16, 32]
            for fr in frames:
                assert fr.pixel_ray_point(fr.K[0, 2] - .5, fr.K[1, 2] - .5)[2] == .5
                np.testing.assert_array_equal(fr.rgb, fr.step)
            assert all(fr.name == (HEAD_CAMERA if view == "ext" else WRIST_CAMERA) for fr in frames)
    assert chain._spool.closed
    assert rb.compensate(.04) == 1  # the last 10 ms from the previous wait were preserved
    assert rb.clock_summary()["extra_steps"] == {"model": 10, "planning": 1}
    assert rb.audited == list(range(1, 12))


def test_paused_clock_preserves_identity_even_with_fixed_model_latency():
    rb = fake_robot(0., 42.5)
    with rb.request_frames(rb.capture(HEAD_CAMERA), rb.capture(WRIST_CAMERA)) as chain:
        assert rb.clocked_model_call(lambda: "reply")() == "reply"
        assert chain.latest is chain.first
        assert list(chain.frames("head")) == [chain.first[0]]
    assert rb.compensate(19) == 0
    assert not rb.audited


def test_wait_failure_charges_every_elapsed_tick_and_releases_stream():
    rb = fake_robot(1., .4)

    def error():
        raise ValueError("broken wire")

    with pytest.raises(ValueError, match="broken wire"):
        with rb.request_frames(rb.capture(HEAD_CAMERA), rb.capture(WRIST_CAMERA)) as chain:
            rb.clocked_model_call(error)()
    assert rb.audited == list(range(1, 9))
    assert chain._spool.closed


def test_real_wall_call_updates_while_transport_is_blocked():
    rb = fake_robot(1., None)

    def poll():
        # Time out if inference runs on the simulator thread.
        end = time.monotonic() + 2.
        while rb.steps < 3 and time.monotonic() < end:
            time.sleep(.002)
        assert rb.steps >= 3
        return rb.steps

    assert rb.clocked_model_call(poll)() >= 3
    assert rb.audited == list(range(1, rb.steps + 1))


def test_dynamic_overlap_blocks_robot_shadow_static_occupancy_and_free_above():
    fr = frame(HEAD_CAMERA, 0, 32)
    # Robot pixel beside the moving region causes native shadow dilation to overlap its rays.
    fr.robot_mask[16, 15] = True
    dyn = np.zeros((32, 32), bool)
    dyn[14:19, 16:19] = True
    scene = SceneMap((-.1, -.1, .40), (.1, .1, .62), res=.01, table_z=0.)
    scene.out_of_view_free_z = 0.
    scene.integrate(fr, dynamic_mask=dyn)
    scene.finalize()
    for z, expected in ((.44, FREE), (.50, UNKNOWN), (.55, UNKNOWN)):
        assert scene.state[tuple(scene.index([.008, .008, z]))] == expected
    assert len(scene.cloud)
    uv, _ = fr.project(scene.cloud)
    col, row = np.floor(uv).astype(int).T
    assert not dyn[row, col].any()
    assert (scene.state == OCC).any()


@pytest.mark.parametrize("when,expected_ticks", [("before", 0), ("after", 1), ("success", 4)])
def test_native_contact_clock_has_one_audited_tick_per_hold(when, expected_ticks):
    from reham.execution.clock import UnsafeClockWait
    rb = fake_robot(1., .2)
    calls = []
    def guard(phase):
        calls.append(phase)
        if when != "before":
            rb.step()
        return when == "success", "clearance", {"test": True}
    rb.clock_hold = guard
    with rb.request_frames(rb.capture(HEAD_CAMERA), rb.capture(WRIST_CAMERA)) as chain:
        wrapped = rb.clocked_model_call(lambda: 42)
        if when == "success":
            assert wrapped() == 42
            assert calls == ["model"] * 4
        else:
            with pytest.raises(UnsafeClockWait) as exc:
                wrapped()
            assert exc.value.phase == "model" and exc.value.reason == "clearance"
        assert chain.latest[0].step == expected_ticks
    assert rb.audited == list(range(1, expected_ticks+1))
    assert rb._extra["model"] == expected_ticks
    if when == "success":
        rb.compensate(.05, "planning")
    else:
        with pytest.raises(UnsafeClockWait) as exc:
            rb.compensate(.05, "planning")
        assert exc.value.phase == "planning" and exc.value.reason == "clearance"
    assert calls[-1] == "planning" and len(calls) == (5 if when == "success" else 2)
    assert rb.steps == expected_ticks + int(when != "before")


def test_confirmed_free_rays_clear_old_measurements_only_in_unblocked_neighborhoods():
    old=frame(HEAD_CAMERA, 0, 64, depth=.50)
    new=frame(HEAD_CAMERA, 4, 64, depth=.55)
    scene=SceneMap((-.16,-.16,.40),(.16,.16,.62),res=.01,table_z=0.)
    scene.integrate(old); scene.merge_cloud()
    new.robot_mask[:,28:34]=True
    dyn=np.zeros_like(new.robot_mask);dyn[:,40:48]=True
    new.depth[:,16:22]=np.nan
    scene.integrate(new,dynamic_mask=dyn,confirm_free_rays=True)
    scene.merge_cloud()
    points=scene.cloud[np.abs(scene.cloud[:,2]-.50)<.001]
    uv,_=old.project(points);u=np.floor(uv[:,0]).astype(int)
    assert np.any((u>=29)&(u<=32)) and np.any((u>=41)&(u<=46)) and np.any((u>=17)&(u<=20))
    assert not np.any((u>=35)&(u<=38))
