"""The first map after opening must use the same exposure as its dynamic tracks."""
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.spatial import cKDTree

from reham.execution.held import HeldObjectPolicy
from reham.execution.intercept import _Surface
from reham.execution.material import MaterialRuntime
from reham.execution.tracked_motion import MaterialMotion
from reham.perception.frames import Frame
from reham.world.scene import SceneMap, UNKNOWN
from reham.world.tracker import AnchorTracker


class Drive(MaterialMotion, HeldObjectPolicy):
    pass


def view(name, shift, step, dt, center):
    # Front and wrist see a moving blue face and a separate red strip.
    v, u = np.mgrid[-40:41, -64:65]
    f = 320. if name == "wrist" else 160.
    x, y = shift + u * .32 / f, v * .32 / f
    moving = (abs(x - center) < .013) & (abs(y) < .014)
    strip = (abs(x - .024) < .002) & (abs(y) < .014)
    depth = np.where(moving | strip, .32, .52)
    rgb = np.full((*v.shape, 3), 40, np.uint8)
    rgb[moving], rgb[strip] = [20, 80, 130], [160, 50, 20]
    pose = np.eye(4)
    pose[0, 3] = shift
    K = np.array([[f, 0., 64.5], [0., f, 40.5], [0., 0., 1.]])
    return Frame(name, rgb, depth, K, pose, np.zeros_like(depth, bool), step, np.zeros(9), dt_s=dt)


def rig(hz, *, lost=False):
    dt, step = 1 / hz, 8
    sensors = [("head", .0), ("wrist", .01)]
    if hz == 15:
        sensors.insert(1, ("side", -.01))
    frames = [view(name, x, step, dt, 0.) for name, x in sensors]
    prev = view("head", .0, step - 2, dt, -.025)
    scene = SceneMap([-.08, -.04, .27], [.08, .04, .38], res=.005)
    robot = NS(steps=step, q=lambda: np.zeros(9), measured_opening=lambda q, **kw: .077)
    rm = NS(site_pose=lambda q: (np.eye(3)[None], np.zeros((1, 3))))
    def noop(*args, **kw):
        pass
    h = NS(rb=robot, checker=NS(attached=None), held=None, rm=rm, scene=scene, table_z=None,
           _remember_free=noop, _clear_vacated=noop, _recall_free=noop, carve_robot=noop,
           _rec=noop, log=noop)
    rt = MaterialRuntime(h, dt_s=dt, views=[f.name for f in frames], camera_pair=("head", "wrist"))
    motion = rt.motion = Drive()
    motion.h, motion.runtime, motion.rb = h, rt, robot
    motion.frames, motion.gaps = (), []
    motion._release_machine = rt.release_machine
    h.reobserve = lambda: motion.observe(*frames)
    rt.release_machine.attach()
    rt.release_machine.commit("open", step - 3)
    rt.release_machine.begin_open(.026, np.eye(3), np.zeros(3))
    rt.tracker = AnchorTracker(None)
    rt.last_head = prev
    calls = []

    def bind(frame, visible):
        mask = (frame.rgb[:, :, 2] == 130) & visible
        a = rt.tracker.bind("rim", None, [frame], observation_mask=mask)
        a.ever_moved = True
        return a

    bind(prev, True)

    def update(ident, head, *, fallback):
        assert ident == "rim" and head is frames[0] and fallback is frames[-1]
        calls.append(head.step)
        return bind(head, not lost)

    rt.tracker.update = update
    rt.tracker.discover = lambda *args, **kw: []
    return rt, frames, calls


@pytest.mark.parametrize("hz", [15, 20])
@pytest.mark.parametrize("lost", [False, True])
def test_release_refresh_owns_only_confirmed_moving_returns(hz, lost):
    rt, frames, calls = rig(hz, lost=lost)
    segment = {"candidates": [dict(skill="set_gripper", profile="contact", gripper="open")]}
    rt.record_segment(rt.motion, segment, dict(candidate=0, ok=True))
    assert calls == [rt.h.rb.steps]
    assert rt.release_machine.pending
    assert rt.last_head is frames[0] and rt.last_wrist is frames[-1]
    # Entering withdrawal in this same tick may neither resample nor count it twice.
    rt.sync(force=True)
    rt.motion._refresh()
    assert calls == [rt.h.rb.steps]
    scene = rt.h.scene
    scene.merge_cloud()
    cloud = cKDTree(scene.cloud)
    center = np.array([.0, .0, .32])
    assert cloud.query([.024, 0., .32])[0] < .003
    assert scene.state[tuple(scene.index(np.array([[0., 0., .35]]))[0])] == UNKNOWN
    if lost:
        assert cloud.query(center)[0] < .003
        assert "rim" in rt.lost
        assert not any(f.meta["dynamic_mask"].any() for f in frames)
    else:
        assert cloud.query(center)[0] > .010
        assert all(f.meta["dynamic_mask"].any() for f in frames)
        # The independent moving hazard still blocks a non-contact finger sweep.
        surface, = [_Surface(track) for track in rt.entities]
        path = np.tile(center, (2, 1, 1))
        hit = surface.swept_hit(path, np.zeros(1), np.array([2]),
                                np.array([rt.now, rt.now + rt.dt_s]), None, None,
                                lambda times: np.tile(center, (len(times), 1, 1)), 0.)
        assert hit["anchor"] == "rim"


@pytest.mark.parametrize("invalid", ["future", "different_exposure", "encoder", "already_ahead"])
def test_pending_map_rejects_out_of_order_data_before_tracking_or_integration(invalid):
    rt, frames, calls = rig(15)
    if invalid == "future":
        for frame in frames:
            frame.step += 1
    elif invalid == "different_exposure":
        frames[1].t_phys_s = rt.now + .01
    elif invalid == "encoder":
        frames[-1].q[0] += .001
    else:
        rt.last_head.step = rt.h.rb.steps + 1
    with pytest.raises(ValueError, match="synchronized"):
        rt.motion._refresh()
    assert not calls and not rt.motion.frames and not rt.h.scene._chunks
    assert rt.release_machine.pending
