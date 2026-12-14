"""An opening command neither owns new tracks nor counts as an exposure."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.execution.material import MaterialRuntime
from reham.execution.release import OpeningLoad
from reham.world.tracker import AnchorTracker, _color_index
from test_withdrawal import ORIGIN, R, exposure_pair


def rig(hz, ack):
    dt = 1. / hz
    old = exposure_pair(ack - 1, surface=.50, dt=dt)
    points = old[0].backproject(old[0].depth == .25)[0]
    probe = OpeningLoad.capture((points - ORIGIN) @ R, R, ORIGIN, .026, old)
    reads = []
    rb = NS(steps=ack, gap=.026, q=lambda: np.zeros(9),
            eef_pose=lambda: (R, ORIGIN), finger_opening=lambda: rb.gap)

    def width(q, *, conservative):
        assert conservative
        return rb.gap

    def capture(name):
        reads.append((rb.steps, name))
        return rb.frames[name]

    rb.measured_opening, rb.capture = width, capture
    h = NS(rb=rb, capture=capture, table_z=.20, gripper_geom={"tip_z": .01}, log=lambda *a, **k: None)
    rt = MaterialRuntime(h, dt_s=dt, views=probe.cameras, camera_pair=probe.cameras)
    rt.tracker = AnchorTracker(None)
    rt.opening_load = probe
    rt.payload_local = probe.local.copy()
    rt.release_machine.attach()
    rt.release_machine.commit("open", ack)
    rt.release_machine.begin_open(probe.opening, R, ORIGIN)
    return rt, rb, probe, reads


@pytest.mark.parametrize("hz", [15, 20])
@pytest.mark.parametrize("ack", [1, 947])
@pytest.mark.parametrize("surface", [.481, .45], ids=["near", "descent"])
def test_first_eligible_exposure_can_precede_end_of_open(hz, ack, surface):
    rt, rb, probe, reads = rig(hz, ack)
    spacing = hz // 5
    first = ack + (1 if ack == 1 else spacing + 1)
    for step in range(ack, first):
        rb.steps = step
        rb.gap = .078 if step == ack else np.nextafter(probe.opening + .012, 0.)
        rt.observe_opening()
    assert not reads and probe.previous is None
    rb.gap = probe.opening + .012
    for step in range(first, first + spacing + 1):
        rb.steps = step
        rb.frames = {f.name: f for f in exposure_pair(step, surface=surface, dt=rt.dt_s)}
        rt.observe_opening()
        rt.observe_opening()
        if step == first:
            assert rt.release_machine.state == "OPEN_REQUESTED"
            assert probe.previous is not None and probe.previous.step == step
            rt.release_machine.finish_open()
        if step < first + spacing:
            assert rt.opening_active and rt.payload_local is not None and not rt.tracks
            assert reads == [(first, name) for name in probe.cameras]
    assert reads == [(s, name) for s in (first, first + spacing) for name in probe.cameras]
    assert not rt.opening_active and rt.payload_local is None
    assert rt.tracks[f"__released_{step}"].independent_release


def test_first_wide_enough_gap_does_not_prove_pad_separation():
    rt, rb, probe, reads = rig(20, 947)
    rb.gap = probe.opening + .012
    # The pad gap is sufficient to start looking, but the surface is only
    # 5 mm beyond the fingertip and less than 8 mm clear of the pads.
    for rb.steps in (952, 956):
        rb.frames = {f.name: f for f in exposure_pair(rb.steps, surface=.485)}
        rt.observe_opening()
        assert probe.previous is None and not rt.tracks
        assert rt.opening_active and rt.payload_local is not None
    assert len(reads) == 4


@pytest.mark.parametrize("case", ["fresh", "single", "stale", "clock", "encoders", "masked",
                                   "falling", "stale_support", "narrow", "new_command"])
def test_only_independent_sync_pair_can_supply_early_second_measurement(case):
    rt, rb, probe, reads = rig(20, 947)
    rt.secured_grip = (frozenset({"source"}), probe.opening)
    rb.steps, rb.gap = 952, .041
    rb.frames = {f.name: f for f in exposure_pair(rb.steps)}
    rt.observe_opening()
    assert probe.previous is not None and probe.previous.step == 952
    assert rt.opening_active and rt.payload_local is not None
    rt.last_head = exposure_pair(950)[0]
    rt.tracker.discover = lambda *a, **kw: ()
    rb.steps, rb.gap = 954, .058
    frames = exposure_pair(rb.steps, surface=.443 if case == "falling" else .45)
    if case == "single":
        rt.secured_grip = None
    if case == "stale":
        frames[1].step -= 1
    if case == "clock":
        frames[1].t_phys_s = rt.now - rt.dt_s
    if case == "encoders":
        frames[1].q[2] += .001
    if case == "masked":
        frames[1].robot_mask[:] = True
    if case == "stale_support":
        probe.carrier = NS(state="SE3_POSE", _frame=NS(step=948, dt_s=rt.dt_s))
    if case == "narrow":
        rb.gap = .0379
    if case == "new_command":
        rt.release_machine.commit("open", 953)
    rb.frames = {f.name: f for f in frames}
    rt.after_step()
    rt.after_step()
    names = probe.cameras[:1] if case == "single" else probe.cameras
    assert reads == [(952, n) for n in probe.cameras] + [(954, n) for n in names]
    if case == "fresh":
        assert rt.tracks["__released_954"].independent_release
        assert rt.payload_local is None and not rt.opening_active
        assert probe.previous.step == 954
    else:
        assert not rt.tracks and rt.payload_local is not None and rt.opening_active


@pytest.mark.parametrize("phase", ["held", "opening", "unconfirmed"])
def test_aligned_neighbor_cannot_be_absorbed_during_release(phase):
    rt, rb, _, _ = rig(20, 101)
    if phase == "held":
        rt.release_machine.attach()
    if phase == "unconfirmed":
        rt.release_machine.finish_open()
    rb.steps = 105
    rt.hand_driven_id = "source"
    rt.h.checker = NS(attached=None)
    move = np.array([0., -.012, 0.])
    rt.h.rm = NS(site_pose=lambda q: (np.stack([R, R]), np.stack([ORIGIN, ORIGIN + move])))
    x, y = np.mgrid[-.008:.009:.002, -.008:.009:.002]
    local = np.c_[x.ravel(), y.ravel(), x.ravel() * 0.]
    rt.payload_local = rt.grip_template = local
    rt.last_head = exposure_pair(101)[0]
    head = exposure_pair(rb.steps)[0]
    mask = head.depth < .4
    rt.grip_colors = np.zeros(32768, dtype=bool)
    rt.grip_colors[_color_index(head.rgb[mask])] = True
    # An independently moving surface stays 9 mm below the old load while
    # the hand follows the same conveyor for 12 mm. Its relative motion is zero.
    pose = np.eye(4)
    pose[:3, 3] = move
    foreign = NS(anchor_id="neighbor", state="SE3_POSE", ever_moved=True, current_time=rt.now,
                 points=local @ R.T + ORIGIN + move - [0., 0., .009], mask=mask,
                 _capture=rt.last_head, _frame=head, _poses={101: np.eye(4)},
                 measured_transform=pose, linear_velocity=move / .2)

    def discover(*args, **kwargs):
        rt.tracks[foreign.anchor_id] = foreign
        return [foreign]

    rt.tracker.discover = discover
    rt.update(head, discover=True)
    if phase == "held":
        assert not rt.tracks and len(rt.payload_local) > len(local)
    else:
        assert rt.entities == [foreign]
        np.testing.assert_array_equal(rt.payload_local, local)
        assert rt.optical_payload is None
