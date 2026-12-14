"""Frame-time and material-point regression cases in the M4 gate."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from .material_rig import PandaRuntime
from reham.execution.steps import StepLedger, StepReceipt
from reham.world.tracker import TrackedAnchor, UNTRACKED, SE3_POSE
from reham.robots.panda.sim_iface import Frame
from reham.world.spatial_validity import mark_interaction, reverify_static


def replay_bound_candidates(motion, segment, table, measurements, following=None):
    """Isolate the depth and interaction witnesses from the archived single-candidate queue."""
    candidate, = segment["candidates"]
    ident = candidate["anchor_id"]
    entry = table[ident]
    if reason := reverify_static(motion, entry):
        return dict(actions=0, unavailable_anchors=[dict(anchor_id=ident, reason=reason)])
    xyz = np.add(entry["xyz_m"], candidate["offset_xyz_m"]).tolist()
    result = motion.execute(dict(segment, candidates=[dict(candidate, xyz_m=xyz)]))
    # This archived queue records segment totals. Script its contact evidence
    # explicitly instead of inferring a physical action from the reported count.
    rb = motion.rb
    rb.step_segment_id = segment["id"]
    rb.step_ledger = StepLedger([
        StepReceipt(i, None, segment["id"], 0, "contact", (0.,), executed=True, acknowledged=True,
                    post_status="ok") for i in range(rb.steps - result["actions"] + 1, rb.steps + 1)])
    result["anchor_bindings"] = [dict(anchor_id=ident, resolved_xyz_m=xyz)]
    mark_interaction(motion, segment, result, table)
    return result


def _frame(step, depth, name="agentview"):
    size = 96
    rgb = np.zeros((size, size, 3), np.uint8)
    K = np.array([[120., 0., 48.], [0., 120., 48.], [0., 0., 1.]])
    return Frame(name, rgb, np.full((size, size), depth, np.float32), K, np.eye(4),
                 np.zeros((size, size), bool), step, np.zeros(9), dt_s=.05)


def _lost(position=(0., 0., 1.), velocity=(.20, 0., 0.), last=.5):
    bounds = SimpleNamespace(lo=np.array([-.32, -.12, .9]), hi=np.array([.32, .12, 1.12]))
    rb = SimpleNamespace(steps=round(last * 20))
    rt = PandaRuntime(SimpleNamespace(rb=rb, dyna_parts={"cert4d"}, scene=bounds,
                                     checker=SimpleNamespace(attached=None), log=lambda *a, **kw: None))
    patch = TrackedAnchor("lost", state=UNTRACKED, ever_moved=True, points=np.array([position]),
                          center=np.asarray(position), current_time=last, linear_velocity=np.array(velocity))
    # Real TrackedAnchor.transform_at raises if it is ever queried after loss.
    rt.lost["lost"] = patch
    rt.tracker = SimpleNamespace(anchors={"lost":patch}, reacquire=lambda *a, **kw: patch)
    return rt, patch


def _probe(rt, x, t):
    pts = np.array([[x, 0., 1.]])
    return rt.unseen_hit(None, None, None, t, t, swept_fingers=(pts, np.zeros(1)))


def test_spatial_lost_wrist14_head20_and_reentry_after_old_free_ray():
    rt, patch = _lost(position=(.055, 0., 1.), velocity=(.30, 0., 0.))
    wrist = _frame(14, 1.30, "eye_in_hand")
    wrist.depth[:, 51:] = .5  # The old wrist measures empty air at x=0 and an occluder farther right.
    rt.h.rb.steps = 20
    head = _frame(20, .50)
    rt.update(head, wrist, discover=False)
    assert _probe(rt, 0., 1.) is not None
    assert "lost" in rt.lost
    # After 2.5 s the old position is clear. The concealed right-hand region can still hold it.
    head = _frame(73, 1.30)
    head.depth[:, 60:] = .50
    rt.h.rb.steps = head.step
    rt.update(head, discover=False)
    assert _probe(rt, .20, 3.65) is not None
    assert "lost" in rt.lost
    assert _probe(rt, 0., 3.65) is None
    assert _probe(rt, 0., 4.35) is not None


def test_spatial_lost_speed_bound_and_synchronized_sweep():
    rt, _ = _lost(last=1.)
    assert _probe(rt, -.19, 2.)
    assert _probe(rt, .26, 2.) is None
    ck = SimpleNamespace(pr=np.array([.001]), world_points=lambda Q, finger:(Q[:, None, :3], None))
    Q = np.array([[x, 0., 1., 0., 0., 0., 0.] for x in (-.17, .17)])
    mid = rt.unseen_hit(ck, Q, .04, 1., 1.05)
    assert mid and 1. < mid["time_s"] < 1.05
    # The start is outside R(t0) and would overlap R(t1), but the robot moves away faster.
    Q[:, 0] = [.10, .32]
    assert rt.unseen_hit(ck, Q, .04, 1., 1.75) is None


def test_spatial_lost_passed_window_temporary_overlap_and_positive_retirement():
    rt, patch = _lost(last=0.)
    head = _frame(62, .50)
    rt.h.rb.steps = head.step
    other = TrackedAnchor("other", state=SE3_POSE, ever_moved=True, points=patch.points.copy(),
                          center=patch.center.copy(), current_time=head.step*.05)
    rt.tracks["other"] = other
    rt.departures["lost"] = dict(last_step=0, end_step=62, last_time_s=0., end_time_s=3.1, speed_lower_m_s=.15,
                                 world_sign=1., map_boundary_m=.20, last_position_m=0.)
    rt.update(head, discover=False)
    assert rt.missing_anchor_reason("lost") == "target_passed_window"
    assert "lost" in rt.lost
    assert _probe(rt, 0., 3.10)["overlapping_live_anchor"] == other.anchor_id
    other.points = np.array([[.8, 0., 1.]])
    assert "overlapping_live_anchor" not in _probe(rt, 0., 3.11)
    # Every point of the bounded reachable workspace is now actually observed in front of the head's background.
    head = _frame(63, 1.5)
    other.current_time = head.step*.05
    rt.h.rb.steps = head.step
    rt.update(head, discover=False)
    assert "lost" not in rt.lost


def test_spatial_lost_verified_same_material_combines_both_collision_surfaces():
    from .test_reham_dyna_material import material_frame
    patch, other, head = material_frame()
    rt, _ = _lost()
    rt.h.rb.steps = head.step
    rt.h.scene = None
    rt.lost = {patch.anchor_id:patch}
    rt.tracker.anchors = {patch.anchor_id:patch, other.anchor_id:other}
    # Four independently registered poses and current RGB-D support the rigid material association.
    rt.update(head, discover=False)
    assert patch.anchor_id not in rt.lost and other in rt.entities
    assert rt.aliases.get(patch.anchor_id) == other.anchor_id


def _q31():
    path = Path(__file__).parent / "fixtures" / "t02_ep005_q31.json"
    return json.loads(path.read_text())


@pytest.mark.parametrize("changed_depth", [False, True])
def test_spatial_q31_same_batch_tangent_requires_fresh_material(changed_depth):
    rows = _q31()
    segments = [r["segment"] for r in rows]
    assert [s["candidates"][0]["anchor_id"] for s in segments] == ["barrear"]*3
    r0 = rows[0]["result"]["anchor_bindings"][0]
    xyz = np.subtract(r0["resolved_xyz_m"], r0["offset_xyz_m"])
    fr = _frame(rows[0]["step"], xyz[2])
    rb = SimpleNamespace(steps=rows[0]["step"], eef_pose=lambda:(np.eye(3), xyz))
    motion = SimpleNamespace(rb=rb, frames=(fr,), _refresh=lambda: None)
    table = {"barrear":dict(xyz_m=xyz.tolist(), frame_id=1938, view="external", pixel=[23,73]),
             "remote":dict(xyz_m=[.45,.4,.85], frame_id=1938, view="external", pixel=[80,80])}
    results = iter([rows[0]["result"], dict(rows[1]["result"], constrained=True,
                                            force_change_world_N=[4.,0.,0.]), rows[2]["result"]])
    motion.execute = lambda segment: dict(next(results))
    assert replay_bound_candidates(motion, segments[0], table, [], segments[1])["ok"]
    assert not table["barrear"].get("needs_reverify")
    rb.steps = rows[1]["step"]
    assert replay_bound_candidates(motion, segments[1], table, [], segments[2])["ok"]
    assert table["barrear"]["needs_reverify"]
    fr.step = rb.steps
    if changed_depth:
        fr.depth[:] += .06
    blocked = replay_bound_candidates(motion, segments[2], table, [])
    assert blocked["actions"] == 0
    assert blocked["unavailable_anchors"][0]["reason"] == (
        "anchor_moved_after_interaction" if changed_depth else "anchor_stale_after_interaction")
    assert not table["remote"].get("needs_reverify")


@pytest.mark.parametrize("actions,reason", [(0, "wrist_force_jump"), (3, "arrived"), (3, "segment_stall")])
def test_spatial_noninteraction_reuses_same_measured_anchor(actions, reason):
    segments = [r["segment"] for r in _q31()]
    xyz = np.array([0., 0., 1.])
    rb = SimpleNamespace(steps=11, eef_pose=lambda:(np.eye(3), xyz))
    motion = SimpleNamespace(rb=rb, execute=lambda segment:dict(ok=reason=="arrived", candidate=0,
                             actions=actions, reason=reason, force_change_world_N=[0.,0.,0.]))
    table = {"barrear":dict(xyz_m=xyz.tolist(), frame_id=10)}
    replay_bound_candidates(motion, segments[0], table, [], segments[1])
    assert not table["barrear"].get("needs_reverify")
    second = replay_bound_candidates(motion, segments[1], table, [])
    assert second["anchor_bindings"][0]["anchor_id"] == "barrear"


def test_spatial_transition_snapshots_last_trusted_points_before_next_tracking_update():
    rt, patch = _lost()
    rt.lost.clear()
    patch.state = SE3_POSE
    observed = patch.points.copy()
    def lose(ident, head, fallback=None):
        patch.state = UNTRACKED
        return patch
    rt.tracker.update = lose
    rt.h.rb.steps = 11
    rt.update(_frame(11, .50), discover=False)
    assert _probe(rt, observed[0,0], .55)
    patch.points[:] = [1.2,0.,1.]  # the mutable tracker can reuse its array
    assert _probe(rt, observed[0,0], .56)


def test_spatial_world_waypoint_survives_nearby_committed_press():
    seg = _q31()[0]["segment"]
    xyz = np.array([0.,0.,1.])
    motion = SimpleNamespace(rb=SimpleNamespace(steps=12, eef_pose=lambda:(np.eye(3), xyz)),
                             execute=lambda s:dict(ok=False, candidate=0, actions=2, reason="wrist_force_jump"))
    anchors = {"barrear":dict(xyz_m=xyz.tolist(), frame_id=10),
               "safe":dict(xyz_m=xyz.tolist(), frame_id=10, spatial_kind="WORLD_WAYPOINT")}
    replay_bound_candidates(motion, seg, anchors, [])
    assert anchors["barrear"].get("needs_reverify")
    assert not anchors["safe"].get("needs_reverify")


def test_spatial_real_tick_reports_earlier_lost_crossing_witness():
    from reham.execution.intercept import InterceptScheduler
    rt, _ = _lost(last=1.)
    rt.h.checker = SimpleNamespace(pr=np.array([.001]), world_points=lambda Q, finger:(Q[:, None,:3], None))
    scheduler = InterceptScheduler(rt)
    qa = np.r_[[-.17,0.,1.], np.zeros(6)]
    qb = qa.copy()
    qb[0] = .17
    hit = scheduler.check_tick(qa, qb, -1.)
    assert hit["group"] == "untracked_dynamic" and 1. < hit["time_s"] < 1.05


def test_interaction_mark_requires_gripper_receipt_during_that_segment():
    receipt = StepReceipt(8, None, "s", 0, "clock_wait", (0.,), executed=True, acknowledged=True, post_status="ok")
    rb = SimpleNamespace(steps=8, eef_pose=lambda:(np.eye(3), np.zeros(3)), step_segment_id="s",
                         step_ledger=StepLedger([receipt]))
    segment = dict(id="s", object="cup", candidates=[dict(skill="set_gripper",gripper="open")])
    anchors = {"surface":dict(xyz_m=[.01,0.,0.])}
    mark_interaction(SimpleNamespace(rb=rb),segment,dict(candidate=0,actions=1,reason="guard_stop"),anchors)
    assert not anchors["surface"].get("needs_reverify")
    receipt.phase = "gripper"
    mark_interaction(SimpleNamespace(rb=rb),segment,dict(candidate=0,actions=1,reason="wrist_force_jump"),anchors)
    assert anchors["surface"]["interaction_step"] == 8


def test_dynamic_interacted_anchor_rebinds_to_fresh_tracking_or_stops_if_lost(monkeypatch):
    from .test_reham_dyna_candidates import harness
    from reham.geometry import make_T
    m, rt = harness()
    a = rt.tracks["new"]
    rt.reference["new"] = np.eye(4), np.array([0.,0.,.01])
    a.measured_transform = make_T(np.eye(3), [.01,0.,0.])
    a.transform_at = lambda t: a.measured_transform.copy()
    a.current_time = 0.
    anchors = {"new":dict(xyz_m=[0.,0.,.01], needs_reverify=True, interaction_step=0)}
    segment = dict(id="use", object="part", candidates=[dict(skill="move_to_pose", profile="contact",
                    offset_xyz_m=[0.,0.,0.], anchor_id="new", quaternion_wxyz=None, gripper="keep")])
    sync = []
    rt.sync = lambda **kw: sync.append(True)
    sent = []
    def drive(motion, seg, **kw):
        sent.append(seg["candidates"][0]["xyz_m"])
        return dict(ok=True, candidate=0, reason="arrived")
    monkeypatch.setattr("reham.execution.material.execute_segment", drive)
    assert rt.execute(m,segment,anchors,[],[])["ok"] and sync
    np.testing.assert_allclose(anchors["new"]["xyz_m"], [.01,0.,.01])
    np.testing.assert_allclose(sent[0], [.01,0.,.01])
    anchors["new"]["needs_reverify"] = True
    a.state = UNTRACKED
    stopped = rt.execute(m,segment,anchors,[],[])
    assert stopped["actions"] == 0 and stopped["reason"] == "anchor_tracking_lost"
    assert len(sent) == 1
