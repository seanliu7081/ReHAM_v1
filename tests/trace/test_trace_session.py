"""Cross-driver TRACE decisions and invalidation at the checked launch boundary."""
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace as NS
import time

import numpy as np
import pytest

from reham.execution.intercept import InterceptScheduler, certify_dynamic_timed
from reham.execution.trace import TraceSession, TraceGeometry, unique_goals
from reham.world.tracker import TrackedAnchor, SE3_POSE
from traceplan.contract import SceneSnapshot, EndCandidate, Spheres, TraceResponse, Timed


P = np.array([.10, .10, .10])
R = np.eye(3)
ELBOW = np.array([.25, .25, .25])


def trajectory(dt):
    return Timed(np.array([0., dt]), np.stack([P, P]), np.stack([R, R]),
                 np.zeros((2, 7)), np.zeros(2), np.zeros(2))


def clear_snapshot():
    zeros = np.zeros((32,)*3, bool)
    return SceneSnapshot(1, np.zeros(3), .01, zeros, zeros, zeros, zeros, 0., {})


def make_session(dt=.05, factor=0., *, straight_miss=False):
    checker = NS(attached=None, pr=np.array([.002]), pg=np.array([0]),
                 world_points=lambda qs, f: (np.tile(ELBOW, (len(qs), 1, 1)), None))
    rb = NS(dt_s=dt, steps=0, realtime_factor=factor, eef_pose=lambda: (R,P),
            q=lambda: np.zeros(9), joint_vel=lambda: np.zeros(9))
    h = NS(rb=rb, held=None, rm=NS(), id_map={}, objects={}, checker=checker, cur_stage=None,
           log=lambda *a, **k: None, carve_robot=lambda: None, _tick=lambda *a:None)
    snap = clear_snapshot()
    h.snap, h.commands, h.requests, h.solves = snap, [], [], []

    class Probe(TraceSession):
        def robot_geometry(self):
            limits = {"dt": .05}
            hand = Spheres(np.zeros((1,3)), np.array([.002]), np.array([2]))
            def ik(R, p, q):
                h.solves.append(p.copy())
                return True, np.zeros(7)
            return TraceGeometry({"guard":{"arm": .010}}, limits, limits, lambda *a: hand,
                                 lambda *a: hand, lambda *a: None, lambda *a: ik, lambda *a: [], RuntimeError)

        def _snapshot(self, tag):
            return h.snap

        def execute(self, req, resp, snap, grip, finger):
            h.commands.append(req.request_id)
            return True

    def plan(req, snap, arm, ik):
        h.requests.append(req)
        q = ik(R, P)[1]
        assert q[0] == 0.
        q[0] = .001  # A downstream change must not mutate a cached IK answer.
        if straight_miss and req.mode == "straight":
            return TraceResponse(req.request_id, "no_path", stats=dict(straight_failed=[0]))
        return TraceResponse(req.request_id, "certified", timed=trajectory(dt), end_index=0,
                             valid_while=dict(scene_version=snap.version, start_q=np.zeros(7), holding=req.holding))

    tm = h.tm = Probe(h, device="cpu", budget_ms=60000.)
    tm._svc = NS(plan=plan)
    return tm


def test_protocol_shared_across_both_drives():
    from reham.robots.panda.tracemotion import TraceMotion as Osc
    from reham.robots.droid.tracemotion import TraceMotion as Joint
    for name in ("move", "request", "_flow", "plan", "execute", "valid", "flight"):
        assert getattr(Osc, name) is getattr(Joint, name) is getattr(TraceSession, name)


def test_one_straight_trial_and_one_full_request_share_ik_and_deadline():
    tm = make_session(straight_miss=True)
    end = EndCandidate(R, P)
    assert tm.move([end, replace(end)], "goal")
    req, retry = tm.h.requests
    assert req.mode == "straight" and retry.mode == "trace"
    assert len(req.ends) == 1 and retry.meta["straight_failed"] == [0]
    assert len(tm.h.solves) == 1 and len(tm.h.commands) == 1
    assert 0 < retry.budget_ms <= req.budget_ms <= 10_000.
    assert tm.move([end], "other")
    assert len(tm.h.solves) == 2
    assert [i for i, _, _ in unique_goals([(7, R, P), (13,R,P.copy()), (9,R,P+1e-9)])] == [7, 9]


@pytest.mark.parametrize("change", ["identity", "payload", "expiry", "elbow", "hand", "deadline", "control", "subvoxel"])
def test_wait_cannot_invalidate_then_launch_an_old_certificate(change):
    tm = make_session()
    h = tm.h
    h.checker.attached = NS(pts_site=np.ones((1,3)))
    h.revision = h.now = 0
    close = []
    @contextmanager
    def preview(*args):
        if change == "identity":
            h.revision += 1
        elif change == "payload":
            h.checker.attached.pts_site[0,0] += .005
        elif change == "expiry":
            h.now += .99
        elif change == "control":
            h.rb.max_steps = h.rb.steps
        elif change == "subvoxel":
            h.snap = replace(h.snap, version=2, meta={"exact_revision": "same occupancy, new surface"})
        elif change == "deadline":
            tm._deadline = time.monotonic() - .1
        else:
            occ = h.snap.occ.copy()
            p = ELBOW if change == "elbow" else P
            occ[tuple((p/h.snap.res).astype(int))] = True
            h.snap = replace(h.snap, version=2, occ=occ)
        try:
            yield
        finally:
            close.append(True)
    with tm.flight(certificate=preview, revision=lambda:h.revision, clock_s=lambda:h.now, valid_until_s=1.):
        assert tm.move([EndCandidate(R,P)], "goal") is None
    assert not h.commands and h.last_move["status"] == "void_certificate"
    assert tm._flight.certificate is None and close == [True]


@pytest.mark.parametrize("dt", [.05, 1/15])
@pytest.mark.parametrize("factor", [0., 1.])
def test_physical_deadline_and_controller_period(dt, factor):
    tm = make_session(dt, factor)
    rb = tm.h.rb
    with tm.flight(valid_until_s=.25):
        assert tm.remaining_ms() == pytest.approx(250. if factor else 10000.)
        assert tm.move([EndCandidate(R,P)], "goal")
        assert tm.h.requests[-1].limits["dt"] == dt
        with tm.flight(valid_until_s=.5):
            assert tm._flight.valid_until_s == .25
        rb.steps += 10
        assert tm.remaining_ms() == 0.
        assert tm.move([EndCandidate(R,P)], "expired") is None
        assert len(tm.h.commands) == 1


@pytest.mark.parametrize("dt", [.05, 1/15])
@pytest.mark.parametrize("factor", [0., 1.])
@pytest.mark.parametrize("moving", [True, False])
def test_paused_and_advancing_clocks_reject_between_sample_crossings(dt, factor, moving):
    tm = make_session(dt, factor)
    x = ELBOW - np.array([.05, 0., 0.])
    a = TrackedAnchor("part", state=SE3_POSE, points=x[None], center=x, ever_moved=moving,
                      linear_velocity=np.array([.10/dt if moving else 0., 0., 0.]))
    rt = NS(h=tm.h, now=0., entities=[a], tracks={"part":a}, last_jump=None)
    scheduler = InterceptScheduler(rt)
    assert scheduler.dt_s == dt
    cert = trajectory(dt)
    hit = certify_dynamic_timed(tm.h.checker, cert, rt.now, rt.entities, .04)
    if moving:
        assert hit["group"] == "arm" and hit["interval_start"] == 0
    else:
        assert hit is None
    a.prediction_horizon_s = .5 * dt
    hit = certify_dynamic_timed(tm.h.checker, cert, rt.now, rt.entities, .04)
    assert hit["group"] == "expired_prediction"
    a.state = "UNTRACKED"
    hit = certify_dynamic_timed(tm.h.checker, cert, rt.now, rt.entities, .04)
    assert hit["group"] == "untracked_dynamic"


@pytest.mark.parametrize("factor", [0.,1.])
def test_stationary_binding_keeps_ranked_goals_and_checks_new_evidence(factor):
    tm = make_session(factor=factor)
    h = tm.h
    h.ex = NS()
    anchor = TrackedAnchor("part", state=SE3_POSE, points=P[None])
    rt = NS(h=h, now=0., entities=[], frame=anchor, tracks={"part":anchor})
    scheduler = InterceptScheduler(rt)
    goals = [(3,R,P), (8,R,P+.02)]
    def execute(*args):
        guard = h.ex.dynamic_flight_guard
        assert guard(None,None,0,False) is None
        anchor.ever_moved = True
        assert guard(None,None,0,False)["reason"] == "motion_evidence_changed"
        return False
    def ordinary(requested, name):
        assert requested is goals
        assert tm._flight.prepare is None
        assert not tm.move([EndCandidate(r,p) for _,r,p in requested], name)
        return False, "blocked", {}
    tm.execute = execute
    assert scheduler.transit(ordinary, goals, "part")[1] == "blocked"
    assert h.ex.dynamic_flight_guard is None


@pytest.mark.parametrize("dt", [.05, 1/15])
def test_full_tick_watch_finds_crossings_and_payload_changes_after_launch(dt):
    from reham.execution.trace_body import load_snapshot

    tm = make_session(dt)
    h = tm.h
    speed = .1/dt
    point = ELBOW - [.05, 0., 0.]
    crossing = TrackedAnchor("passing", state=SE3_POSE, points=point[None], center=point, ever_moved=True,
                              linear_velocity=np.array([speed,0.,0.]))
    rt = NS(h=h, now=0., frame=None, entities=[crossing], tracks={"passing":crossing}, last_jump=None,
            has_unseen=False, guarded_world_points=lambda ck,Q,f: ck.world_points(Q,f))
    scheduler = InterceptScheduler(rt)
    scheduler._terminal_step = 3
    scheduler._target = None
    scheduler._flight_grip = -1.
    scheduler._flight_payload = load_snapshot(h)
    q = h.rb.q()
    assert scheduler.check_dynamic_q(q[:7],.04,0.) is None
    assert scheduler.check_dynamic_q(q[:7],.04,dt) is None
    hit = scheduler._watch(q,q[:7],0,False)
    assert hit["reason"] == "dynamic_guard" and 0 < hit["time_s"] < dt
    rt.entities = []
    assert scheduler._watch(q,q[:7],0,False) is None
    h.checker.attached = NS(pts_site=np.zeros((1,3)))
    assert scheduler._watch(q,q[:7],0,False)["reason"] == "payload_changed"


@pytest.mark.parametrize("dt", [.05, 1/15])
def test_terminal_command_after_last_interpolation_requires_its_own_certificate(dt):
    from reham.execution.intercept import _Retry

    tm = make_session(dt)
    point = ELBOW - [.15, 0., 0.]
    crossing = TrackedAnchor("passing", state=SE3_POSE, points=point[None], center=point, ever_moved=True,
                              linear_velocity=np.array([.1/dt,0.,0.]))
    rt = NS(h=tm.h, now=0., entities=[crossing], tracks={"passing":crossing}, last_jump=None)
    timed = trajectory(dt)
    assert certify_dynamic_timed(rt.h.checker, timed, 0., rt.entities, .04) is None
    with pytest.raises(_Retry) as stop:
        InterceptScheduler(rt)._launch_certificate(timed,.04,None)
    assert stop.value.reason == "dynamic_path_blocked"
    assert stop.value.detail["interval_start"] == 1


@pytest.mark.parametrize("case", ["terminal_reserve", "bad_horizon", "deadline", "wrong_period"])
def test_refuse_launch_outside_the_remaining_host_window(case):
    tm = make_session()
    h = tm.h
    horizon = np.inf
    if case == "terminal_reserve":
        h.rb.max_steps = 11
        h.terminal_observation_steps = 10
    elif case == "bad_horizon":
        horizon = -np.inf
    elif case == "deadline":
        h.deadline = time.monotonic() - .001
    else:
        h.rb.dt_s = 1/15  # Planner returned a stale 20 Hz grid.
    with tm.flight(valid_until_s=horizon):
        assert tm.move([EndCandidate(R,P)], "host") is None
    assert not h.commands


@pytest.mark.parametrize("limit", ["search", "host_deadline", "physical_age", "wall"])
def test_perception_delay_is_charged_before_the_first_ik_and_search_retries_share_the_deadline(monkeypatch, limit):
    from reham.execution import trace
    from reham.execution.transit import TransitPolicy

    tm = make_session()
    h = tm.h
    h.ex = NS()
    h.rb.grip_cmd = -1.
    h.rm.limits = np.tile([-3.,3.], (7,1))
    tm.cfg["seed_budget_s"] = 0.
    t = NS(wall=0., sampled=0)
    monkeypatch.setattr(trace, "time", NS(monotonic=lambda:t.wall, time=lambda:t.wall))
    rt = NS(h=h, now=0., entities=[], frame=None, tracks={}, has_unseen=False)
    operations = []
    motion = TransitPolicy()
    motion.h, motion.rb, motion.gripper_command = h, h.rb, "open"
    motion._refresh = lambda: None
    motion._attach = lambda name: True
    motion.transit_failure = RuntimeError
    motion.trace_ladder = {"tube0":.004, "tube_k":.022, "v_min":.05, "guard":{"finger":.005}}
    def observe(name, goals):
        if not t.sampled:
            t.wall += 20.
        operations.append(("observe",h.rb.steps))
        t.sampled += 1
        return ()
    def posture(*args,**kwargs):
        operations.append(("ik",tm.remaining_ms()))
        t.wall += .8
        return np.zeros((1,7))
    motion._object_points, h.rm.solve_ik = observe, posture
    def charge():
        operations.append(("account",t.wall))
        if limit == "physical_age":
            rt.now = 1.1
            h.rb.steps = 22
    if limit == "physical_age":
        rt.frame = TrackedAnchor("obj",state=SE3_POSE,points=P[None])
        rt.frame.valid_until_s = 1.
    if limit == "host_deadline":
        h.deadline = 15.
    if limit == "wall":
        h.max_wall_s, h.elapsed = 14.,lambda:t.wall
    def plan(req, snap, arm, ik):
        h.requests.append(req)
        t.wall += 4.
        return TraceResponse(req.request_id,"no_path",stats={"stage":"search"})
    tm._svc.plan = plan
    goals = [(0,R,P)]
    successor = dict(candidates=[dict(skill="move_to_pose",profile="contact",xyz_m=[.1,.1,.178],quaternion_wxyz=None)])
    with tm.flight(account=charge, resume=lambda:None):
        result = InterceptScheduler(rt).transit(motion._transit,goals,"object",next_segment=successor)
    assert not result[0] and not h.commands
    assert operations[:2] == [("observe",0),("account",20.)]
    if limit == "search":
        assert operations[2] == ("ik",10_000.)
        assert len(h.requests) >= 2 and h.requests[0].budget_ms == pytest.approx(9200.)
        assert h.requests[-1].budget_ms <= 5200. + 1.e-6
    else:
        assert not h.requests and all(key != "ik" for key,_ in operations)
        assert result[1] == ("expired_prediction" if limit == "physical_age" else "certificate_deadline")


def test_guard_only_shell_is_present_in_both_request_geometries_and_timed_checks():
    from reham.execution.motion import guarded_points
    from reham.robots.droid.tracemotion import payload_spheres as joint_payload
    from reham.robots.panda.tracemotion import payload_spheres as cartesian_payload

    tm = make_session()
    checker = tm.h.checker
    checker.attached = NS(pts_site=np.zeros((1,3)), guard_extra_site=None)
    checker.rm = NS(full_q=lambda q,f:q,
                    site_pose=lambda q:(np.tile(np.eye(3),(len(q),1,1)),np.zeros((len(q),3))))
    checker.world_points = lambda q,f: (np.tile(ELBOW,(len(q),1,1)),np.zeros((len(q),1,3)))
    obstacle = TrackedAnchor("block",state=SE3_POSE,points=P[None],center=P)
    assert certify_dynamic_timed(checker,trajectory(.05),0.,[obstacle],.04) is None
    checker.attached.guard_extra_site = P[None]
    for encode in (joint_payload, cartesian_payload):
        assert np.any(np.linalg.norm(encode(checker.attached).centers - P,axis=1) < .001)
    assert checker.world_points(np.zeros((2,7)),.04)[1].shape == (2,1,3)
    assert guarded_points(checker,np.zeros((2,7)),.04)[1].shape == (2,2,3)
    assert certify_dynamic_timed(checker,trajectory(.05),0.,[obstacle],.04)["group"] == "payload"


@pytest.mark.parametrize("update", ["fresher", "same_sample", "replacement", "lost", "absent", "future"])
def test_planning_wait_can_only_earn_new_forecast_from_fresh_same_body_evidence(update):
    tm = make_session()
    a = TrackedAnchor("box", state=SE3_POSE, ever_moved=True, points=P[None], current_time=.9)
    a.prediction_horizon_s = 2.7
    rt = NS(h=tm.h, frame=None, entities=[a], now=.9)
    deadline = InterceptScheduler(rt)._prediction_window(None)
    with tm.flight(prediction_until=deadline, clock_s=lambda:rt.now):
        assert tm._flight.horizon_s == pytest.approx(3.6)
        rt.now = 3.35
        a.prediction_horizon_s = 4.
        if update != "same_sample":
            a.current_time = 3.3
        if update == "replacement":
            rt.entities = [replace(a)]
        if update == "lost":
            a.state = "UNTRACKED"
        if update == "absent":
            rt.entities = []
        if update == "future":
            a.current_time = 3.4
        assert (tm._physical_remaining() >= 1.25) == (update == "fresher")
        with tm.flight(valid_until_s=3.55):
            assert tm._physical_remaining() <= .21


def test_slow_previous_wait_limits_only_the_intercept_proposal_and_never_extends_the_horizon():
    tm = make_session(factor=1.)
    h = tm.h
    h.held = 2
    a = TrackedAnchor("box",state=SE3_POSE,points=P[None],current_time=23.05,ever_moved=True,
                      linear_velocity=np.array([0.,-.06,0.]))
    a.prediction_horizon_s = 4.
    phases = []
    rt = NS(h=h,now=23.05,frame=a,entities=[a],following=[],tracks={a.anchor_id:a})
    def pose(t):
        phases.append(t)
        return R,P
    rt.target_pose = pose
    scheduler = InterceptScheduler(rt)
    scheduler._plan_delay_s = 5.
    def propose(*args):
        return False,"refused",{}
    assert scheduler.transit(propose,[(0,R,P+[0.,.32,0.])],"box")[1] == "refused"
    assert phases == [pytest.approx(27.05)]
    a.prediction_horizon_s = .4
    assert scheduler.transit(propose,[(0,R,P+[0.,.32,0.])],"box")[1] == "expired_prediction"
    assert len(phases) == 1


@pytest.mark.parametrize("dt", [.05, 1/15])
@pytest.mark.parametrize("case", ["ok", "host", "flight", "expiry", "spent"])
def test_pending_physical_time_charged_once_per_retry_and_replay_never_extends_host_bound(monkeypatch, dt, case):
    from reham.execution import trace, clock

    state = NS(wall=0.)
    wall = NS(time=lambda: state.wall, monotonic=lambda: state.wall)
    monkeypatch.setattr(clock, "time", wall)
    monkeypatch.setattr(trace, "time", wall)
    tm = make_session(dt, 1., straight_miss=True)
    tm.cfg["seed_budget_s"] = 0.
    h, rb = tm.h, tm.h.rb
    rb.control_wall_s, rb.sim_time, rb._fraction = 0., 0., .01
    h.deadline = 10. if case == "host" else 100.
    search = trace.SearchBudget(10_000.)
    charged = []

    def compensate(seconds, reason):
        assert reason == "planning"
        if not seconds:
            return
        charged.append(seconds)
        total = seconds + rb._fraction
        count = int(total / dt + 1e-9)
        rb.steps += count
        rb.sim_time, rb._fraction = rb.steps * dt, total - count * dt
        # A slow simulator replays 1.2s of effective time in 28 seconds.
        state.wall += 28.
        rb.control_wall_s += 28.

    rb.compensate = compensate
    plan = tm._svc.plan

    def timed_plan(req, snap, arm, ik):
        state.wall += 1.6 if case == "spent" else .5
        return plan(req, snap, arm, ik)

    tm._svc.plan = timed_plan
    expires = 1.26 if case == "expiry" else 3.
    with clock.planning_clock(NS(h=h, rb=rb)), tm.flight(
        search=search, valid_until_s=expires, deadline_s=10. if case == "flight" else 100.
    ):
        assert tm.begin_search()
        state.wall += .2
        result = tm.move([EndCandidate(R, P)], "goal")
        if case == "ok":
            assert search.deadline_s - state.wall == pytest.approx(8.8)
            assert tm.remaining_ms() == pytest.approx(1790.)
    first, retry = h.requests[:2]
    if case == "expiry":
        assert h.requests[2].budget_ms == pytest.approx(50.)
    assert first.budget_ms == pytest.approx(1000 * (expires - .21))
    assert retry.budget_ms == pytest.approx(first.budget_ms - (1600 if case == "spent" else 500))
    expected = [1.2, .5] if case == "expiry" else [3.4 if case == "spent" else 1.2]
    assert charged == pytest.approx(expected)
    assert bool(result) is (case == "ok")
    assert len(h.commands) == int(case == "ok")


@pytest.mark.parametrize("phase", ["certificate", "staging_perception", "interaction_certificate",
                                    "staging_search", "rejected_plan"])
@pytest.mark.parametrize("limit", ["solver", "host", "flight", "exposure", "no_tick", "prior_timeout"])
def test_compensation_only_pauses_solver_while_real_holds_are_replayed(monkeypatch, phase, limit):
    from reham.execution import clock, trace
    now = NS(t=10.)
    timebase = NS(monotonic=lambda: now.t)
    monkeypatch.setattr(clock, "time", timebase)
    monkeypatch.setattr(trace, "time", timebase)
    tm = make_session(.05, 1.)
    h, rb = tm.h, tm.h.rb
    scheduler = InterceptScheduler(NS(h=h))
    rb._fraction, rb.control_wall_s, rb.sim_time = .01, 0., 0.
    h.deadline = 10.5 if limit == "host" else 30.
    search = trace.SearchBudget(1000.)
    charges = []

    def compensate(seconds, reason):
        if not seconds:
            return
        charges.append((seconds, reason))
        now.t += 2.
        if limit != "no_tick":
            rb.steps += 4
            rb.sim_time = rb.steps * rb.dt_s
            rb.control_wall_s += 2.

    rb.compensate = compensate
    with tm.flight(search=search, deadline_s=10.5 if limit == "flight" else 30.,
                   valid_until_s=.20 if limit == "exposure" else 20.):
        tm._set_deadline()
        spent = 1.2 if limit == "prior_timeout" else .2
        if phase == "rejected_plan":
            with clock.planning_clock(NS(h=h, rb=rb)):
                now.t += spent
        else:
            now.t += spent
            scheduler._compensate(spent, phase, search)
        assert len(charges) == 1 and charges[0][0] == pytest.approx(spent)
        assert charges[0][1] == ("planning" if phase == "rejected_plan" else phase)
        assert search.deadline_s == pytest.approx(11. if limit == "no_tick" else 13.)
        assert tm.remaining_ms() == pytest.approx(800. if limit == "solver" else 0.)
        assert rb.steps == (0 if limit == "no_tick" else 4)


@pytest.mark.parametrize("dt", [.05, 1/15])
@pytest.mark.parametrize("stop", [False, True])
def test_staging_uses_live_posture_after_camera_wait_and_never_grants_contact_early(dt, stop):
    from reham.execution.material import MaterialRuntime

    tm = make_session(dt)
    h, rb = tm.h, tm.h.rb
    h.scene = NS(lo=np.zeros(3), hi=np.ones(3))
    h.max_wall_s, rb.steps = None, 40
    h.motion = NS(frames=[NS(step=0)])
    pose = P.copy()
    rb.q = lambda: np.r_[pose, np.zeros(4), .03, -.03]
    rb.eef_pose = lambda: (R, pose.copy())

    def transform(t):
        matrix = np.eye(4)
        matrix[1,3] = .06*t
        return matrix

    a = NS(anchor_id="box", linear_velocity=np.array([0.,.06,0.]), angular_velocity=np.zeros(3),
           current_time=0., transform_at=transform, state=SE3_POSE)
    rt = NS(h=h, now=0., frame=a, last_jump=None, refresh_staging_map=lambda: None,
            near_clock_anchor="box", clock_observing=False)
    scheduler = InterceptScheduler(rt)
    poses = []
    holds = []

    def guarded_hold():
        assert rt.near_clock_anchor is None and rt.awaiting_handoff
        holds.append(rb.steps)
        return True, "ok", {}

    rt._world_hold = guarded_hold

    def advance(ticks):
        rb.steps += ticks
        rt.now += ticks * dt
        a.current_time = rt.now
        pose[1] = P[1] + .06*rt.now

    def camera_wait(seconds, phase):
        assert phase == "staging_perception"
        assert MaterialRuntime.clock_hold(rt, phase)[0]
        if stop:
            raise RuntimeError("unsafe hold")
        advance(round(1.25/dt))

    def preview(q, rotation, position, phase, following, finger, target, standoff, search):
        # A 75 mm difference between the physical pose and the old pre-wait
        # pose must not masquerade as a step-zero continuous IK failure.
        np.testing.assert_array_equal(q[:3], position)
        np.testing.assert_array_equal(position, pose)
        assert phase == pytest.approx(rt.now)
        assert finger == pytest.approx(.03)
        poses.append(position.copy())
        if len(poses) == 1:
            advance(round(.2/dt))  # Invalidate the first preview during its own compensation.

    scheduler._preview, rb.compensate = preview, camera_wait
    actual = dict(R=R, p=P, nominal=P, standoff=0., aim_transform=np.eye(4))
    if stop:
        with pytest.raises(RuntimeError, match="unsafe hold"):
            scheduler._phase_gate(actual, [object()], .04)
        assert not poses
    else:
        ok, why, detail = scheduler._phase_gate(actual, [object()], .04)
        assert ok and why == "arrived" and detail["handoff_ok"]
        assert len(poses) == 2 and poses[0][1] > P[1]+.07
        np.testing.assert_array_equal(detail["standoff_target_m"], pose)
    assert holds == [40]
    assert not rt.awaiting_handoff and not rt.clock_observing


@pytest.mark.parametrize("dt", [.05, 1 / 15])
@pytest.mark.parametrize("case", ["fresh", "blind", "expired_twice", "blocked", "neighbor", "brake", "at_entry"])
def test_pending_crossing_only_refreshes_an_expiring_target_once(dt, case):
    from reham.execution.intercept import _Retry

    h = make_session(dt).h
    rb = h.rb
    h.scene = NS(lo=np.zeros(3), hi=np.ones(3))
    h.max_wall_s = None
    h.motion = NS(frames=[NS(step=0)])
    crossing = 0. if case == "at_entry" else .4

    def transform(t):
        T = np.eye(4)
        T[0, 3] = (t - crossing) * .1
        return T

    a = NS(anchor_id="carrier", current_time=0., transform_at=transform, state=SE3_POSE,
           linear_velocity=np.array([.1, 0., 0.]), angular_velocity=np.zeros(3))
    rt = NS(h=h, frame=a, now=0., last_jump=None, refresh_staging_map=lambda: None)
    scheduler = InterceptScheduler(rt)
    scheduler._outside_outbound = lambda *args: False
    previews, holds = [], []
    refusal = dict(group="expired_prediction", anchor="other" if case == "neighbor" else a.anchor_id)

    def sample(force):
        assert force
        if case != "blind":
            a.current_time = rt.now

    def wait(n, finger, contact_target, **kwargs):
        assert n == 1 and len(holds) < 12
        if len(previews) == 1:
            assert contact_target is None
        if case == "brake":
            raise _Retry("dynamic_wait_blocked")
        holds.append(rt.now)
        rb.steps += 1
        rt.now = rb.steps * dt
        if len(previews) == 2:
            sample(True)

    def preview(q, R, p, phase, *args):
        previews.append((a.current_time, phase))
        if len(previews) == 1 or case == "expired_twice":
            return refusal
        if case == "blocked":
            return dict(group="finger", reason="dynamic_collision")

    rt.sync, scheduler._safe_wait, scheduler._preview = sample, wait, preview
    actual = dict(R=R, p=P, nominal=P, standoff=0., aim_transform=np.eye(4))
    ok, why, detail = scheduler._phase_gate(actual, [object()], .04)
    assert not rt.awaiting_handoff
    if case == "fresh":
        assert ok and why == "arrived" and detail["handoff_ok"]
        assert rt.now == pytest.approx(crossing)
    else:
        assert not ok
        if case == "brake":
            assert why == "dynamic_wait_blocked"
        else:
            assert why == "interaction_window"
            assert detail["group"] == ("finger" if case == "blocked" else "expired_prediction")
    if case in ("at_entry", "neighbor", "brake"):
        assert not holds
    assert len(previews) == (2 if case in ("fresh", "expired_twice", "blocked") else 1)
    if len(previews) == 2:
        assert previews[1][0] > previews[0][0]
        assert previews[1][1] == pytest.approx(crossing)
