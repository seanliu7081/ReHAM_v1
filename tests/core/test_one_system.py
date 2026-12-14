"""A fourth, analytic RGB-D rig. All decisions, including CPU TRACE, use the production core."""
from dataclasses import asdict
import json
import os
import runpy
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.agent.client import FrozenReplies
from reham.agent.policy import effective_policy
from reham.agent.protocol import Calibration
from reham.agent.session import create_session
from reham.execution.clock import CheckedWaitClock
from reham.execution.payload import PayloadReleaseMachine
from reham.execution.servo import ServoStep, run_servo
from reham.execution.steps import StepCommitGate, StepLedger, issue_step
from reham.execution.trace import TraceSession, TraceGeometry
from reham.execution.tracked_motion import MaterialMotion
from reham.execution.transit import TransitPolicy
from reham.perception.frames import Frame
from reham.runtime import config
from reham.world.dynamics import requires_prediction
from reham.world.scene import SceneMap
from traceplan import synthetic as scene


class ColorMasks:
    def predict(self, rgb, uv):
        return [(np.all(rgb == rgb[uv[1], uv[0]], axis=2), 1.)]


class JointPort(StepCommitGate):
    def _wire(self, command):
        return command.q

    def _predict(self, command):
        return command.q

    def _send(self, command, phase):
        def advance():
            self.robot.position[:7] = command.q

        issue_step(self.robot, command.q, advance, phase)

    def command(self, q, phase, **guards):
        return self.commit_one(NS(q=q, grip=-1.), phase, **guards)

    def hold_one(self, phase, **guards):
        return self.command(self.robot.q()[:7], phase, **guards)


class AnalyticRig(CheckedWaitClock):
    """Three prismatic axes, a fixed wrist and a calibrated 80 mm gap."""
    grip_cmd = -1.
    max_steps = 240
    size = 96

    def __init__(self, hz, factor, latency):
        super().__init__(realtime_factor=factor, sim_model_latency=latency)
        self.dt_s = 1 / hz
        self.steps = 0
        self.position = np.r_[.35, -.045, .32, np.zeros(4), .04, -.04]
        self.model = NS(limits=np.tile([-3., 3.], (9, 1)),
                        site_pose=lambda q: (np.tile(scene.R_DOWN, (len(q), 1, 1)), q[:, :3]),
                        solve_ik=lambda R, p, q, **kw: np.r_[p, np.zeros(4)][None])
        self.step_ledger, self.step_gate = StepLedger(), JointPort(self)
        self.posture = self.q()[:7]
        self.speed = 0.
        self.stop_motion_s = np.inf
        self.occluded = False

    def q(self):
        return self.position.copy()

    def eef_pose(self):
        return scene.R_DOWN, self.q()[:3]

    @staticmethod
    def joint_vel():
        return np.zeros(9)

    @staticmethod
    def finger_opening():
        return .08

    def capture(self, name):
        # The registered cameras see the same material and have zero stereo baseline.
        rgb = np.full((96, 96, 3), 30, np.uint8)
        depth = np.ones(rgb.shape[:2])
        mask = np.zeros_like(depth, bool)
        mask[:8, :8] = True
        if self.occluded:
            mask[30:70] = True
        else:
            travel_s = min(max(0., self.sim_time - .2), self.stop_motion_s)
            x = 39 + round(travel_s * self.speed / .004)
            rgb[36:63, x:x + 18] = [175, 45, 20]
            depth[36:63, x:x + 18] = .8
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = scene.R_DOWN, [.35, 0., 1.]
        K = np.array([[200., 0., 48.], [0., 200., 48.], [0., 0., 1.]])
        return Frame(name, rgb, depth, K, T, mask, self.steps, self.q(), dt_s=self.dt_s)


class AnalyticTrace(TraceSession):
    def robot_geometry(self):
        hand = scene.default_hand()
        return TraceGeometry(scene.MARGINS, scene.LIMITS, scene.LIMITS, lambda *args: hand, None,
                             lambda *args: scene.trivial_arm_check,
                             lambda *args: lambda R, p, q=None: (True, np.r_[p, np.zeros(4)]),
                             lambda *args: scene.safety_terms(hand, None, 0.), RuntimeError)

    def _snapshot(self, tag):
        return self.h.snapshot

    def _execute_timed(self, req, resp, snap, grip, finger):
        # Perfect state feedback at the hardware boundary. The sweep, timing,
        # validity and selected original index have all been computed by TRACE.
        h = self.h
        for i, q in enumerate(resp.timed.q[1:]):
            guard = h.ex.dynamic_flight_guard
            assert guard(h.rb.q(), q, i, False) is None
            assert h.rb.step_gate.command(q, "trajectory").ok
            assert guard(h.rb.q(), q, i, True) is None
        return NS(status="done")


class RigMotion(MaterialMotion, TransitPolicy):
    trace_ladder = scene.MARGINS
    transit_failure = RuntimeError
    gripper_command = "open"
    _obstacle_stop = None

    def __init__(self, h, bridge):
        self.h, self.rb, self.bridge = h, h.rb, bridge
        self.release_machine = PayloadReleaseMachine()
        pads = scene.default_hand().select("finger")
        self._contact_model = NS(
            points=NS(radius=pads.radii, group=np.full(len(pads.radii), 2)),
            points_world=lambda q, groups: (q[:3] + pads.centers @ scene.R_DOWN.T, None))
        h.motion = self

    def observe(self, *frames):
        self.frames = frames

    def _attach(self, name):
        assert self.h.held is None
        return True

    def _refresh(self):
        self.runtime.sync(force=True)

    def set_obstacles(self, boxes):
        self.boxes = boxes

    def _contact(self, candidate, R, p, name):
        assert candidate["skill"] == "wait"
        def propose(tick):
            q = self.rb.q()[:7]
            return ServoStep(NS(q=q, grip=-1.), q, lambda: None)
        return run_servo(self, self.rb.step_gate, candidate, name, propose)


def reply(status, *ops, meas=()):
    return dict(s=status, why="Check the marker", meas=list(meas), ops=list(ops), boxes=None)


SCRIPT = [
    reply("exec", "T @bad+0,0,.10 | T @part+0,0,.10 @obs",
          meas=["bad: external 1,1", "part: external 48,48"]),
    reply("exec", "C @part+0,0,.30"),
    reply("exec", "wait 1"),
    reply("done"),
]


def make_session(tmp_path, *, hz=20, views=2, factor=0., latency=.2, script=SCRIPT):
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "replies.json"
    path.write_text(json.dumps(script))
    rb = AnalyticRig(hz, factor, latency)
    client = FrozenReplies(path, log_dir=tmp_path)
    events = []
    checker = NS(attached=None, pr=np.array([.002]), pg=np.array([0]),
                 world_points=lambda q, f: (np.tile([.18, 0., .30], (len(q), 1, 1)), None))
    h = NS(rb=rb, rm=rb.model, ex=NS(), checker=checker, snapshot=scene.box_scene(),
           id_map={}, objects={}, held=None, cur_stage=None, run_dir=tmp_path, astra=client, seg=None,
           scene=NS(lo=np.array([.05, -.45, -.02]), hi=np.array([.85, .45, .62])), _finger=lambda: .04,
           instruction="Observe the marker above the table.", finished=False, max_wall_s=None,
           timing={}, ledger=[], table_z=0., save_img=lambda *args: None, capture=rb.capture, elapsed=lambda: 0.,
           events=events, log=lambda kind, **fields: events.append((kind, fields)),
           _tick=lambda *args: None, carve_robot=lambda: None)
    h.tm = AnalyticTrace(h, device="cpu")
    cameras = views if isinstance(views, dict) else dict(
        list(dict(external="eye", wrist="palm", spare="duplicate").items())[:views])
    calibration = Calibration(np.eye(3), dict(nominal_open_inner_gap_m=.08), cameras, rb.dt_s,
                              tracking_views=("external", "wrist"))
    session = create_session(h, calibration, RigMotion)
    session.world.tracker._point = ColorMasks()
    return session


@pytest.fixture
def fixed_cost(monkeypatch):
    # Preserve physical exposure times while replaying a deterministic compute trace.
    for target in ("agent.loop", "agent.session", "perception.measurement", "execution.material",
                   "execution.intercept"):
        monkeypatch.setattr(f"reham.{target}.monotonic", lambda: 5.)
    monkeypatch.setattr("reham.execution.clock.time", NS(monotonic=lambda: 5.))


def run_fixture(folder, *, policy=None, **options):
    session = make_session(folder, **options)
    h = session.h
    if policy is not None:
        assert h.policy == policy
    status = session.run([h.capture(name) for name in session.views])
    assert status == "finished", (status, h.ledger)
    ends = [fields["result"] for event, fields in h.events if event == "v3_segment_end"]
    assert len(ends) == 3, (ends, [row for row in h.events if row[0] == "v3_protocol_repair"])
    transit, refusal, wait = ends
    assert transit["candidate"] == 1 and transit["ok"] and transit["actions"] > 0
    assert transit["unavailable_anchors"][0]["candidate"] == 0
    assert transit["anchor_bindings"][0]["anchor_id"] == "part"
    assert refusal["actions"] == 0 and refusal["reason"] == "target_exceeds_profile_envelope"
    assert wait["ok"] and wait["actions"] == 1
    assert len(h.rb.step_ledger.receipts) == h.rb.steps and h.rb.step_ledger.pending is None
    assert all(r.acknowledged and r.post_status == "ok" for r in h.rb.step_ledger.receipts)
    assert {r.candidate for r in h.rb.step_ledger.receipts if r.phase == "trajectory"} == {1}
    return session


def _label_launches(tmp_path, monkeypatch, *, factor=0.):
    from reham.benchmarks.mujoco.runner import parse_args
    original = config.profile("libero")
    original["clock"]["wait_rate"] = factor
    launches = []
    # Stop at the interpreter boundary and substitute the same analytic sensor
    # and command ports for every environment. The CLI and arguments are real.
    monkeypatch.setattr(os, "execve", lambda exe, args, env: launches.append((args, env["REHAM_PROFILE"])))
    for label in ("libero", "dynamic", "robolab", "fourth"):
        root = tmp_path / label
        root.mkdir()
        env = root / "environment.json"
        env.write_text(json.dumps(dict(original, benchmark=label)))
        monkeypatch.setitem(config.PROFILES, label, env)
        cli = str(config.ROOT / "run.py")
        monkeypatch.setattr(sys, "argv", [cli, label, "--task", "t00"])
        monkeypatch.setattr(sys, "path", list(sys.path))
        runpy.run_path(cli, run_name="__main__")
        argv, profile = launches.pop()
        opts = parse_args(argv[2:])
        monkeypatch.setenv("REHAM_PROFILE", profile)
        spec = config.selected("panda")
        assert spec["benchmark"] == label
        assert opts.realtime_factor == factor
        yield root, argv, opts, spec


def _decisions(h, replies):
    requests = [json.loads(f.read_text()) for f in sorted(h.run_dir.glob("*.request.json"))]
    assert len(requests) == len(replies)
    certificates = [(row["id"], row["result"], row["stage"], row["end_index"])
                    for k, row in h.events if k == "trace_result"]
    assert certificates and certificates[-1][1] == "certified"
    evidence = [(key, row) for key, row in h.events
                if key in {"motion_evidence", "dyna_transit_certificate", "dyna_handoff", "v3_segment_end"}]
    receipts = [dict(asdict(r), episode=None) for r in h.rb.step_ledger.receipts]
    return requests, h.policy_manifest, h.ledger, receipts, certificates, evidence


def test_label_only_replay_reaches_one_policy_with_identical_visible_content_and_actions(
        tmp_path, monkeypatch, fixed_cost):
    traces = []
    for root, argv, opts, spec in _label_launches(tmp_path, monkeypatch):
        session = run_fixture(root, hz=spec["control_hz"], factor=opts.realtime_factor,
                              policy=effective_policy(opts))
        traces.append((argv, _decisions(session.h, SCRIPT)))
    for trace in traces[1:]:
        assert trace == traces[0]


@pytest.mark.parametrize("hz", (15, 20))
@pytest.mark.parametrize("factor", (0., 1.))
@pytest.mark.parametrize("speed", (0., .020))
def test_intercept_by_observed_motion_under_both_clocks(tmp_path, monkeypatch, fixed_cost, hz, factor, speed):
    script = [reply("exec", f"wait {hz}", meas=["part: external 48,48"]),
              reply("exec", "T @bad+0,0,.10 | T @part+0,0,.10 @obs", meas=["bad: external 1,1"]),
              reply("block")]
    traces = []
    # The injected rig owns its sampling rate. Vary its physical inputs independently
    # of each CLI label and keep all four exposures and control histories comparable.
    for root, argv, opts, spec in _label_launches(tmp_path, monkeypatch, factor=factor):
        session = make_session(root, hz=hz, factor=opts.realtime_factor, script=script)
        assert session.h.policy == effective_policy(opts)
        _run_motion(session, hz, factor, speed)
        traces.append((argv, _decisions(session.h, script)))
        assert traces[-1] == traces[0], spec["benchmark"]


def _run_motion(session, hz, factor, speed):
    h = session.h
    h.rb.speed = speed
    assert session.run([h.capture(name) for name in session.views]) == "blocked"
    assert h.rb.clock_summary()["extra_steps"].get("model", 0) == round(3 * .2 * factor * hz)
    ends = [row["result"] for key, row in h.events if key == "v3_segment_end"]
    assert len(ends) == 2 and ends[0]["ok"] and ends[1]["ok"], ends
    assert ends[0]["actions"] == hz
    assert ends[1]["unavailable_anchors"] == [
        dict(candidate=0, anchor_id="bad", reason="selected_pixel_robot_occluded")]
    assert ends[1]["eligible_candidate_indices"] == [1] and ends[1]["candidate"] == 1
    assert ends[1]["anchor_bindings"][0]["candidate"] == 1
    assert {r.candidate for r in h.rb.step_ledger.receipts if r.phase == "trajectory"} == {1}
    assert session.world.signals["part"].state == ("moving" if speed else "stationary")
    assert bool(ends[1].get("handoff_ok")) == bool(speed)
    timed = [row for key, row in h.events if key == "dyna_transit_certificate"]
    handoffs = [row for key, row in h.events if key == "dyna_handoff"]
    assert bool(timed) == bool(handoffs) == bool(speed)
    if speed:
        assert handoffs[-1]["handoff_ok"] and handoffs[-1]["candidate"] == 1
        assert timed[-1]["cert4d"] and "part" in timed[-1]["entities"]
        assert timed[-1]["launch"] >= 1. + .4 * factor - 1.e-8
        assert timed[-1]["arrive"] > timed[-1]["launch"]
    assert any(row["result"] == "certified" for key, row in h.events if key == "trace_result")
    assert session.world.diagnostics()["max_observation_gap_s"] <= .2 + 1.e-8


@pytest.mark.parametrize("hz", [15, 20])
@pytest.mark.parametrize("speed", [0., .005, .02, .06])
def test_raster_motion_response_through_exposures_and_checked_ticks(tmp_path, fixed_cost, hz, speed):
    """A 4 mm pixel can stay unchanged for 0.8 s during real 5 mm/s drift."""
    session = make_session(tmp_path, hz=hz)
    rb, world = session.h.rb, session.world
    initial = session.capture()
    session.observe(initial)
    session.decide(initial, {"timing": {}}, 5.)
    rb.speed = speed
    start = world.diagnostics()["keyframes"]
    changes = []
    for step in range(1, 2 * hz + 1):
        assert rb.step_gate.command(rb.q()[:7], "contact").ok
        signal = world.signals["part"]
        if not changes or signal.state != changes[-1][1]:
            changes.append((step / hz, signal.state))
        if speed and any(s in ("suspect", "moving") for _, s in changes):
            assert signal.state in ("suspect", "moving")
            assert "part" not in world.stationary_tracks(step)
    stats = world.diagnostics()
    assert stats["max_observation_gap_s"] <= .2 + 1.e-8
    assert 10 <= stats["keyframes"] - start <= 2 * hz
    if not speed:
        assert [s for _, s in changes] == ["unknown", "stationary"]
        return
    first = next(t for t, s in changes if s == "moving")
    assert first <= {.005: 1.5, .02: .65, .06: .4}[speed] + 1.e-8
    if speed == .005:
        assert world.signals["part"].horizon_s <= .4
        # Continue through two more crossings and then stop for long enough
        # to distinguish an actual rest from another subpixel plateau.
        rb.stop_motion_s = 3.8
        for step in range(2 * hz + 1, 6 * hz + 1):
            assert rb.step_gate.command(rb.q()[:7], "contact").ok
            if step <= 4 * hz:
                assert world.signals["part"].state in ("moving", "suspect")
        assert world.signals["part"].state == "stationary"


@pytest.mark.parametrize("hz", [15, 20])
def test_material_disappears_and_returns_without_reusing_old_velocity(tmp_path, fixed_cost, hz):
    session = make_session(tmp_path, hz=hz)
    rb, world = session.h.rb, session.world
    initial = session.capture()
    session.observe(initial)
    session.decide(initial, {"timing": {}}, 5.)
    rb.speed = .02
    observed = []
    for step in range(1, 3 * hz + 1):
        rb.occluded = 1. < step / hz <= 1.6
        assert rb.step_gate.command(rb.q()[:7], "contact").ok
        signal = world.signals["part"]
        if not observed or observed[-1] != signal.state:
            observed.append(signal.state)
        if signal.state == "lost":
            assert world.has_unseen and "part" in world.lost and not signal.horizon_s
        if signal.reason == "reacquired":
            assert world.tracks["part"].prediction_horizon_s == .4
    assert observed == ["unknown", "suspect", "moving", "lost", "unknown", "suspect", "moving"]
    assert not world.has_unseen


@pytest.mark.parametrize("hz", [15, 20])
def test_stopped_target_requires_map_coverage_and_reactivates_on_motion(tmp_path, fixed_cost, hz):
    session = make_session(tmp_path, hz=hz)
    h, world = session.h, session.world
    rb = h.rb
    initial = session.capture()
    session.observe(initial)
    session.decide(initial, {"timing": {}}, 5.)
    rb.speed, rb.stop_motion_s = .02, .8
    for _ in range(2 * hz):
        assert rb.step_gate.command(rb.q()[:7], "contact").ok
    world.sync(force=True)
    track = world.tracks["part"]
    assert world.signals["part"].state == "stationary" and track.ever_moved
    assert requires_prediction(track) and track in world.entities
    step = rb.steps
    assert not world.stationary_tracks(step + 1)
    proposed = world.stationary_tracks(step)
    assert "part" in proposed
    h.scene = SceneMap(lo=[.1, -.2, 0], hi=[.6, .2, .4])
    cloud = track.collision_points
    h.scene.add_surface(cloud, step=step - 1)
    h.scene.add_surface(cloud[:3], step=step)
    world.confirm_stationary_map(proposed, step)
    assert requires_prediction(track)
    h.scene.add_surface(cloud, step=step)
    world.carried_ids.add("part")
    world.confirm_stationary_map(proposed, step)
    assert requires_prediction(track)
    world.carried_ids.clear()
    world.confirm_stationary_map(proposed, step)
    assert not requires_prediction(track) and track not in world.entities
    assert track.settled_map_step == track.object_arrival_step == step and track.ever_moved
    rb.stop_motion_s = 1.4
    for _ in range(hz // 5):
        assert rb.step_gate.command(rb.q()[:7], "contact").ok
    world.sync(force=True)
    assert world.signals["part"].state in ("moving", "suspect")
    assert requires_prediction(track) and track in world.entities


def test_redundant_view_does_not_change_eligibility_or_control(tmp_path, fixed_cost):
    sessions = [run_fixture(tmp_path / str(n), views=n) for n in (2, 3)]
    a, b = [s.h for s in sessions]
    assert a.policy_manifest["policy_sha256"] == b.policy_manifest["policy_sha256"]
    assert a.policy_manifest["calibration_sha256"] != b.policy_manifest["calibration_sha256"]
    assert a.ledger == b.ledger
    assert [r.command for r in a.rb.step_ledger.receipts] == [r.command for r in b.rb.step_ledger.receipts]


@pytest.mark.parametrize("factor", [0., 1.])
def test_permuted_sensor_delivery_and_redundant_camera_preserve_interception(tmp_path, fixed_cost, factor):
    script = [reply("exec", "wait 20", meas=["part: external 48,48"]),
              reply("exec", "T @part+0,0,.10 @obs"), reply("block")]
    histories = []
    for index, views in enumerate((2, dict(spare="duplicate", wrist="palm", external="eye"))):
        session = make_session(tmp_path / str(index), factor=factor, script=script, views=views)
        h = session.h
        h.rb.speed = .02
        assert session.world.camera_pair == ("eye", "palm")
        assert session.run([h.capture(name) for name in reversed(session.views)]) == "blocked"
        evidence = [row for key, row in h.events if key == "dyna_transit_certificate"]
        assert evidence and evidence[-1]["cert4d"]
        histories.append((evidence, [r.command for r in h.rb.step_ledger.receipts]))
    assert histories[0] == histories[1]


def test_camera_names_and_measured_poses_are_validated_before_the_first_request(tmp_path, fixed_cost):
    session = make_session(tmp_path)
    rb = session.h.rb
    with pytest.raises(ValueError, match="sensor"):
        session.run([rb.capture("eye"), rb.capture("eye")])
    a, b = [rb.capture(key) for key in session.views]
    b.q[3] += .01
    with pytest.raises(ValueError, match="encoder"):
        session.run([a, b])
    assert not session.h.astra.calls and not rb.step_ledger.receipts
