"""Pin paired prompts to archived exposures and compare supplied timing records, entirely offline.

Inputs are .response.json paths with sibling request files, PNG observations and episode events.
The baseline side comes from the actual archived request. The current side uses AgentProtocol and
a fixed response. No model transport or simulator is constructed. Historical timings cannot stand in
for an interleaved timing trial. Optional paired timing records are separate from the input archive.
"""
from __future__ import annotations

import argparse
import base64
from hashlib import sha256
import json
import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from reham.agent.protocol import AgentProtocol, Calibration, protocol_hash
from reham.perception.frames import FrameSet
from .convert import convert_p22, convert_three_view


def _hash(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _image_digest(rgb):
    return sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()


def _view(name, camera, image, step, q, rgb, dt_s):
    """Only the depth dimensions and intrinsics were archived. No depth samples are reconstructed."""
    h, w = image["height"], image["width"]
    if rgb.shape != (h, w, 3):
        raise ValueError("archived RGB differs from the declared image size")
    k, pose = np.eye(3), np.eye(4)
    k[0, 0], k[1, 1] = camera["focal_length_px"]
    k[:2, 2] = np.asarray(camera["principal_point_px"]) + .5
    pose[:3, 3] = camera["position_world_m"]
    pose[:3, :3] = np.asarray(camera["rotation_world_from_camera"]) @ np.diag([1., -1., -1.])
    meta = {}
    if "2x_box_downsample" in image["source_transform"]:
        meta["native"] = dict(depth=SimpleNamespace(shape=(2*h, 2*w)), K=np.diag([2., 2., 1.]) @ k)
    return SimpleNamespace(name=name, rgb=rgb, step=step, q=q, meta=meta, dt_s=dt_s, T_wc=pose, K=k,
                           depth=SimpleNamespace(shape=(h, w)), robot_mask=SimpleNamespace(shape=(h, w)))


def replay(path, *, dt_s, rate, converter, requests=None):
    """Feed identical RGB and public state to the new renderer. Verify pixels before comparing costs."""
    path = Path(path)
    reply = json.loads(path.read_text())
    raw = converter(reply["output"])
    old = json.loads(path.with_name(path.name.replace(".response.", ".request.")).read_text())
    with (path.parent.parent / "events.jsonl").open() as stream:
        hand_to_site = next(json.loads(line)["hand_to_site"] for line in stream if '"v3_frame_bridge"' in line)
    parts = old["input"][-1]["content"]
    inputs = json.loads(parts[0]["text"])
    step = inputs["frame_id"]
    geometry, ctx = inputs["geometry"], inputs["context"]
    cameras = geometry["cameras"]
    images = [p for p in parts if p["type"] == "input_image"]
    q = np.asarray(inputs["joint_position_rad"])
    frames, expected = [], []
    for (name, camera), image in zip(cameras.items(), images, strict=True):
        png = path.parent / Path(image["file"]).name
        rgb = cv2.cvtColor(cv2.imread(str(png)), cv2.COLOR_BGR2RGB)
        frames.append(_view(name, camera, geometry["image"], step, q, rgb, dt_s))
        expected.append(_image_digest(rgb))
    if requests is None:
        requests = {}
    original = []
    for part in parts:
        if part["type"] == "input_image":
            image = (path.parent / Path(part["file"]).name).read_bytes()
            original.append(dict(type="input_image", image_url="data:image/png;base64," +
                                 base64.b64encode(image).decode("ascii"), detail=part["detail"]))
        else:
            original.append(part)
    fmt = old["text"]["format"]
    requests["baseline"] = dict(kind=fmt["name"], instructions=old["instructions"], content=original,
                                schema=fmt["schema"], history=old["input"][:-1])
    gripper = {k: v for k, v in geometry["gripper"].items()
               if k not in ("asset_provenance", "model", "position_reference", "orientation_reference")}
    rb = SimpleNamespace(steps=step, max_steps=inputs.get("max_steps"), model=None, realtime_factor=rate,
                         joint_vel=lambda: np.asarray(inputs["joint_velocity_rad_s"]),
                         grip_cmd=1. if ctx["gripper_command"] == "close" else -1.)
    if "measured_gap_mm" in inputs:
        gap = inputs["measured_gap_mm"] / 1000.
        rb.finger_joint_rad = lambda: inputs["finger_joint_rad"]
    else:
        left, right = inputs["finger_joints_m"]
        gap = left - right - .001
    rb.finger_opening = lambda: gap

    def fixed(kind, instructions, content, schema, *, effort, history):
        actual = []
        for part in content:
            if part["type"] == "input_image":
                blob = base64.b64decode(part["image_url"].split(",", 1)[1], validate=True)
                bgr = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
                actual.append(_image_digest(bgr[:, :, ::-1]))
        if actual != expected or effort != old["reasoning"]["effort"]:
            raise ValueError("paired observation or reasoning effort mismatch")
        requests["current"] = dict(kind=kind, instructions=instructions, content=content, schema=schema,
                                   history=history)
        return raw, {}

    h = SimpleNamespace(instruction=inputs["task"], rb=rb, model_call=fixed, log=lambda *a, **k: None,
                        astra=SimpleNamespace(effort=old["reasoning"]["effort"]))
    calibration = Calibration(np.asarray(hand_to_site), gripper, {v: v for v in cameras}, dt_s)
    agent = AgentProtocol(h, calibration)
    agent.measured_pose = lambda _q: inputs["robot_pose_wxyz"]
    agent.history.extend(old["input"][:-1])
    agent.measured_anchors.extend(ctx.get("measured_anchors", []))
    caps = ctx["capabilities"]
    agent.active_anchors.update(caps.get("active_anchors", {}))
    if "down0_hand_wxyz" in caps:
        agent.down0 = np.asarray(caps["down0_hand_wxyz"])
    context = {k: ctx[k] for k in ("feedback", "current_segment", "queue_remaining", "segment_history",
                                    "gripper_command", "obstacle_map", "tool_results", "timing")}
    answer = agent.request(FrameSet(cameras, frames), context)
    record = reply["record"]
    return dict(observation_sha256=_hash([inputs, expected]), rgb_sha256=expected,
                baseline_request_sha256=_hash(requests["baseline"]), current_request_sha256=_hash(requests["current"]),
                model=old["model"], effort=old["reasoning"]["effort"], tier=old.get("service_tier"),
                dt_s=dt_s, rate=rate, source_frame=step, reason=ctx["feedback"]["reason"],
                status=answer["status"], actions=len(answer["segments"]), queries=len(answer["measurements"]),
                archived_only={k: record.get(k) for k in ("input_tokens", "output_tokens", "reasoning_tokens",
                                                             "latency_s", "first_text_s")})


def cost(calls, dt_s, rate, window_s=None):
    """Summarize all calls through the first accepted queue, including any repairs."""
    if not calls or any(c["valid_actions"] for c in calls[:-1]):
        raise ValueError("expected calls through one valid action queue")
    durations = [float(c["request_latency_s"]) for c in calls]
    elapsed = sum(durations)
    if not all(math.isfinite(t) and t >= 0 for t in (*durations, elapsed, rate, dt_s)) or dt_s <= 0:
        raise ValueError("invalid timing")
    ticks = math.floor(elapsed * rate / dt_s + 1.e-10)
    tokens = {k: sum(c[k] for c in calls) if all(c.get(k) is not None for c in calls) else None
              for k in ("input_tokens", "output_tokens", "reasoning_tokens")}
    return dict(**tokens, calls=len(calls), repairs=sum(bool(c.get("repair")) for c in calls),
                first_output_s=calls[0].get("request_ttft_s"), elapsed_s=elapsed, ticks=ticks,
                missed_window=None if window_s is None else ticks * dt_s > window_s,
                valid_actions=calls[-1]["valid_actions"],
                first_valid_queue_s=elapsed if calls[-1]["valid_actions"] else None)


def compare(pair, manifest):
    if pair["observation_sha256"] != manifest["observation_sha256"]:
        raise ValueError("measurement is from a different observation")
    for field in ("model", "effort", "tier"):
        if pair[field] != manifest[field]:
            raise ValueError("paired transport settings differ")
    for key in ("baseline", "current"):
        if pair[key][0]["request_sha256"] != manifest[f"{key}_request_sha256"]:
            raise ValueError("renderer input differs from pinned request")
    costs = {k: cost(pair[k], manifest["dt_s"], manifest["rate"], pair.get("window_s"))
             for k in ("baseline", "current")}
    delta = {key: None if costs["current"][key] is None or costs["baseline"][key] is None
             else costs["current"][key] - costs["baseline"][key]
             for key in ("input_tokens", "output_tokens", "reasoning_tokens", "first_output_s", "elapsed_s",
                         "first_valid_queue_s", "ticks", "valid_actions")}
    return dict(**costs, extra_ticks=delta["ticks"], delta=delta)


def samples_for(args, requests):
    return dict(static=replay(args.static, dt_s=.05, rate=0., converter=convert_p22,
                              requests=requests.setdefault("static", {})),
                moving=replay(args.moving, dt_s=.05, rate=1., converter=convert_p22,
                              requests=requests.setdefault("moving", {})),
                correction=replay(args.correction, dt_s=1./15, rate=0., converter=convert_three_view,
                                  requests=requests.setdefault("correction", {})))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("static", "moving", "correction"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--timings", type=Path, help="Optional interleaved measurements keyed by sample name")
    args = parser.parse_args(argv)
    samples = samples_for(args, {})
    if len({(m["model"], m["effort"], m["tier"]) for m in samples.values()}) != 1:
        parser.error("choose recordings with the same model, effort and service tier")
    paired = None
    if args.timings:
        timings = json.loads(args.timings.read_text())
        paired = {key: compare(timings[key], sample) for key, sample in samples.items()}
    print(json.dumps(dict(protocol_sha256=protocol_hash(), live_calls=0, samples=samples,
                          paired_model_measurements=paired), indent=2))


if __name__ == "__main__":
    main()
