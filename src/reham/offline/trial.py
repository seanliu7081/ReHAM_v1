"""Run an explicit paired transport check on the three pre-registered public simulation captures.

Without --send-six the program only validates input hashes, local parsers and login availability.
No simulation is stepped. Each side gets one attempt per capture with the selected credential.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from reham.agent.actions import compile_dsl
from reham.agent.chatgpt_auth import DEFAULT_STORE, TokenStore
from reham.agent.llm import AstraClient
from reham.agent.protocol import protocol_hash
from reham.execution.batch import ActionBatch
from .audit import _REFERENCE
from .paired import _hash, compare, samples_for


ORDER = (("static", "baseline"), ("static", "current"), ("moving", "current"),
         ("moving", "baseline"), ("correction", "baseline"), ("correction", "current"))


def subscription_ready():
    if not (DEFAULT_STORE / "active.json").is_file():
        return False
    status = TokenStore().status()
    return status["connected"] and any(
        p["active"] and p["plan_use_granted"] and p["expires_at"] > time.time() + 120
        for p in status["profiles"]
    )


def transport_ready(auth):
    if auth == "subscription":
        return subscription_ready()
    if auth == "api_key":
        return bool(os.environ.get("OPENAI_API_KEY", "").strip())
    raise ValueError("unknown credential source")


def validate(raw, request, side, baseline):
    """Return the number of syntactically executable segments. No motion or depth is simulated."""
    state = json.loads(request["content"][0]["text"])
    geometry = state["geometry"]
    step = state["frame_id"]
    if side == "current":
        cameras = {k: tuple(reversed(v["display_wh"])) for k, v in geometry["cameras"].items()}
        try:
            result = compile_dsl(raw, frame_id=step, views=cameras,
                                 active_anchors=state["context"]["active_anchors"],
                                 down0_hand_wxyz=state["down0_hand_wxyz"])
            ActionBatch.parse(result, step)
        except ValueError:
            return "rejected", 0
    else:
        opts = dict(frame_id=step, image_shape=[geometry["image"]["height"], geometry["image"]["width"]])
        caps = state["context"]["capabilities"]
        kind = "three-view" if len(geometry["cameras"]) == 3 else "p22"
        if kind == "p22":
            opts.update(active_anchors=caps["active_anchors"], down0_hand_wxyz=caps["down0_hand_wxyz"])
        old = subprocess.run([sys.executable, "-B", "-c", _REFERENCE, str(baseline), kind],
                             input=json.dumps([raw, opts]), text=True, check=True, capture_output=True)
        result = json.loads(old.stdout.splitlines()[-1])
        if "error" in result:
            return "rejected", 0
    return result["status"], len(result["segments"])


def verify(samples, requests, locked):
    if locked["protocol_sha256"] != protocol_hash() or locked["samples"] != samples:
        raise ValueError("paired observations, protocol or request content changed since registration")
    for name, side in ORDER:
        sample = samples[name]
        if sample[side + "_request_sha256"] != _hash(requests[name][side]):
            raise ValueError("request digest mismatch")
        if (sample["effort"], sample["tier"]) != ("high", "default"):
            raise ValueError("wrong reasoning or service tier")
        if sample["model"] != samples["static"]["model"]:
            raise ValueError("paired model mismatch")


def measure(samples, requests, args):
    """Use one ordinary transport and preserve a private, partial result on failures."""
    if not transport_ready(args.auth):
        raise RuntimeError(f"no active {args.auth} credential")
    mode = "chatgpt_oauth" if args.auth == "subscription" else "api_key"
    credentials = (dict(store_dir=DEFAULT_STORE) if args.auth == "subscription"
                   else dict(api_key=os.environ["OPENAI_API_KEY"]))
    out = args.out
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    client = AstraClient(out / "model", **credentials, model=samples["static"]["model"],
                         effort="high", service_tier="default", retries=0, max_calls=len(ORDER))
    results = {name: {k: entry[k] for k in ("model", "effort", "tier", "observation_sha256")}
               for name, entry in samples.items()}
    for name, side in ORDER:
        request = requests[name][side]
        if not transport_ready(args.auth) or client.auth_mode != mode:
            raise RuntimeError(f"unavailable or unexpected {args.auth} transport")
        digest = _hash(request)
        if digest != samples[name][side + "_request_sha256"]:
            raise ValueError("pinned request has changed")
        raw, record = client.call(**request)
        if record["effective_service_tier"] != "default" or record["attempts"] != 1:
            raise RuntimeError("transport mismatch")
        status, count = validate(raw, request, side, args.baseline)
        item = {k: record.get(k) for k in ("input_tokens", "output_tokens", "reasoning_tokens",
                                           "request_ttft_s", "request_latency_s")}
        item.update(status=status, valid_actions=count, request_sha256=digest, repair=False)
        results[name][side] = [item]
        (out / "timings.json").write_text(json.dumps(results, indent=2))
    return {k: compare(results[k], sample) for k, sample in samples.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("static", "moving", "correction"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=Path(".cache/one/baseline"))
    parser.add_argument("--out", type=Path, default=Path("runs/one_system/m2/live"))
    parser.add_argument("--send-six", action="store_true", help="send exactly the six reviewed requests at most")
    parser.add_argument("--auth", choices=("subscription", "api_key"), default="subscription",
                        help="explicit transport for both sides, with no credential fallback")
    args = parser.parse_args(argv)
    requests = {}
    samples = samples_for(args, requests)
    locked = json.loads(Path("docs/M2_INPUTS.json").read_text())
    verify(samples, requests, locked)
    # Validate both parsers and the recorded queues before starting any transport.
    from .convert import convert_p22, convert_three_view
    for name, pair in requests.items():
        original = json.loads(getattr(args, name).read_text())["output"]
        converted = (convert_three_view if name == "correction" else convert_p22)(original)
        expected = samples[name]["status"], samples[name]["actions"]
        if (validate(original, pair["baseline"], "baseline", args.baseline) != expected or
                validate(converted, pair["current"], "current", args.baseline) != expected):
            raise ValueError("the archived queue does not round trip")
    ready = transport_ready(args.auth)
    report = dict(protocol_sha256=protocol_hash(), locked_inputs_match=True,
                  auth=args.auth, live_calls=0, paired_model_measurements=None)
    report[args.auth + "_ready"] = ready
    if args.send_six:
        if not ready:
            parser.error(f"no active {args.auth} credential")
        report["paired_model_measurements"] = measure(samples, requests, args)
        report["live_calls"] = len(ORDER)
        (args.out / "result.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
