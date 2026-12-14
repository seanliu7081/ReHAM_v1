"""Synthetic timing records only. No credentials, transport or simulation are used."""
from types import SimpleNamespace

import pytest

from reham.offline import trial
from reham.offline.paired import _hash, compare, cost


def call(seconds, actions=1, **kwargs):
    return dict(request_latency_s=seconds, valid_actions=actions, input_tokens=10, output_tokens=3, **kwargs)


def test_cost_accumulates_fractional_wait_and_marks_missing_usage():
    repair = [call(.026, 0), call(.026, repair=True)]
    paused = cost(repair, .05, 0., window_s=.04)
    moving = cost(repair, .05, 1., window_s=.04)
    assert paused["ticks"] == 0 and not paused["missed_window"]
    assert moving["ticks"] == 1 and moving["missed_window"]
    assert moving["input_tokens"] == 20 and moving["reasoning_tokens"] is None
    assert moving["first_valid_queue_s"] == .052 and moving["repairs"] == 1
    assert cost([call(.1, 0)], .05, 1.)["first_valid_queue_s"] is None
    assert cost([call(.2)], 1/15, 1.)["ticks"] == 3
    for dt in (-1., float("nan"), float("inf")):
        with pytest.raises(ValueError):
            cost([call(dt)], .05, 1.)


def test_pair_rejects_clock_or_content_mismatch():
    sample = dict(model="test", effort="high", tier="default", dt_s=.05, rate=1.,
                  observation_sha256="abc", baseline_request_sha256="b", current_request_sha256="c")
    pair = dict(sample, baseline=[call(.1, request_sha256="b")], current=[call(1.1, request_sha256="c")])
    assert compare(pair, sample)["extra_ticks"] == 20
    for key in ("model", "effort", "tier", "observation_sha256", "baseline_request_sha256"):
        with pytest.raises(ValueError):
            compare(pair, {**sample, key: "different"})


@pytest.mark.parametrize("auth", ["subscription", "api_key"])
def test_trial_has_no_retries_no_credential_fallback_and_replays_exactly_six(monkeypatch, tmp_path, auth):
    seen = []

    class LocalClient:
        auth_mode = "chatgpt_oauth" if auth == "subscription" else "api_key"

        def __init__(self, log_dir, **kwargs):
            if auth == "subscription":
                assert kwargs["store_dir"] is not None and "api_key" not in kwargs
            else:
                assert kwargs["api_key"] == "local-test" and "store_dir" not in kwargs
            assert kwargs["retries"] == 0 and kwargs["max_calls"] == 6

        def call(self, capture):
            seen.append(capture)
            return {}, dict(effective_service_tier="default", attempts=1, request_latency_s=.1)

    monkeypatch.setattr(trial, "AstraClient", LocalClient)
    monkeypatch.setenv("OPENAI_API_KEY", "local-test")
    monkeypatch.setattr(trial, "subscription_ready", lambda: True)
    monkeypatch.setattr(trial, "validate", lambda *args: ("execute", 1))
    args = SimpleNamespace(out=tmp_path / "new", baseline=None, auth=auth)
    samples, requests = {}, {}
    for name, side in trial.ORDER:
        record = {"capture": [name, side]}
        requests.setdefault(name, {})[side] = record
        sample = samples.setdefault(name, dict(model="test", effort="high", tier="default",
                                                dt_s=.05, rate=1., observation_sha256=name))
        sample[side + "_request_sha256"] = _hash(record)
    result = trial.measure(samples, requests, args)
    assert [tuple(x) for x in seen] == list(trial.ORDER) and result["moving"]["extra_ticks"] == 0
    with pytest.raises(FileExistsError):
        trial.measure(samples, requests, args)
    assert len(seen) == 6


@pytest.mark.parametrize("auth", ["subscription", "api_key"])
def test_unavailable_credential_stops_before_transport(monkeypatch, tmp_path, auth):
    monkeypatch.setattr(trial, "subscription_ready", lambda: auth == "api_key")
    monkeypatch.setenv("OPENAI_API_KEY", "local-test" if auth == "subscription" else "")
    args = SimpleNamespace(out=tmp_path / "new", baseline=None, auth=auth)
    with pytest.raises(RuntimeError, match="no active"):
        trial.measure({}, {}, args)
    assert not args.out.exists()
