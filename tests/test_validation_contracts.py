"""Offline checks for saved-response replay boundaries; no simulator or network."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("standalone_saved_replay", ROOT / "validation/replay_baseline.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)
replay.initialize_runtime()


@pytest.fixture(scope="module")
def baseline():
    return json.loads(replay.FIXTURE.read_text())


def fixture_transport(payload, *, step=4):
    normalized, timings = replay.normalize_planning_timing(payload)
    fixture = {"responses": [{"step": step, "payload_sha256": replay.digest(replay.image_hash_view(payload)),
        "payload_without_images_sha256": replay.digest(replay.without_images(payload)),
        "payload_timing_normalized_sha256": replay.digest(replay.image_hash_view(normalized)),
        "payload_without_images_timing_normalized_sha256": replay.digest(replay.without_images(normalized)),
        "timing_measurements": timings,
        "current_user": replay.image_hash_view(payload["input"][-1]),
        "response": {"status": "completed", "output": []}}]}
    transport = replay.SavedTransport(fixture)
    transport.current_step = step
    return transport


def sample_payload():
    return {"model": "gpt-6-astra", "reasoning": {"effort": "high"},
            "input": [{"role": "user", "content": [{"type": "input_text", "text": '{"step":4}'},
                {"type": "input_image", "image_url": "fixture-image"}]}]}


def test_extracted_prompt_schema_assets_and_action_contract(baseline):
    report = replay.contracts(baseline)
    assert report["passed"], report
    assert report["live_model_calls"] == report["simulator_actions"] == 0


def test_different_control_boundary_never_consumes_saved_response():
    payload = sample_payload()
    transport = fixture_transport(payload)
    transport.current_step = 5
    with pytest.raises(replay.ReplayMismatch, match="Model call moved"):
        transport("unused", payload, {}, 1)
    assert transport.calls == 0


@pytest.mark.parametrize("change", ("model", "effort", "text"))
def test_changed_policy_request_never_consumes_saved_response(change):
    payload = sample_payload()
    transport = fixture_transport(payload)
    changed = copy.deepcopy(payload)
    if change == "model":
        changed["model"] = "different-model"
    elif change == "effort":
        changed["reasoning"]["effort"] = "medium"
    else:
        changed["input"][0]["content"][0]["text"] = '{"step":5}'
    with pytest.raises(replay.ReplayMismatch, match="Generated request differs"):
        transport("unused", changed, {}, 1)
    assert transport.calls == 0


def test_render_differences_are_explicit_and_not_hidden_as_full_equality():
    payload = sample_payload()
    transport = fixture_transport(payload)
    changed = copy.deepcopy(payload)
    changed["input"][0]["content"][1]["image_url"] = "different-render"
    transport("unused", changed, {}, 1)
    assert transport.records[0]["payload_exact"] is False
    assert transport.records[0]["payload_excluding_images_exact"] is True
    with pytest.raises(replay.ReplayMismatch, match="Extra model response"):
        transport("unused", changed, {}, 1)


def test_fixture_has_no_historical_rgb_or_account_identifiers(baseline):
    text = replay.FIXTURE.read_text()
    assert "data:image/" not in text
    for response in baseline["responses"]:
        assert set(response["response"]) == {"id", "status", "model", "reasoning", "output", "usage"}
        for item in response["response"]["output"]:
            if item.get("encrypted_content") is not None:
                assert item["encrypted_content"].startswith("sha256:")
                assert len(item["encrypted_content"]) == 71
    assert len(baseline["steps"]) == 549
    assert len(baseline["responses"]) == 13
    assert [row["step"] for row in baseline["steps"]] == list(range(549))
    assert baseline["steps"][-1]["libero_success"] is True


def test_conflicting_transit_environment_is_rejected(monkeypatch):
    monkeypatch.setenv("GPT_FIELD_USER_CHECK_TRANSIT_ACTION_M", "0.50")
    with pytest.raises(replay.ReplayMismatch, match="Conflicting transit"):
        replay.initialize_runtime()


def timed_payload(timer=0.001, *, extra=None):
    payload = sample_payload()
    data = {"step": 4, "context": {"last_feedback": {"evidence": {
        "segments": [{"routing": {"planning_s": timer, "distance_m": 0.1}}]}}}}
    if extra:
        data.update(extra)
    payload["input"][0]["content"][0]["text"] = json.dumps(data, separators=(",", ":"))
    return payload


def test_only_enumerated_timer_is_excluded_and_original_values_are_retained():
    original = timed_payload()
    changed = timed_payload(0.002)
    before = copy.deepcopy(changed)
    transport = fixture_transport(original)
    transport("unused", changed, {}, 1)
    result = transport.records[0]
    assert changed == before
    assert result["payload_exact"] is False
    assert result["payload_except_measured_planning_time_exact"] is True
    assert result["planning_time_measurements"]["baseline"][0]["value"] == 0.001
    assert result["planning_time_measurements"]["generated"][0]["value"] == 0.002


@pytest.mark.parametrize("change", ("unknown_timer", "distance", "text_format", "missing_timer", "step"))
def test_timer_exclusion_does_not_hide_other_changes(change):
    payload = timed_payload()
    transport = fixture_transport(payload)
    data = json.loads(payload["input"][0]["content"][0]["text"])
    if change == "unknown_timer":
        data["planning_s"] = 2.0
    elif change == "distance":
        data["context"]["last_feedback"]["evidence"]["segments"][0]["routing"]["distance_m"] = 0.2
    elif change == "missing_timer":
        del data["context"]["last_feedback"]["evidence"]["segments"][0]["routing"]["planning_s"]
    elif change == "step":
        data["step"] = 5
    payload["input"][0]["content"][0]["text"] = json.dumps(data, separators=(",", ":") if change != "text_format" else None)
    with pytest.raises(replay.ReplayMismatch):
        transport("unused", payload, {}, 1)
    assert transport.calls == 0


@pytest.mark.parametrize("result_path", (("last_feedback",), ("execution", "last_result")))
@pytest.mark.parametrize("collection", ("segments", "segment_trace"))
def test_every_allowed_timer_path_including_persistent_history(result_path, collection):
    def make(timer):
        payload = sample_payload()
        value = {"evidence": {collection: [{"routing": {"planning_s": timer, "status": "planned"}}]}}
        for key in reversed(result_path):
            value = {key: value}
        data = {"step": 3, "context": value}
        previous = {"role": "user", "content": [{"type": "input_text", "text": json.dumps(data, separators=(",", ":"))}]}
        payload["input"].insert(0, previous)
        return payload
    transport = fixture_transport(make(0.001))
    actual = make(0.005)
    unchanged = copy.deepcopy(actual)
    transport("unused", actual, {}, 1)
    assert actual == unchanged
    assert transport.records[0]["payload_except_measured_planning_time_exact"] is True
