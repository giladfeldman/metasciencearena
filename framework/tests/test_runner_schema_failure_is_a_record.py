"""Infrastructure failures at write time become errored records, never a dead run.

d-764186: a provider 404 whose finish_reason was None made response_meta fail the closed
run-record schema; RunRecordWriter raised and a 63-minute run died.
d-a602bc: a container-level failure before any request wrote an errored record with no
call_config_sha256, and the evidence contract raised RecordContractViolation, stopping a
costly run after one task (OVH r2, 2026-11-08).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from framework import preflight, run_env, runner
from framework.storage import RunRecordValidationError, check_record

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _env_store(monkeypatch, tmp_path):
    monkeypatch.setenv("SCIENCEARENA_RUN_ENV_DIR", str(tmp_path / "run_env"))
    global _ENV_SHA
    _ENV_SHA = run_env.store_env({"isolation": "test"})


_ENV_SHA = None


class _Adapter:
    def __init__(self, meta):
        self._meta = meta

    def last_response_meta(self):
        return self._meta


def test_a_none_in_response_meta_is_dropped_not_written():
    meta = runner._build_response_meta(
        _Adapter({"finish_reason": None, "served_model": "m", "server_n_ctx": None}),
        {"openai_model": "m"}, "public")
    assert "finish_reason" not in meta
    assert meta["served_model"] == "m"
    assert meta["server_n_ctx"] is None  # nullable in the schema: null is a probed "unknown"
    assert runner._build_response_meta(_Adapter({"finish_reason": None}), {}, "public") is None


def test_the_nullable_set_matches_the_schema():
    schema = json.loads((REPO / "framework/contract/schemas/run_record.schema.json").read_text(encoding="utf-8"))
    props = schema["properties"]["response_meta"]["properties"]
    nullable = {k for k, v in props.items() if isinstance(v.get("type"), list) and "null" in v["type"]}
    assert nullable == set(runner._NULLABLE_RESPONSE_META)


def _valid_record(visibility="public"):
    rec = {
        "run_id": "r", "arena_id": "a", "task_set_version": "v1", "task_id": "t", "player_id": "p",
        "player_version": "1", "resolved_tool_version": None, "player_type": "ai-model",
        "input_hash": "0" * 64, "output": {"x": 1}, "score": {"primary": 1.0, "breakdown": {}},
        "task_visibility": visibility, "timestamp_utc": "2026-11-16T00:00:00Z",
        "schema_version": runner.RECORD_SCHEMA_VERSION, "env_sha": _ENV_SHA, "call_config_sha256": None,
        "model_call": None, "preflight": None,
        "instrument": {"formula_id": "f", "scorer_sha256": "0" * 64, "scorer_code_sha256": "0" * 64},  # schema v15
        "player_identity": {"instrument": None, "inference_config": None, "inference_config_sha256": None},
    }
    return rec


def test_an_invalid_telemetry_block_becomes_an_errored_record():
    rec = _valid_record()
    rec["response_meta"] = {"finish_reason": None}
    try:
        check_record(rec)
        raise AssertionError("fixture should be invalid")
    except RunRecordValidationError as exc:
        fixed = runner._record_after_validation_failure(rec, exc)
    assert "response_meta" not in fixed
    assert fixed["score"]["breakdown"]["error"].startswith("RunRecordValidationError: invalid response_meta")
    assert fixed["score"]["primary"] == 0.0
    check_record(fixed)  # the replacement passes the writer's own check


def test_a_held_out_schema_failure_keeps_only_the_error_type():
    rec = _valid_record("held_out")
    rec["usage"] = {"prompt_tokens": "not-a-number"}
    try:
        check_record(rec)
        raise AssertionError("fixture should be invalid")
    except RunRecordValidationError as exc:
        fixed = runner._record_after_validation_failure(rec, exc)
    assert fixed["score"]["breakdown"]["error"] == "RunRecordValidationError"
    check_record(fixed)  # the replacement passes the writer's own check (a still-invalid record is a dead run)


@pytest.mark.parametrize("visibility", ["public", "held_out"])
def test_a_player_failure_is_not_relabelled_as_transport(visibility):
    """d-5769da: RunRecordValidationError counts as transport (unscoreable). A record whose
    player already failed must keep that failure, or a bad telemetry block would excuse it."""
    from framework.timeouts import is_transport_failure
    own = "output_schema_violation: 'verdict' is a required property"
    rec = _valid_record(visibility)
    rec["score"] = {"primary": 0.0, "breakdown": {"error": own}}
    rec["usage"] = {"prompt_tokens": "12"}
    try:
        check_record(rec)
        raise AssertionError("fixture should be invalid")
    except RunRecordValidationError as exc:
        fixed = runner._record_after_validation_failure(rec, exc)
    assert "usage" not in fixed
    assert fixed["score"]["breakdown"]["error"] == own
    assert not is_transport_failure(fixed["score"]["breakdown"]["error"])
    check_record(fixed)


def test_a_core_field_failure_still_raises():
    rec = _valid_record()
    rec["task_id"] = 5
    try:
        check_record(rec)
        raise AssertionError("fixture should be invalid")
    except RunRecordValidationError as exc:
        try:
            runner._record_after_validation_failure(rec, exc)
            raise AssertionError("a malformed core field must not be papered over")
        except RunRecordValidationError:
            pass


def test_a_failure_before_any_call_is_not_an_evidence_violation():
    entry = {"player_id": "p", "adapter_class": "OpenAIChatCompletionsAdapter"}
    rec = _valid_record()
    rec["score"] = {"primary": 0.0, "breakdown": {"error": "RuntimeError: RunnerContainerFailed: exit 125: "}}
    rec["output"] = {}
    assert preflight.record_problems(rec, entry) == []
    # a SCORED record without its call evidence is still a violation
    scored = _valid_record()
    assert preflight.record_problems(scored, entry) == ["no call_config_sha256"]
    # and an errored record that did make a call keeps every check
    called = dict(rec, usage={"prompt_tokens": 5})
    assert preflight.record_problems(called, entry) == ["no call_config_sha256"]
