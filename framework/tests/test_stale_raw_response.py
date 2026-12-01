"""A failed call must never carry the PREVIOUS task's raw response (Sol, consult 2026-10-19).

`ContainerizedAdapter.play_task` assigned `self._res` only when `run_in_container`
returned. When it RAISED (the docker clock, an unreadable result file), `_res` still
held the previous task's result, so `last_raw_response()` handed the runner the
previous task's answer, and the runner stored it under the NEW record's run_id.

That matters twice. The arena analysis and `retry-failed` both read "a raw is stored
for this run_id" as "the model answered" (cli._record_was_answered,
citation-claim-fidelity-v1/tools/analyze_run.py), and answer-preserving retry became
the default (d-24a295): a timed-out task would have been settled as answered and
never retried. Fixed at both ends: the adapter clears its telemetry before each call,
and a transport failure never counts as answered whatever raw sits beside it.
"""
from __future__ import annotations

import pytest

from framework import cli, container


def test_a_raising_container_call_exposes_no_previous_telemetry(monkeypatch):
    calls = iter([{"output": {"a": 1}, "raw_response": {"task": "first"}, "usage": {"x": 1}},
                  TimeoutError("docker run timed out")])

    def fake(entry, envelope, timeout_s, runner, host, state=None):
        nxt = next(calls)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    monkeypatch.setattr(container, "run_in_container", fake)
    monkeypatch.setattr(container, "provider_host", lambda entry: "example.invalid")
    monkeypatch.setattr(container, "probe_egress", lambda host, runner: None)
    ad = container.ContainerizedAdapter({"player_id": "p"}, {"image": "x"})
    ad.play_task({"task_id": "t1"}, timeout_s=1)
    assert ad.last_raw_response() == {"task": "first"}  # control
    with pytest.raises(TimeoutError):
        ad.play_task({"task_id": "t2"}, timeout_s=1)
    assert ad.last_raw_response() is None
    assert ad.last_usage() is None


@pytest.mark.parametrize("error", [
    "TimeoutExpired: Command '['docker', 'run']' timed out after 420 seconds",
    "TransportError",
    "RuntimeError: p: OpenAI-compatible endpoint returned HTTP 429: quota",
    # A CONTAINED player (framework/container.py) adds one `RuntimeError: ` and keeps the
    # 429 body as its raw: retry-failed settled all 37 idv1 Groq 429s as "answered"
    # (2026-11-17) until timeouts.CONTAINER_WRAP_PATTERN unwrapped it.
    "RuntimeError: RuntimeError: p: OpenAI-compatible endpoint returned HTTP 429: quota",
    "RuntimeError: ProxyError: HTTPSConnectionPool(host='api.cohere.ai', port=443): Max retries",
])
def test_a_transport_failure_is_never_an_answer_even_with_a_raw(error):
    rec = {"run_id": "r1", "score": {"primary": 0.0, "breakdown": {"error": error}}}
    assert not cli._record_was_answered(rec, {"r1"})


def test_a_model_failure_with_its_raw_is_still_an_answer():
    rec = {"run_id": "r1", "score": {"primary": 0.0, "breakdown": {"error": "RuntimeError"}}}
    assert cli._record_was_answered(rec, {"r1"})  # control: the 2026-10-15 rule stands


# Opus session, 2026-11-16: since 36bc3505 the free power-review adapter and the
# OpenAI-compatible adapter store an error body as the raw of a refused call
# ({"http_status": 429, "error_body": ...}). `_raw_run_ids` counted it as an
# answer, so retry-failed reported "all 43 tasks OK" with three HTTP 429 records
# in the file (A+ no-think, power-review code v4).
@pytest.mark.parametrize("raw,answered", [
    ({"http_status": 429, "error_body": "", "attempts": 1}, False),
    ({"http_status": 503, "error_body": "busy"}, False),
    ({"choices": [{"message": {"content": "{}"}}]}, True),
    ({"non_json_text": "x"}, True),
])
def test_an_error_body_raw_is_not_an_answer(monkeypatch, tmp_path, raw, answered):
    from framework import run_env
    side = tmp_path / "side.raw.jsonl.gz"
    side.write_bytes(b"")
    monkeypatch.setattr(cli, "_raw_sidecars", lambda run_file: [side])
    monkeypatch.setattr(run_env, "read_raw", lambda p: [{"run_id": "r1", "raw_response": raw}])
    assert run_env.is_error_body(raw) is not answered
    assert (("r1" in cli._raw_run_ids(tmp_path / "run.jsonl")) is answered)


def test_the_power_review_adapter_refusal_reads_as_transport():
    from framework.timeouts import is_transport_error
    # The wording the adapter raises, prefixed with the exception type as the runner records it.
    import inspect
    import players.adapters.power_review_free as module
    src = inspect.getsource(module)
    assert "endpoint returned HTTP {response.status_code}" in src
    err = ("RuntimeError: cohere-command-a-plus-nothink-power-review: provider request failed; "
           "endpoint returned HTTP 429 (response body redacted)")
    assert is_transport_error(err)
    assert not is_transport_error(err.replace("429", "400"))  # control: a 4xx is the request's fault
