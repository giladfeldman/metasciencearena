"""provenance.request_* fields are read off the request SENT, not the registry entry (d-061d01, d-f91519).

MECHANISM. ``provenance.request_temperature`` was copied from ``entry["openai_temperature"]``
(or ``gemini_temperature``) and ``request_timeout_s`` from the runner's clock. A temperature set in
``openai_extra_body`` was sent (0.0) while the record said null; a registry temperature the adapter
did not send would be recorded as sent; and PowerReviewFreeAdapter's 55 s transport cap was recorded
as the runner's 862 s.

MEMBERS (one test each): request_temperature for OpenAI-shaped, Gemini and Anthropic bodies;
request_temperature for a player that sends no body (null, never the registry value);
request_timeout_s for an adapter that applies its own cap; request_max_tokens was already read off
the adapter (test_request_max_tokens_provenance.py). provenance.seed is the TASK-GENERATION seed;
the request's sampling seed lives in call_config.seed (schema description says so now).
"""
from __future__ import annotations

import json

from framework.tests.test_request_max_tokens_provenance import (  # noqa: F401 (fixture)
    _openai_entry, _run, fake_provider, in_process_runner)


def request_provenance(*a, **k):
    from framework.runner import request_provenance as f
    return f(*a, **k)


class _Adapter:
    def __init__(self, cap=None):
        self._cap = cap

    def last_request_timeout_s(self):
        return self._cap


def test_temperature_in_extra_body_is_recorded_from_the_request(tmp_path, fake_provider):
    entry = _openai_entry("probe-temp-grim", {"temperature": 0.0})
    recs = _run(tmp_path, [entry], ["probe-temp-grim"])
    assert [b.get("temperature") for b in fake_provider] == [0.0]       # control: it was sent
    assert recs[0]["provenance"]["request_temperature"] == 0.0


def test_registry_temperature_not_sent_is_not_recorded():
    entry = {"adapter_class": "OpenAIChatCompletionsAdapter", "openai_temperature": 0.7}
    out = request_provenance(entry, {"model": "m", "messages_sha256": "x"}, _Adapter(), 120)
    assert out["request_temperature"] is None


def test_gemini_temperature_read_from_generation_config():
    entry = {"adapter_class": "GeminiGenerateContentAdapter", "gemini_temperature": 0.9}
    body = {"api": "gemini-generate-content", "model": "g", "generationConfig": {"temperature": 0.2}}
    assert request_provenance(entry, body, _Adapter(), 120)["request_temperature"] == 0.2


def test_anthropic_temperature_read_from_body():
    entry = {"adapter_class": "AnthropicApiAdapter"}
    body = {"api": "anthropic-messages", "model": "c", "temperature": 1, "max_tokens": 10}
    assert request_provenance(entry, body, _Adapter(), 120)["request_temperature"] == 1


def test_no_request_body_records_null_temperature():
    entry = {"adapter_class": "SubprocessCliAdapter", "openai_temperature": 0.3}
    assert request_provenance(entry, None, _Adapter(), 120)["request_temperature"] is None


def test_adapter_transport_cap_is_the_recorded_timeout():
    entry = {"adapter_class": "PowerReviewFreeAdapter"}
    assert request_provenance(entry, None, _Adapter(cap=55), 862)["request_timeout_s"] == 55
    assert request_provenance(entry, None, _Adapter(cap=None), 862)["request_timeout_s"] == 862


def test_power_review_free_reports_its_transport_cap(monkeypatch):
    from players.adapters import power_review_free as prf
    a = prf.PowerReviewFreeAdapter.__new__(prf.PowerReviewFreeAdapter)
    a._last_request_timeout_s = None
    monkeypatch.setattr(prf, "bounded_post", lambda *a_, **k: (_ for _ in ()).throw(RuntimeError("stop")))
    monkeypatch.setattr(prf, "review_task", lambda arena_id: {"x": 1})
    a._url, a._key, a.openai_model, a.openai_extra_body = "u", "k", "m", {}
    a.openai_api_key_env = "OTHER_KEY"
    import sys, types
    fake = types.ModuleType("powerbench.review.assistant")
    fake.assistant_prompt = lambda task, text, confirmed: {"system": "s", "prompt": "p", "prompt_version": "v",
                                                          "contract_sha256": "c"}
    fake.validate_assistance = lambda *a_, **k: None
    for name in ("powerbench", "powerbench.review"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "powerbench.review.assistant", fake)
    try:
        a.play_task({"arena_id": "a", "input": {"text": "t"}}, timeout_s=862)
    except RuntimeError:
        pass
    assert a.last_request_timeout_s() == 55
