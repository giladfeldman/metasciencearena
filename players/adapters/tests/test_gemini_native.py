"""The native Gemini adapter keeps a failed call's body as its raw response (pretest 2026-11-06:
three held-out Gemini failures left no raw record, so their cause could not be read)."""
from __future__ import annotations

import pytest

from players.adapters.gemini_native import GeminiGenerateContentAdapter

BASE = dict(player_id="g-test", player_version="gemini-2.5-flash", player_type="ai-model",
            confidence_strategy="implicit-1.0", deterministic=False)


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    p = tmp_path / "prompt.md"
    p.write_text("Return JSON.\n{{INPUT_TEXT}}", encoding="utf-8")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    return GeminiGenerateContentAdapter(**BASE, gemini_model="gemini-2.5-flash",
                                        prompt_template_path=str(p), prompt_format="replace",
                                        gemini_max_backoff_s=0)


class _Resp:
    def __init__(self, status, text):
        self.status_code, self.text = status, text

    def json(self):
        raise ValueError


def test_a_failed_call_keeps_its_error_body_as_the_raw_response(adapter, monkeypatch):
    body = '{"error": {"code": 429, "message": "Quota exceeded for metric generate_content_free_tier_requests, limit: 20 per day"}}'
    monkeypatch.setattr("players.adapters.gemini_native.requests.post", lambda *a, **k: _Resp(429, body))
    with pytest.raises(RuntimeError):
        adapter.play_task({"input": {"text": "TASK"}}, timeout_s=5)
    raw = adapter.last_raw_response()
    assert raw["http_status"] == 429 and "per day" in raw["error_body"] and raw["attempts"] >= 1


def test_the_next_task_does_not_inherit_a_previous_failure(adapter, monkeypatch):
    monkeypatch.setattr("players.adapters.gemini_native.requests.post", lambda *a, **k: _Resp(500, "boom"))
    with pytest.raises(RuntimeError):
        adapter.play_task({"input": {"text": "TASK"}}, timeout_s=5)
    monkeypatch.setattr("players.adapters.gemini_native.requests.post",
                        lambda *a, **k: (_ for _ in ()).throw(ConnectionError("down")))
    with pytest.raises(ConnectionError):
        adapter.play_task({"input": {"text": "TASK2"}}, timeout_s=5)
    assert adapter.last_raw_response() is None
