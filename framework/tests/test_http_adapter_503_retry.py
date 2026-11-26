"""HttpAdapter retries a 503 a bounded number of times, honouring Retry-After (d-4113a1).

ESCImate 0.7.15 answers a worker crash or a >300 s job with a code-less 503 and
`Retry-After: 15`. The adapter raised on the first one, so the service's transient failure
became an errored record. Other statuses are not retried.
"""
from __future__ import annotations

import pytest
import requests

from framework import player_adapter
from framework.player_adapter import HttpAdapter

ENDPOINT = "http://127.0.0.1:9422/api/v1/process-text"


class _Resp:
    def __init__(self, status, headers=None, body=None):
        self.status_code = status
        self.headers = headers or {}
        self._body = body or {"effectcheck_version": "0.7.15", "results": []}

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Server Error: x for url: {ENDPOINT}")


def _adapter():
    a = HttpAdapter(player_id="escimate-test", player_version="0.7.15", player_type="platform",
                    confidence_strategy="implicit-1.0", deterministic=True, endpoint=ENDPOINT)
    a._normalize = lambda data, text: {"ok": True}
    return a


def _play(monkeypatch, responses):
    calls, sleeps = [], []
    seq = iter(responses)
    monkeypatch.setattr(player_adapter.requests, "post", lambda *a, **k: calls.append(1) or next(seq))
    monkeypatch.setattr(player_adapter.time, "sleep", lambda s: sleeps.append(s))
    return calls, sleeps


def test_a_503_then_200_is_answered(monkeypatch):
    calls, sleeps = _play(monkeypatch, [_Resp(503, {"Retry-After": "15"}), _Resp(200)])
    assert _adapter().play_task({"input": {"text": "t"}}, timeout_s=5) == {"ok": True}
    assert len(calls) == 2 and sleeps == [15.0]


def test_503_retries_are_bounded_and_waits_capped(monkeypatch):
    calls, sleeps = _play(monkeypatch, [_Resp(503, {"Retry-After": "9999"})] * 10)
    with pytest.raises(requests.HTTPError, match="503"):
        _adapter().play_task({"input": {"text": "t"}}, timeout_s=5)
    assert len(calls) == player_adapter.HTTP_503_MAX_ATTEMPTS
    assert sleeps and max(sleeps) <= player_adapter.HTTP_503_MAX_WAIT_S


def test_other_statuses_are_not_retried(monkeypatch):
    calls, sleeps = _play(monkeypatch, [_Resp(500), _Resp(200)])
    with pytest.raises(requests.HTTPError, match="500"):
        _adapter().play_task({"input": {"text": "t"}}, timeout_s=5)
    assert len(calls) == 1 and sleeps == []
