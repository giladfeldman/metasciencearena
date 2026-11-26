"""Version probes survive a loaded machine (d-c2b5bb).

grobid_version() made one 3 s request; under heavy CPU load it returned None and 2 of 216
GROBID 0.9.1 records (2026-10-07) published an empty resolved_tool_version.
"""
from __future__ import annotations

import requests

from players.adapters import _tool_version


class _R:
    def __init__(self, status, text):
        self.status_code, self.text = status, text


def test_grobid_version_retries_a_timeout_then_reads_the_version(monkeypatch):
    seen = []

    def fake_get(url, timeout=None, **kw):
        seen.append(timeout)
        if len(seen) == 1:
            raise requests.ReadTimeout("slow")
        return _R(200, '{"version":"0.9.1","revision":"0.9.1"}')

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr("time.sleep", lambda s: None)
    assert _tool_version.grobid_version("http://localhost:8070") == "grobid-0.9.1"
    assert len(seen) == 2 and min(seen) >= 10


def test_grobid_version_is_none_after_bounded_failures(monkeypatch):
    calls = []
    monkeypatch.setattr(requests, "get", lambda *a, **k: calls.append(1) or (_ for _ in ()).throw(
        requests.ConnectionError("down")))
    monkeypatch.setattr("time.sleep", lambda s: None)
    assert _tool_version.grobid_version("http://localhost:8070") is None
    assert len(calls) == _tool_version.PROBE_ATTEMPTS
