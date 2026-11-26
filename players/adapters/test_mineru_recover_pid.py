"""d-ce8f5b: MinerU recovery kills the endpoint file's PID only when that process is MinerU.

A stale doclib.endpoint.json can name a PID that Windows has since given to another
process; the recovery must leave that process alone.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time

import pytest

import players.adapters.mineru_flash as mf


def _sleeper(marker: str) -> subprocess.Popen:
    p = subprocess.Popen([sys.executable, "-c", "import time, sys; time.sleep(60)", marker],
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    time.sleep(0.5)
    return p


def _recover_with_endpoint(tmp_path, monkeypatch, pid: int) -> None:
    (tmp_path / "doclib.endpoint.json").write_text(json.dumps({"pid": pid}), encoding="utf-8")
    monkeypatch.setattr(mf, "mineru_env", lambda: {"MINERU_HOME": str(tmp_path)})
    mf._MineruBase._recover(b"%PDF-1.4 test")


def test_recover_spares_an_unrelated_process_holding_the_pid(tmp_path, monkeypatch):
    p = _sleeper("unrelated-process")
    try:
        _recover_with_endpoint(tmp_path, monkeypatch, p.pid)
        time.sleep(1.0)
        assert p.poll() is None, "recovery killed a process that is not the MinerU server"
    finally:
        p.kill()


def test_recover_kills_the_mineru_server(tmp_path, monkeypatch):
    p = _sleeper("mineru.doclib.app")  # the real server is `python -m mineru.doclib.app`
    try:
        _recover_with_endpoint(tmp_path, monkeypatch, p.pid)
        p.wait(timeout=15)
        assert p.poll() is not None
    finally:
        if p.poll() is None:
            p.kill()


def test_dead_pid_is_not_mineru():
    p = _sleeper("mineru-gone")
    p.kill()
    p.wait()
    assert mf._is_mineru_process(p.pid) is False


def test_recover_spares_a_process_that_merely_mentions_mineru(tmp_path, monkeypatch):
    """A runner or a venv path containing "mineru" is not the server (consult 2026-11-18)."""
    p = _sleeper("--player mineru_text")
    try:
        _recover_with_endpoint(tmp_path, monkeypatch, p.pid)
        time.sleep(1.0)
        assert p.poll() is None, "recovery killed a process that only mentions mineru"
    finally:
        p.kill()


def test_command_line_lookup_timeout_is_not_mineru(monkeypatch):
    """A hung lookup counts as 'not MinerU' (nothing killed), never an unhandled crash."""
    def _hang(*a, **k):
        raise subprocess.TimeoutExpired(cmd="powershell", timeout=30)
    monkeypatch.setattr(mf.os if hasattr(mf, "os") else __import__("os"), "name", "nt", raising=False)
    monkeypatch.setattr(subprocess, "run", _hang)
    assert mf._process_command_line(12345) is None
