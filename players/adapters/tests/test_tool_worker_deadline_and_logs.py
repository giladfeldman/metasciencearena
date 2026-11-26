"""Tool-worker per-task ceiling and stderr-log hygiene (d-2d727b, d-584525).

A fake worker (a few lines of Python run by this interpreter) stands in for a
Docling/Marker/MinerU venv, so no extractor is loaded.
"""
from __future__ import annotations

import sys
import time

import pytest

from players.adapters import _tool_worker as tw

FAKE = r'''
import json, sys, time, pathlib
mode = sys.argv[0]
here = pathlib.Path(__file__).parent
marker = here / "started_once"
if marker.exists() and (here / "slow_restart").exists():
    time.sleep(60)              # a restart whose model load is slow
marker.write_text("1")
print(json.dumps({"ready": True, "versions": {"fake": "1"}}), flush=True)
for line in sys.stdin:
    req = json.loads(line)
    if req.get("do") == "hang":
        time.sleep(600)
    if req.get("do") == "crash":
        sys.stderr.write("boom from the worker\n"); sys.stderr.flush()
        sys.exit(3)
    print(json.dumps({"ok": True, "result": {"echo": req.get("task_id")}}), flush=True)
'''


@pytest.fixture
def worker(tmp_path, monkeypatch):
    tool = "faketool"
    (tmp_path / tool).mkdir()
    (tmp_path / tool / "worker.py").write_text(FAKE, encoding="utf-8")
    monkeypatch.setattr(tw, "TOOL_ENVS", tmp_path)
    monkeypatch.setattr(tw, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setenv(f"SCIENCEARENA_TOOL_ENV_{tool.upper()}", sys.executable)
    w = tw.ToolWorker(tool, start_timeout_s=120)
    yield w, tmp_path / tool
    w.stop()


def test_a_hung_task_times_out_at_the_ceiling_and_its_log_is_removed(worker):
    w, _ = worker
    assert w.call({"task_id": "a"}, 30) == {"echo": "a"}
    log = w._log_path
    assert log is not None and log.exists()
    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        w.call({"task_id": "b", "do": "hang"}, 2)
    assert time.monotonic() - t0 < 20
    assert not log.exists() and w._log_fh is None


def test_a_crash_keeps_its_stderr_tail_and_then_deletes_the_log(worker):
    w, _ = worker
    w.call({"task_id": "a"}, 30)
    log = w._log_path
    with pytest.raises(tw.ToolWorkerCrashed, match="boom from the worker"):
        w.call({"task_id": "b", "do": "crash"}, 30)
    assert not log.exists() and w._log_fh is None


def test_a_restart_spends_the_task_deadline_not_its_own_start_up_budget(worker):
    w, d = worker
    w.call({"task_id": "a"}, 30)
    with pytest.raises(tw.ToolWorkerCrashed):
        w.call({"task_id": "b", "do": "crash"}, 30)
    (d / "slow_restart").write_text("1")
    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        w.call({"task_id": "c"}, 3)   # the restart alone would take 60 s
    assert time.monotonic() - t0 < 25
    assert w.restarts == 1
