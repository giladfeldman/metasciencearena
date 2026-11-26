"""A failed call with no provider body keeps its cause in the raw sidecar (d-f978b1).

A held-out record keeps only the error TYPE (holdout.sanitize_error). Adapters that
get an HTTP error body keep it as their raw response; a call that fails with NO body
(connection reset, timeout, tool crash) left nothing, so its cause was unrecoverable.
"""
from __future__ import annotations

from framework import run_env
from framework.player_adapter import StubFailAdapter
from framework.runner import run_tournament
from framework.storage import read_records


def _fail(self, envelope, *, timeout_s):
    raise ConnectionResetError("[WinError 10054] An existing connection was forcibly closed")


def test_a_held_out_failure_keeps_the_exception_in_custody(tmp_path, monkeypatch,
                                                          fake_arena_dir, fake_registry_path):
    monkeypatch.setenv("ARTICLE_REPOSITORY", str(tmp_path / "custody"))
    monkeypatch.setattr(StubFailAdapter, "play_task", _fail)
    out = tmp_path / "runs.jsonl"
    run_tournament(arena_dir=fake_arena_dir, task_set_version="v1",
                   registry_path=fake_registry_path, player_ids=["stub-fail"],
                   output_path=out, trials=1)
    recs = read_records(out)
    assert recs and all(r["task_visibility"] == "held_out" for r in recs)
    assert all(r["score"]["breakdown"]["error"] == "ConnectionResetError" for r in recs)
    side = run_env.raw_sidecar_path(out, held_out=True, arena_id=recs[0]["arena_id"])
    kept = {ln["run_id"]: ln["raw_response"] for ln in run_env.read_raw(side)}
    assert set(kept) == {r["run_id"] for r in recs}
    assert all(v["exception_type"] == "ConnectionResetError" and "10054" in v["exception"]
               for v in kept.values())
