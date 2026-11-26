"""An overwritten run file takes its raw sidecars with it (d-818c10, d-3e4b98).

The sidecar is named after the run file and opened for append, so before this the
replacement run's raw lines were appended to the file that held the replaced run's.
"""
from __future__ import annotations

import json

import pytest

from framework.publish import IN_PUBLIC_MIRROR

from framework import run_env
from framework.storage import RunRecordWriter
from pathlib import Path


@pytest.fixture
def run_file(tmp_path, monkeypatch):
    custody = tmp_path / "custody"
    monkeypatch.setenv("ARTICLE_REPOSITORY", str(custody))
    monkeypatch.setattr("framework.storage.check_record", lambda rec, validator: None)
    f = tmp_path / "arenas" / "arena-x" / "runs" / "v1" / "p__private__t.jsonl"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps({"run_id": "old"}) + "\n", encoding="utf-8")
    return f


def test_overwrite_moves_the_public_and_custody_sidecars_aside(run_file):
    pub = run_env.raw_sidecar_path(run_file, held_out=False, arena_id="arena-x")
    held = run_env.raw_sidecar_path(run_file, held_out=True, arena_id="arena-x")
    run_env.append_raw(pub, {"run_id": "old-pub"})
    run_env.append_raw(held, {"run_id": "old-held"})
    with RunRecordWriter(run_file, overwrite=True):
        pass
    assert not pub.exists() and not held.exists()
    [arch_run] = list((run_file.parent / "_archive").rglob("p__private__t.jsonl"))
    arch_pub = run_env.raw_sidecar_path(arch_run, held_out=False, arena_id="arena-x")
    assert [r["run_id"] for r in run_env.read_raw(arch_pub)] == ["old-pub"]
    [arch_held] = list((held.parent / "_archive").rglob("*.raw.jsonl.gz"))
    assert [r["run_id"] for r in run_env.read_raw(arch_held)] == ["old-held"]


def test_a_second_overwrite_the_same_day_never_clobbers_the_first(run_file):
    held = run_env.raw_sidecar_path(run_file, held_out=True, arena_id="arena-x")
    for i in range(2):
        run_env.append_raw(held, {"run_id": f"attempt-{i}"})
        run_file.write_text(json.dumps({"run_id": f"r{i}"}) + "\n", encoding="utf-8")
        with RunRecordWriter(run_file, overwrite=True):
            pass
    kept = sorted(r["run_id"] for f in (held.parent / "_archive").rglob("*.raw.jsonl.gz*")
                  for r in run_env.read_raw(f))
    assert kept == ["attempt-0", "attempt-1"]


def test_a_rescore_keeps_the_raw_sidecars_beside_the_rewritten_file(run_file):
    """A rescore re-grades the SAME answers, so their raw responses stay with the file.

    The 2026-11-17 debt-100 i4r rescore moved all 21 raw sidecars into _archive because
    the rescore went through the same overwrite path as a re-run."""
    pub = run_env.raw_sidecar_path(run_file, held_out=False, arena_id="arena-x")
    run_env.append_raw(pub, {"run_id": "answers"})
    with RunRecordWriter(run_file, overwrite=True, same_answers=True):
        pass
    assert [r["run_id"] for r in run_env.read_raw(pub)] == ["answers"]
    assert list((run_file.parent / "_archive").rglob("p__private__t.jsonl")), "old records still archived"


@pytest.mark.skipif(IN_PUBLIC_MIRROR and not (Path(__file__).resolve().parents[2] / "scripts" / "rescore_formula.py").is_file(),
                    reason="scripts/rescore_formula.py is not in the public mirror -- NOT verified here")
def test_rescore_formula_writes_with_same_answers():
    from pathlib import Path
    src = (Path(__file__).resolve().parents[2] / "scripts" / "rescore_formula.py").read_text(encoding="utf-8")
    assert "RunRecordWriter(f, overwrite=True, same_answers=True)" in src
