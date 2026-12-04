"""The mirrored suite can run in shards and a later gate reuses their passes (d-72f88f).

On 2026-11-26 the publish gate's mirrored suite (~3,400 tests, ~37 minutes idle)
reached the shared queue's 60-minute limit on a loaded machine and was stopped,
and the sync ran that suite twice (dry run, then --push). The builder now runs
shard K of N on request and leaves a pass record keyed by the digest of the
bytes the mirror would publish; `--verify-tests` reuses a COMPLETE, agreeing set
of records for the same digest and otherwise runs the suite itself.

What must never happen: a partial set, records from another digest, or shards
cut from different test-file lists reading as a pass.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_SUBJECT = REPO_ROOT / "scripts" / "build_public_mirror.py"

# `scripts/` is not in the public manifest; see test_mirror_sync_tree.py.
pytestmark = pytest.mark.skipif(
    not _SUBJECT.is_file(),
    reason="scripts/build_public_mirror.py is not part of the public package",
)

if _SUBJECT.is_file():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import build_public_mirror as bpm  # noqa: E402


FILES = [f"framework/tests/test_{c}.py" for c in "abcdefg"]


def test_shards_are_disjoint_and_cover_every_file():
    shards = [bpm.shard_files(FILES, k, 3) for k in (1, 2, 3)]
    flat = [f for s in shards for f in s]
    assert sorted(flat) == sorted(FILES)
    assert len(flat) == len(set(flat))
    assert all(shards)


def test_more_shards_than_files_or_a_bad_k_refuses():
    with pytest.raises(ValueError):
        bpm.shard_files(FILES[:2], 1, 3)
    with pytest.raises(ValueError):
        bpm.shard_files(FILES, 4, 3)


def _record(tmp_path, digest, k, n, fhash="F"):
    bpm.write_pass_record(tmp_path, digest, k, n, fhash, f"{k} passed")


def test_a_complete_agreeing_set_is_a_pass(tmp_path):
    for k in (1, 2, 3):
        _record(tmp_path, "D", k, 3)
    recs = bpm.complete_pass_records(tmp_path, "D")
    assert [r["shard"] for r in recs] == [1, 2, 3]


def test_a_partial_set_is_not_a_pass(tmp_path):
    _record(tmp_path, "D", 1, 3)
    _record(tmp_path, "D", 3, 3)
    assert bpm.complete_pass_records(tmp_path, "D") is None


def test_shards_from_different_test_file_lists_are_not_a_pass(tmp_path):
    _record(tmp_path, "D", 1, 2, fhash="F1")
    _record(tmp_path, "D", 2, 2, fhash="F2")
    assert bpm.complete_pass_records(tmp_path, "D") is None


def test_records_for_another_digest_do_not_count(tmp_path):
    _record(tmp_path, "OTHER", 1, 1)
    assert bpm.complete_pass_records(tmp_path, "D") is None
    # A record file renamed to this digest, but whose body names another, does not count either.
    (tmp_path / "D.1.1.json").write_text(
        (tmp_path / "OTHER.1.1.json").read_text(encoding="utf-8"), encoding="utf-8")
    assert bpm.complete_pass_records(tmp_path, "D") is None


def test_a_corrupt_record_is_ignored_not_a_crash(tmp_path):
    (tmp_path / "D.1.1.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "D.2.2.json").write_text(json.dumps({"digest": "D"}), encoding="utf-8")
    assert bpm.complete_pass_records(tmp_path, "D") is None


def test_the_digest_moves_when_a_published_byte_moves(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    files = [Path("a.py")]
    d1 = bpm.mirror_digest(files, tmp_path)
    assert bpm.mirror_digest(files, tmp_path) == d1
    (tmp_path / "a.py").write_text("x = 2\n", encoding="utf-8")
    assert bpm.mirror_digest(files, tmp_path) != d1


# --- the gate itself: reuse a complete set, otherwise run the suite -------------------

@pytest.fixture
def gate(monkeypatch, tmp_path):
    """main() with the slow parts replaced: a one-file manifest, a clean leak scan."""
    monkeypatch.setattr(bpm.publish, "classify_arenas", lambda _d: [])
    monkeypatch.setattr(bpm.publish, "public_manifest", lambda _r: [Path("README.md")])
    monkeypatch.setattr(bpm.publish, "scan_for_leaks", lambda *_a, **_k: [])
    # the public-repo-guard step (d-31ddb2) has its own tests; here it would scan the real README
    # and stage it through _write_mirror, which some tests below replace with a recorder
    monkeypatch.setattr(bpm, "guard_manifest", lambda *_a, **_k: ("PASS", "guard stubbed in the gate fixture"))
    monkeypatch.setattr(bpm, "uncommitted_manifest_paths", lambda *_a: [])
    monkeypatch.setattr(bpm, "mirror_digest", lambda _f, *_a: "DIG")
    monkeypatch.setattr(bpm, "PASS_DIR", tmp_path)
    monkeypatch.setattr(bpm, "current_files_hash", lambda _f: "F")
    calls = []

    def fake_suite(files, k, n, pass_dir, digest, rc=0):
        calls.append((k, n, digest))
        return rc

    monkeypatch.setattr(bpm, "run_mirrored_suite", fake_suite)

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["build_public_mirror.py", *argv])
        return bpm.main()

    return run, calls, tmp_path


def test_gate_reuses_a_complete_set_and_says_reused(gate, capsys):
    run, calls, pass_dir = gate
    for k in (1, 2):
        _record(pass_dir, "DIG", k, 2)
    assert run("--check", "--verify-tests") == 0
    assert calls == []
    assert "REUSED 2 pass record(s)" in capsys.readouterr().out


def test_gate_without_a_complete_set_runs_the_whole_suite(gate):
    run, calls, pass_dir = gate
    _record(pass_dir, "DIG", 1, 2)                       # partial: must not be reused
    assert run("--check", "--verify-tests") == 0
    assert calls == [(1, 1, "DIG")]


def test_gate_fails_when_the_suite_it_runs_fails(gate, monkeypatch):
    run, _calls, _ = gate
    monkeypatch.setattr(bpm, "run_mirrored_suite", lambda *a, **k: 1)
    assert run("--check", "--verify-tests") == 1


def test_shard_mode_runs_only_that_shard(gate):
    run, calls, _ = gate
    assert run("--shard", "2/3") == 0
    assert calls == [(2, 3, "DIG")]


def test_shard_mode_refuses_to_combine_with_the_gate(gate):
    run, _calls, _ = gate
    with pytest.raises(SystemExit):
        run("--shard", "1/2", "--check")


# --- review 2026-11-27: what the digest covers, and what a record may claim -----------

def _one_file(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    return [Path("a.py")]


def test_the_digest_moves_with_the_interpreter_and_the_packages(tmp_path, monkeypatch):
    files = _one_file(tmp_path)
    d1 = bpm.mirror_digest(files, tmp_path, environ={})
    monkeypatch.setattr(sys, "version", sys.version + " (other build)")
    d2 = bpm.mirror_digest(files, tmp_path, environ={})
    assert d2 != d1
    from importlib import metadata

    class _Dist:
        metadata = {"Name": "numpy"}
        version = "0.0.1"

    monkeypatch.setattr(metadata, "distributions", lambda: [_Dist()])
    assert bpm.mirror_digest(files, tmp_path, environ={}) != d2


def test_the_digest_moves_with_test_relevant_env_and_tools_only(tmp_path, monkeypatch):
    files = _one_file(tmp_path)
    base = bpm.mirror_digest(files, tmp_path, environ={})
    assert bpm.mirror_digest(files, tmp_path, environ={"REGCHECK_SHIM_CODEX_MODEL": "m"}) != base
    assert bpm.mirror_digest(files, tmp_path, environ={"ARTICLE_REPOSITORY": "/x"}) != base
    # The per-run temp stores and unrelated vars do not move it (else nothing is ever reused).
    assert bpm.mirror_digest(files, tmp_path, environ={
        "SCIENCEARENA_RUN_ENV_DIR": "/tmp/1", "PYTHONPATH": "/tmp/2", "HOME": "/h"}) == base
    import shutil

    real = shutil.which
    monkeypatch.setattr(shutil, "which", lambda t: None if t == "Rscript" else real(t))
    assert bpm.mirror_digest(files, tmp_path, environ={}) != base


@pytest.fixture
def suite(monkeypatch, tmp_path):
    """run_mirrored_suite with staging, collection and pytest replaced."""
    import subprocess

    monkeypatch.setattr(bpm, "_stage_for_tests", lambda _f, _s: {})
    monkeypatch.setattr(bpm, "_collect_test_files", lambda _s, _e: FILES)
    monkeypatch.setattr(bpm, "recompute_digest", lambda _f: "DIG")
    state = {"summary": "7 passed in 1.0s", "rc": 0}

    def fake_run(*_a, **_k):
        return subprocess.CompletedProcess([], state["rc"], stdout=state["summary"] + "\n", stderr="")

    monkeypatch.setattr(bpm.subprocess, "run", fake_run)
    return state, tmp_path


def test_a_passing_shard_is_recorded(suite):
    _state, pass_dir = suite
    assert bpm.run_mirrored_suite([], 1, 1, pass_dir, "DIG") == 0
    assert bpm.complete_pass_records(pass_dir, "DIG") is not None


def test_a_shard_where_nothing_passed_is_not_recorded(suite):
    state, pass_dir = suite
    state["summary"] = "12 skipped in 0.5s"
    assert bpm.run_mirrored_suite([], 1, 1, pass_dir, "DIG") == 1
    assert list(pass_dir.glob("*.json")) == []


def test_a_shard_is_not_recorded_when_the_tree_moved_during_the_run(suite, monkeypatch):
    _state, pass_dir = suite
    monkeypatch.setattr(bpm, "recompute_digest", lambda _f: "MOVED")
    assert bpm.run_mirrored_suite([], 1, 1, pass_dir, "DIG") == 1
    assert list(pass_dir.glob("*.json")) == []


def test_passed_count_reads_the_pytest_summary():
    assert bpm.passed_count("1 failed, 1367 passed in 9s") == 1367
    assert bpm.passed_count("46 skipped in 1s") == 0
    assert bpm.passed_count("(no output)") == 0


# --- consult 2026-11-27 (Sonnet, tier 2): records, file list, env, the gate-to-write window ---

def test_a_record_with_no_file_list_is_not_a_pass(tmp_path):
    bpm.write_pass_record(tmp_path, "D", 1, 1, "", "1 passed")
    assert bpm.complete_pass_records(tmp_path, "D") is None
    rec = json.loads((tmp_path / "D.1.1.json").read_text(encoding="utf-8"))
    del rec["files_hash"]
    (tmp_path / "D.1.1.json").write_text(json.dumps(rec), encoding="utf-8")
    assert bpm.complete_pass_records(tmp_path, "D") is None


def test_a_record_whose_file_name_disagrees_with_its_body_is_not_a_pass(tmp_path):
    _record(tmp_path, "D", 1, 1)
    (tmp_path / "D.1.1.json").rename(tmp_path / "D.2.2.json")      # body still says 1/1
    _record(tmp_path, "D", 1, 2)
    assert bpm.complete_pass_records(tmp_path, "D") is None


def test_an_old_record_is_not_reused(tmp_path):
    import datetime

    _record(tmp_path, "D", 1, 1)
    later = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(
        days=bpm.MAX_RECORD_AGE_DAYS + 1)
    assert bpm.complete_pass_records(tmp_path, "D") is not None
    assert bpm.complete_pass_records(tmp_path, "D", now=later) is None


def test_records_cut_from_another_file_list_than_collected_now_are_not_a_pass(tmp_path):
    _record(tmp_path, "D", 1, 1, fhash="F")
    assert bpm.complete_pass_records(tmp_path, "D", "F") is not None
    assert bpm.complete_pass_records(tmp_path, "D", "G") is None


def test_gate_runs_the_suite_when_the_file_list_moved(gate, monkeypatch):
    run, calls, pass_dir = gate
    _record(pass_dir, "DIG", 1, 1, fhash="F")
    monkeypatch.setattr(bpm, "current_files_hash", lambda _f: "OTHER")
    assert run("--check", "--verify-tests") == 0
    assert calls == [(1, 1, "DIG")]


def test_pytest_addopts_never_reaches_the_suite(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k nothing")
    assert "PYTEST_ADDOPTS" not in bpm.mirrored_suite_env(tmp_path / "m")


def test_the_digest_moves_with_a_tool_version(tmp_path, monkeypatch):
    files = _one_file(tmp_path)
    monkeypatch.setattr(bpm, "_tool_version", lambda t: "v1")
    d1 = bpm.mirror_digest(files, tmp_path, environ={})
    monkeypatch.setattr(bpm, "_tool_version", lambda t: "v2" if t == "git" else "v1")
    assert bpm.mirror_digest(files, tmp_path, environ={}) != d1


def test_gate_refuses_when_the_digest_is_not_the_expected_one(gate):
    run, calls, pass_dir = gate
    _record(pass_dir, "DIG", 1, 1)
    assert run("--check", "--verify-tests", "--expect-digest", "TAKEN-EARLIER") == 1
    assert calls == []


def test_write_refuses_when_the_digest_is_not_the_expected_one(gate, tmp_path, monkeypatch):
    run, _calls, _ = gate
    written = []
    monkeypatch.setattr(bpm, "_write_mirror", lambda f, out: written.append(out))
    assert run("--out", str(tmp_path / "o"), "--expect-digest", "TAKEN-EARLIER") == 1
    assert written == []
    assert run("--out", str(tmp_path / "o"), "--expect-digest", "DIG") == 0
    assert len(written) == 1


def test_print_digest_prints_it(gate, capsys):
    run, _calls, _ = gate
    assert run("--print-digest") == 0
    assert capsys.readouterr().out.strip() == "DIG"
