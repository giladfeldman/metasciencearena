"""framework.preflight: the gate before a costly run (owner request 2026-11-01).

A run larger than the pretest, with a player that calls a model, is refused before anything is
spent unless the run-shaping files are committed and each configuration has a stored "go" review.
Every record of a model-calling player must carry its evidence; a full run stops at the first that
does not (after writing it), a pretest-sized run reports them all at the end.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from framework import cli_session_log, hermetic, preflight
from framework.storage import read_records
from framework.tests._container_fakes import in_process_runner  # noqa: F401  (fixture)

GRIM = Path("arenas/grim-consistency-v1")
REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _own_stores(monkeypatch, tmp_path_factory):
    """Every test gets fresh run-env and call-ledger stores. The private root conftest already does
    this; the public mirror ships no root conftest, and there a second run of this file failed
    test_a_costly_run_without_a_review_is_refused_before_any_call on the review the first run
    stored (measured in a staged mirror, 2026-11-02)."""
    monkeypatch.setenv("SCIENCEARENA_RUN_ENV_DIR", str(tmp_path_factory.mktemp("run_env")))
    monkeypatch.setenv("SCIENCEARENA_CALL_CUSTODY_DIR", str(tmp_path_factory.mktemp("call_custody")))


@pytest.fixture
def fake_claude(monkeypatch, tmp_path):
    """A Claude CLI that answers, and a session log that says what effort it sent."""
    monkeypatch.setattr(hermetic, "cli_version", lambda b: "9.9.9-test")
    state = {"effort_logged": "high", "calls": 0}
    log = tmp_path / "session.jsonl"
    log.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cli_session_log, "find_claude_transcript", lambda sid: log)
    monkeypatch.setattr(cli_session_log, "extract_claude", lambda p: {
        "effort_sent": state["effort_logged"], "harness_version": "9.9.9-test",
        "models_billed": ["claude-sonnet-x"], "model_requested": "claude-sonnet-x",
        "models_served": ["claude-sonnet-x"], "tools_called": []})
    import shutil
    real_which, real_run = shutil.which, subprocess.run
    monkeypatch.setattr(shutil, "which", lambda c, *a, **k: real_which(c, *a, **k) or (f"/usr/bin/{c}" if c == "claude" else None))

    def fake_run(argv, *a, **kw):
        if isinstance(argv, list) and argv and "claude" in str(argv[0]).lower():
            if argv[1:] == ["--version"]:
                return subprocess.CompletedProcess(argv, 0, stdout="9.9.9-test", stderr="")
            state["calls"] += 1
            return subprocess.CompletedProcess(argv, 0, stderr="", stdout=json.dumps(
                {"type": "result", "result": json.dumps({"records": []}), "session_id": "x", "usage": {}}))
        return real_run(argv, *a, **kw)
    monkeypatch.setattr(subprocess, "run", fake_run)
    return state


def _registry(tmp_path) -> Path:
    entry = {"player_id": "gate-probe", "player_type": "ai-model", "player_version": "claude-sonnet-x",
             "adapter_class": "SubprocessCliAdapter", "cli_command": ["claude", "--print", "--model", "claude-sonnet-x"],
             "cli_json_envelope": "claude", "cli_effort": "high",
             "prompt_template_path": "players/prompts/grim_consistency.txt",
             "confidence_strategy": "native", "deterministic": True}
    reg = tmp_path / "registry.yaml"
    reg.write_text(yaml.safe_dump([entry]), encoding="utf-8")
    return reg


def _run(tmp_path, *, max_tasks):
    from framework.runner import run_tournament
    return run_tournament(arena_dir=GRIM, task_set_version="v1", registry_path=_registry(tmp_path),
                          player_ids=["gate-probe"], output_path=tmp_path / "run.jsonl", trials=1,
                          timeout_s=60, seed=0, split="revealed", max_tasks=max_tasks, public_only=True)


def test_a_costly_run_without_a_review_is_refused_before_any_call(tmp_path, fake_claude, in_process_runner,
                                                                    monkeypatch):
    monkeypatch.setattr(preflight, "dirty_run_files", lambda arena_dir: [])
    with pytest.raises(preflight.PreflightRefused, match="no stored 'go' review"):
        _run(tmp_path, max_tasks=preflight.PRETEST_N + 1)
    assert fake_claude["calls"] == 0


def test_a_costly_run_from_a_dirty_tree_is_refused(tmp_path, fake_claude, in_process_runner, monkeypatch):
    monkeypatch.setattr(preflight, "dirty_run_files", lambda arena_dir: ["?? players/prompts/new.txt"])
    with pytest.raises(preflight.PreflightRefused, match="untracked files shape this run"):
        _run(tmp_path, max_tasks=None)
    assert fake_claude["calls"] == 0


def test_a_pretest_needs_no_review_and_its_digest_unlocks_the_full_run(tmp_path, fake_claude, in_process_runner,
                                                                        monkeypatch, caplog):
    import logging
    monkeypatch.setattr(preflight, "dirty_run_files", lambda arena_dir: [])
    caplog.set_level(logging.INFO, logger="framework.runner")
    assert _run(tmp_path, max_tasks=preflight.PRETEST_N) == preflight.PRETEST_N
    digest = next(r.getMessage().split(" = ")[1].split(" ")[0] for r in caplog.records
                  if r.getMessage().startswith("configuration gate-probe = "))
    rnd = tmp_path / "round"
    rnd.mkdir()
    (rnd / "ROUND.json").write_text(json.dumps({"complete": True, "seats": [{"seat": "sonnet", "verdict": "OK"}]}),
                                    encoding="utf-8")
    path = preflight.write_review(digests={digest: "gate-probe"}, verdict="go", seats=["opus-session", "sonnet"],
                                  consult_dir=str(rnd), pretest_run_files=["run.jsonl"])
    assert json.loads(path.read_text(encoding="utf-8"))["digests"] == {digest: "gate-probe"}
    (tmp_path / "run.jsonl").unlink()
    assert _run(tmp_path, max_tasks=preflight.PRETEST_N + 1) == preflight.PRETEST_N + 1


def test_a_full_run_stops_at_the_first_record_without_its_evidence(tmp_path, fake_claude, in_process_runner,
                                                                    monkeypatch):
    monkeypatch.setattr(preflight, "dirty_run_files", lambda arena_dir: [])
    monkeypatch.setattr(preflight, "find_review", lambda dg: {"_path": "test-review"})
    fake_claude["effort_logged"] = "medium"            # asked high, the CLI's log says medium
    with pytest.raises(preflight.RecordContractViolation, match="effort_applied=False"):
        _run(tmp_path, max_tasks=None)
    assert fake_claude["calls"] == 1                   # stopped after the first call ...
    assert len(read_records(tmp_path / "run.jsonl")) == 1   # ... and its record was kept


def test_a_pretest_reports_every_violation_at_the_end(tmp_path, fake_claude, in_process_runner):
    fake_claude["effort_logged"] = "medium"
    with pytest.raises(preflight.RecordContractViolation, match=r"3 record\(s\) lack their evidence"):
        _run(tmp_path, max_tasks=preflight.PRETEST_N)
    assert len(read_records(tmp_path / "run.jsonl")) == preflight.PRETEST_N


def test_record_problems_reads_every_call_of_an_aggregate():
    entry = {"adapter_class": "RegcheckShimAdapter", "regcheck_client": "openai"}
    ok = {"checks": {"effort_applied": True, "session_log": "found"}, "launch": {"effort_requested": "low"}}
    bad = {"checks": {"effort_applied": False, "session_log": "not-found"}, "launch": {"effort_requested": "low"}}
    rec = {"env_sha": "e", "call_config_sha256": "c", "model_call": {"recorder_version": 1, "blocks": [ok, bad]}}
    probs = preflight.record_problems(rec, entry)
    assert any(p.startswith("call 2: effort_applied=False") for p in probs)
    assert any("session_log='not-found'" in p for p in probs)
    assert preflight.record_problems(rec, {"adapter_class": "RCliAdapter"}) == []      # a tool is not gated


def test_an_error_before_any_request_needs_no_call_config_but_a_call_still_does():
    """2026-11-18, Cohere PDF pretest: an image-only control paper gives pdftotext no text, so the
    adapter raises before building a request. The schema says call_config_sha256 is null when no
    model request was made, yet the contract refused the record and the run exited 1 after writing
    every record. Only a record with an error AND no trace of a call (no usage, no response_meta,
    no model_call) is exempt; anything that reached the provider still needs its call config."""
    entry = {"adapter_class": "OpenAIChatCompletionsAdapter"}
    pre_call = {"env_sha": "e", "call_config_sha256": None, "model_call": None,
                "score": {"primary": 0.0, "breakdown": {"error": "RuntimeError: pdftotext extracted no text"}}}
    assert preflight.record_problems(pre_call, entry) == []
    called = dict(pre_call, usage={"input_tokens": 10, "output_tokens": 4096})
    assert "no call_config_sha256" in preflight.record_problems(called, entry)
    answered = dict(pre_call, score={"primary": 0.5, "breakdown": {}})
    assert "no call_config_sha256" in preflight.record_problems(answered, entry)
    with_meta = dict(pre_call, response_meta={"finish_reason": "length"})
    assert "no call_config_sha256" in preflight.record_problems(with_meta, entry)


def test_untracked_files_count_but_the_arenas_own_run_files_do_not(tmp_path):
    root = tmp_path / "repo"
    (root / "arenas" / "a" / "runs").mkdir(parents=True)
    (root / "players").mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    (root / "arenas" / "a" / "runs" / "x.jsonl").write_text("{}", encoding="utf-8")
    (root / "players" / "new_prompt.txt").write_text("x", encoding="utf-8")
    dirty = preflight.dirty_run_files(root / "arenas" / "a", repo_root=root)
    assert dirty == ["?? players/new_prompt.txt"]


def test_record_problems_requires_the_served_model_and_refuses_unallowed_tool_calls():
    """Go review 2026-11-01 (Sol): a missing billing check passed, so a Codex record with no evidence of
    which model answered was accepted; and a call that used a tool it was not allowed was no violation."""
    entry = {"adapter_class": "RegcheckShimAdapter", "regcheck_client": "openai"}

    def rec(checks, allow=()):
        b = {"checks": {"effort_applied": True, "session_log": "found", **checks},
             "launch": {"effort_requested": "low", "allow_tools": list(allow)}}
        return {"env_sha": "e", "call_config_sha256": "c", "model_call": {"recorder_version": 1, "blocks": [b]}}

    assert preflight.record_problems(rec({"only_requested_model_served": True, "tools_called": 0}), entry) == []
    assert any("answered" in p for p in preflight.record_problems(rec({"tools_called": 0}), entry))
    assert any("answered" in p for p in preflight.record_problems(rec({"only_requested_model_served": False}), entry))
    assert any("tool" in p for p in preflight.record_problems(
        rec({"only_requested_model_served": True, "tools_called": 2}), entry))
    assert preflight.record_problems(rec({"only_requested_model_served": True, "tools_called": 2}, allow=["Read"]),
                                     entry) == []


def test_code_closure_follows_imports_and_sees_a_change_in_an_imported_file(tmp_path):
    (tmp_path / "framework").mkdir()
    a = tmp_path / "framework" / "a.py"
    a.write_text("from framework import b\nimport requests\n\ndef f():\n    from framework.c import x\n", encoding="utf-8")
    (tmp_path / "framework" / "b.py").write_text("X = 1\n", encoding="utf-8")
    (tmp_path / "framework" / "c.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "framework" / "unrelated.py").write_text("y = 1\n", encoding="utf-8")
    files, external = preflight.code_closure([a], root=tmp_path)
    assert set(files) == {"framework/a.py", "framework/b.py", "framework/c.py"}   # a lazy import counts too
    assert "requests" in external
    (tmp_path / "framework" / "b.py").write_text("X = 2\n", encoding="utf-8")
    assert preflight.code_closure([a], root=tmp_path)[0] != files


@pytest.mark.skipif(not (REPO / "arenas" / "power-review-code-v1" / "scorer.py").is_file(),
                    reason="arenas/power-review-code-v1/scorer.py and players/power_review_registry.yaml "
                           "are withheld from the public mirror -- NOT verified here")
def test_the_digest_covers_the_recorder_and_the_code_the_player_imports(monkeypatch):
    """Go review 2026-11-01 (Sol): _module_file passed type(fn) for a function, so recorder_code_sha256 was
    None in every stored configuration; the adapter's base class, the scorer's shared modules and outside
    packages were not covered either, so a committed change to any of them kept a reviewed digest."""
    from framework import model_call
    from players.adapters.power_review_cli import PowerReviewCliAdapter
    monkeypatch.setattr(hermetic, "cli_version", lambda b: "9.9.9-test")
    reg = yaml.safe_load((REPO / "players" / "power_review_registry.yaml").read_text(encoding="utf-8"))
    entries = reg["players"] if isinstance(reg, dict) else reg
    entry = next(e for e in entries if e["player_id"] == "claude-haiku-5-5-power-review")
    adapter = object.__new__(PowerReviewCliAdapter)
    comps = preflight.config_components(entry, adapter, arena_id="power-review-code-v1", task_set_version="v4",
                                        env_sha="e", scorer_path=REPO / "arenas" / "power-review-code-v1" / "scorer.py")
    assert comps["recorder_code_sha256"] == preflight._sha_file(Path(model_call.__file__))
    for f in ("framework/player_adapter.py", "framework/cli_session_log.py", "framework/hermetic.py",
              "framework/model_call.py", "arenas/power_review_family.py", "players/adapters/power_review_free.py",
              "players/adapters/power_review_cli.py", "arenas/power-review-code-v1/scorer.py"):
        assert f in comps["code_sha256"], f
    assert "powerbench" in comps["external_packages"]


def test_the_adapters_own_signal_decides_when_the_runner_has_it():
    """Consult round 17 (Sonnet, 2026-11-18) F2: a raising last_request_body() leaves a record with
    no call_config and no usage even though a request may have gone out. While the adapter is live
    the runner passes its own last_request_sent(); only False excuses the missing call_config."""
    entry = {"adapter_class": "OpenAIChatCompletionsAdapter"}
    pre_call = {"env_sha": "e", "call_config_sha256": None, "model_call": None,
                "score": {"primary": 0.0, "breakdown": {"error": "RuntimeError: x"}}}
    assert preflight.record_problems(pre_call, entry, request_sent=False) == []
    assert "no call_config_sha256" in preflight.record_problems(pre_call, entry, request_sent=None)
    assert "no call_config_sha256" in preflight.record_problems(pre_call, entry, request_sent=True)


def test_an_outside_package_resolves_the_same_whatever_was_imported_first(monkeypatch):
    """2026-11-18 (cohere-grant): the reviewed digest of cohere-command-r7b-via-pdftotext-tables said
    `_lib_jats` and `ai_gold_client` were not found; the full run, which had imported framework.jats
    (it puts article-finder on sys.path) before the gate, found them, so the digest changed and the
    gate refused a run whose code had not changed. A digest must not depend on import order."""
    import sys as _sys
    if not preflight.IMPORT_DIRS_ADDED_BY_REPO or not (preflight.IMPORT_DIRS_ADDED_BY_REPO[0] / "_lib_jats.py").is_file():
        pytest.skip("the _lib_jats helper is not installed on this machine")
    names = {"_lib_jats"}
    without = [p for p in _sys.path if Path(p) not in preflight.IMPORT_DIRS_ADDED_BY_REPO]
    monkeypatch.setattr(_sys, "path", without)
    monkeypatch.delitem(_sys.modules, "_lib_jats", raising=False)
    before = preflight.external_packages(names)
    monkeypatch.setattr(_sys, "path", [str(preflight.IMPORT_DIRS_ADDED_BY_REPO[0]), *without])
    after = preflight.external_packages(names)
    assert before == after
    assert before["_lib_jats"].get("found") is not False


def test_no_sys_path_or_sys_modules_change_moves_the_outside_package_digest(monkeypatch, tmp_path):
    """The class of the bug above: about 60 repository files insert folders into sys.path, and an
    imported module answers find_spec from sys.modules. Neither may change what the digest records:
    a shadow package planted on sys.path, a stale sys.modules entry, and a removed folder all leave
    external_packages unchanged for installed (yaml), PYTHONPATH-style and article-finder packages."""
    import sys as _sys
    import types
    names = {"yaml", "_lib_jats", "ai_gold_client", "definitely_not_a_package_xyz"}
    base = preflight.external_packages(names)
    shadow = tmp_path / "shadow"
    (shadow / "yaml").mkdir(parents=True)
    (shadow / "yaml" / "__init__.py").write_text("X = 1\n", encoding="utf-8")
    (shadow / "definitely_not_a_package_xyz.py").write_text("X = 1\n", encoding="utf-8")
    monkeypatch.setattr(_sys, "path", [str(shadow), *[p for p in _sys.path
                                                     if Path(p) not in preflight.IMPORT_DIRS_ADDED_BY_REPO]])
    fake = types.ModuleType("ai_gold_client")
    fake.__spec__ = None
    monkeypatch.setitem(_sys.modules, "ai_gold_client", fake)
    assert preflight.external_packages(names) == base


def test_a_modified_tracked_file_outside_the_run_dirs_counts(tmp_path):
    """d-96b90e: the record's `-dirty` stamp reads every tracked file, but the gate read only
    RUN_SHAPING_DIRS, so a modified docs/ file stamped records dirty with the gate green."""
    root = tmp_path / "repo"
    (root / "arenas" / "a").mkdir(parents=True)
    (root / "docs").mkdir()
    (root / "docs" / "log.md").write_text("x\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "i"], cwd=root, check=True)
    assert preflight.dirty_run_files(root / "arenas" / "a", repo_root=root) == []
    (root / "docs" / "log.md").write_text("x\ny\n", encoding="utf-8")
    assert preflight.dirty_run_files(root / "arenas" / "a", repo_root=root) == ["M docs/log.md"]


def test_batch_plan_records_pass_the_per_record_gates(tmp_path, fake_claude, in_process_runner, monkeypatch):
    """scripts/anthropic_batch.py plan queues each request and raises BatchPlanned: nothing is sent
    or paid. Neither the evidence contract nor the all-pretest-failed refusal may read those queued
    records as failed answers (measured 2026-11-15: every plan refused with 'no call_config_sha256')."""
    from players.adapters.anthropic_api import BatchPlanned
    from framework.player_adapter import SubprocessCliAdapter

    def planned(self, envelope, timeout_s=None):
        raise BatchPlanned(f"{self.player_id}: queued {envelope['task_id']} for a batch (nothing sent)")
    monkeypatch.setattr(SubprocessCliAdapter, "play_task", planned)
    monkeypatch.setattr(preflight, "dirty_run_files", lambda arena_dir: [])
    monkeypatch.setattr(preflight, "find_review", lambda dg: {"_path": "test-review"})
    assert _run(tmp_path, max_tasks=preflight.PRETEST_N) == preflight.PRETEST_N
    (tmp_path / "run.jsonl").unlink()
    n = preflight.PRETEST_N + 2                       # costly size: past the pretest refusal point
    assert _run(tmp_path, max_tasks=n) == n


def test_a_review_refuses_a_malformed_digest_and_the_cli_trims_line_endings(tmp_path, capsys):
    # 2026-11-16: digests read from a CRLF file were stored with a trailing "\r", so the go review
    # matched no configuration and every full run was refused.
    rnd = tmp_path / "round"
    rnd.mkdir()
    (rnd / "ROUND.json").write_text(json.dumps({"complete": True, "seats": [{"seat": "sonnet", "verdict": "OK"}]}),
                                    encoding="utf-8")
    good = "ab" * 32
    common = dict(verdict="go", seats=["opus-session", "sonnet"], consult_dir=str(rnd), pretest_run_files=[])
    for bad in (good + "\r", good + " ", good[:-1], good.upper(), "p=" + good):
        with pytest.raises(ValueError, match="digest"):
            preflight.write_review(digests={bad: "p"}, **common)
    assert preflight._main(["review", "--verdict", "go", "--seats", "opus-session,sonnet", "--consult-dir", str(rnd),
                            "--digest", f"p={good}\r"]) == 0
    path = capsys.readouterr().out.strip()
    assert json.loads(open(path, encoding="utf-8").read())["digests"] == {good: "p"}


def test_import_dirs_are_read_from_the_inserting_modules_and_absent_modules_add_none(monkeypatch, tmp_path):
    """2026-11-27: the folder list is read from the modules that insert it, never named in preflight.py
    (a mirrored file naming it fails the publish gate). Both directions: a module with the insert yields
    its folder; a checkout without those modules (the public mirror) yields nothing."""
    from framework import preflight

    monkeypatch.setattr(preflight, "REPO_ROOT", tmp_path)
    assert preflight._import_dirs_added_by_repo() == ()
    mod = tmp_path / "framework" / "jats.py"
    mod.parent.mkdir(parents=True)
    mod.write_text('X_DIR = Path.home() / "a" / "b"\nif 1:\n    sys.path.insert(0, str(X_DIR))\n',
                   encoding="utf-8")
    assert preflight._import_dirs_added_by_repo() == (Path.home() / "a" / "b",)
    mod.write_text('X_DIR = Path.home() / "a" / "b"\n', encoding="utf-8")  # constant but no insert
    assert preflight._import_dirs_added_by_repo() == ()


def test_an_errored_record_without_evidence_does_not_abort_a_costly_run(tmp_path, fake_claude, in_process_runner,
                                                                         monkeypatch):
    """d-225133: one timed-out call (no call evidence, the answer never came back) used to raise
    RecordContractViolation at once and lose every unplayed task. An errored record is now reported
    at the end of the run; only an ANSWERED record without its evidence stops the run at once."""
    monkeypatch.setattr(preflight, "dirty_run_files", lambda arena_dir: [])
    monkeypatch.setattr(preflight, "find_review", lambda dg: {"_path": "test-review"})
    inner_run = subprocess.run
    seen = {"n": 0}

    def timing_out(argv, *a, **kw):   # the first model call never answers
        if isinstance(argv, list) and argv and "claude" in str(argv[0]).lower() and argv[1:] != ["--version"]:
            seen["n"] += 1
            if seen["n"] == 1:
                fake_claude["calls"] += 1
                raise subprocess.TimeoutExpired(argv, 60)
        return inner_run(argv, *a, **kw)
    monkeypatch.setattr(subprocess, "run", timing_out)
    real_record_problems = preflight.record_problems
    monkeypatch.setattr(preflight, "record_problems", lambda record, entry, **kw: (
        real_record_problems(record, entry, **kw) or (
            ["no call_config_sha256"] if "TimeoutExpired" in str(record["score"]["breakdown"].get("error")) else [])))
    with pytest.raises(preflight.RecordContractViolation, match=r"1 record\(s\) lack their evidence"):
        _run(tmp_path, max_tasks=preflight.PRETEST_N + 2)
    assert fake_claude["calls"] == preflight.PRETEST_N + 2          # every task was played
    assert len(read_records(tmp_path / "run.jsonl")) == preflight.PRETEST_N + 2
