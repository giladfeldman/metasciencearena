"""A harness fault is never a wrong answer (d-bf8331, 2026-11-28).

The class: the scorer runs the player's R in a subprocess; when that subprocess fails for a
reason the player's code cannot cause (Rscript missing, the process could not start) or may
not have caused (the 60 s budget ran out on a machine saturated by other work), the old scorer
returned 0.0 with a ``does_not_execute`` finding, the same score as a translation that crashed.
The oracle translation of weighted_descriptives scored 0.0 that way in a full run under a busy
queue and 1.0 alone.

Members of the class in r_runner.run_r, and the classification each now gets:

* ``rscript_not_found``  - harness: R is not installed or not findable. Never player-caused; the
  run stops (RunnerUnavailable), as when Docker is down (merged design 2026-12-04).
* ``spawn_failed``       - harness: the OS refused to start the process. Never player-caused.
* ``timeout_after_Ns``   - ambiguous: load or an endless loop. Retried once at three times the
  budget; a second timeout is the code's own hang and scores 0 (consult 2026-11-28 S5: as a
  harness error it was excluded from the player's mean wherever no other player scored the
  task, so a player whose code always hangs was never charged for it).
* ``r_library_paths_failed`` - harness: our own `.libPaths()` probe, run before any player code,
  failed (it used to raise out of ``score()``, which the runner scores 0).
* ``harness_io_failed``   - harness: the temp folder, the script file or the environment failed
  (consult 2026-11-28 round 2 F5).
* ``harness_preamble_failed_exit_N`` - harness: R stopped before harvest.R printed its
  ``__arena_harness_ready__`` line, i.e. inside our own preamble (jsonlite, the data, the package
  check), before any player code ran (round 2 F6).
* ``nonzero_exit_N``     - player-reachable (``quit(status = 1)`` in the player's code): re-run once,
  then a control translation decides; the control runs, so it stays a player fault.
* ``harvester_produced_no_output`` - player-reachable (``sink()`` swallows the harvester's
  print), so it stays a player fault.

These tests fake the subprocess, so they need no R and run in a second.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ARENA_DIR = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


generator = _load("_xlat_generator", ARENA_DIR / "generator.py")
scorer = _load("_xlat_scorer", ARENA_DIR / "scorer.py")
r_runner = _load("_xlat_r_runner", ARENA_DIR / "r_runner.py")


def _gt() -> dict:
    for env in generator.generate("v1", 0):
        gt = generator.ground_truth(env["task_id"])
        if gt.get("gold_statistics"):
            return gt
    pytest.skip("no task with built gold in this checkout")


@pytest.fixture
def fake_r(monkeypatch, tmp_path):
    """Replace the R subprocess with a scripted sequence of outcomes; returns the call log."""
    calls: list[dict] = []
    script: list = []

    def run(cmd, **kw):
        calls.append({"timeout": kw.get("timeout")})
        step = script.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step

    monkeypatch.setattr(r_runner, "find_rscript", lambda: "Rscript")
    monkeypatch.setattr(r_runner, "_r_library_paths", lambda binary: "")
    monkeypatch.setattr(r_runner.subprocess, "run", run)
    fake_csv = tmp_path / "fake.csv"  # run_r copies the dataset per run, so it must exist
    fake_csv.write_text("a,b\n1,2\n", encoding="utf-8")
    monkeypatch.setattr(scorer._generator, "dataset_csv", lambda ds: fake_csv)
    return calls, script


READY = r_runner.HARNESS_READY + "\n"


def _ok(stats: dict):
    return subprocess.CompletedProcess(["Rscript"], 0, stdout=json.dumps(stats), stderr=READY)


def _is_harness_error(res: dict) -> bool:
    return isinstance(res.get("breakdown"), dict) and str(res["breakdown"].get("error", "")).startswith(
        scorer.HARNESS_ERROR)


def test_a_timeout_then_a_clean_run_scores_the_answer(fake_r):
    calls, script = fake_r
    gt = _gt()
    script += [subprocess.TimeoutExpired("Rscript", 60), _ok(gt["gold_statistics"])]
    res = scorer.score({"r_code": "x <- 1"}, gt)
    assert res["primary"] == 1.0, res
    assert len(calls) == 2 and calls[1]["timeout"] > calls[0]["timeout"], calls


def test_a_hang_the_retry_repeats_is_the_codes_own_and_scores_zero(fake_r):
    """Consult 2026-11-28 S5: `while (TRUE) {}` must not be excused as a harness fault."""
    calls, script = fake_r
    # merged design (debt sweep 2026-12-04, S1 d-bf8331 + this file): after the retry also times
    # out, a CONTROL translation (scorer.CONTROL_R_CODE) runs; it finishes, so the harness works
    # and the hang is the code's own.
    script += [subprocess.TimeoutExpired("Rscript", 60), subprocess.TimeoutExpired("Rscript", 180),
               _ok({})]
    res = scorer.score({"r_code": "while (TRUE) {}"}, _gt())
    assert not _is_harness_error(res), res
    assert res["primary"] == 0.0 and res["findings"][0]["category"] == "does_not_execute"
    assert "timeout_after_" in res["findings"][0]["detail"], res
    assert len(calls) == 3 and calls[1]["timeout"] > calls[0]["timeout"]


def test_a_hang_whose_control_also_hangs_is_ours_never_a_zero(fake_r):
    """The control translation hangs too: the machine, not the code -- an errored record."""
    calls, script = fake_r
    script += [subprocess.TimeoutExpired("Rscript", 60), subprocess.TimeoutExpired("Rscript", 300),
               subprocess.TimeoutExpired("Rscript", 300)]
    res = scorer.score({"r_code": "x <- 1"}, _gt())
    assert str(res["breakdown"].get("error", "")).startswith("ScorerTimeout"), res
    assert len(calls) == 3


def test_a_failed_r_library_probe_is_a_harness_error_not_an_exception(fake_r, monkeypatch):
    """Consult 2026-11-28 S6: our own .libPaths() probe raised out of score()."""
    calls, script = fake_r

    def boom(binary):
        raise RuntimeError("could not read .libPaths()")

    monkeypatch.setattr(r_runner, "_r_library_paths", boom)
    res = scorer.score({"r_code": "x <- 1"}, _gt())
    assert _is_harness_error(res) and "r_library_paths_failed" in res["breakdown"]["error"], res
    assert calls == [], "no player code ran"


def test_a_process_that_cannot_start_stops_the_run(fake_r):
    from framework.container import RunnerUnavailable
    calls, script = fake_r
    script += [OSError("permission denied")]
    with pytest.raises(RunnerUnavailable):
        scorer.score({"r_code": "x <- 1"}, _gt())
    assert len(calls) == 1, "a spawn failure is not retried: it is not load"


def test_missing_r_stops_the_run(monkeypatch):
    """Merged design (2026-12-04): R missing stops the run (RunnerUnavailable), as Docker down
    does -- never a 0 and never 18 errored records (S1 d-bf8331, consult 2026-12-02)."""
    from framework.container import RunnerUnavailable
    monkeypatch.setattr(r_runner, "find_rscript", lambda: None)
    with pytest.raises(RunnerUnavailable):
        scorer.score({"r_code": "x <- 1"}, _gt())


@pytest.mark.parametrize("proc", [
    subprocess.CompletedProcess(["Rscript"], 1, stdout="", stderr=READY + "quit(status = 1)"),
    subprocess.CompletedProcess(["Rscript"], 0, stdout="", stderr=READY),
], ids=["nonzero_exit", "no_output"])
def test_player_reachable_failures_stay_player_faults(fake_r, proc):
    """Control: what the player's own code can cause is still scored 0, not excused."""
    calls, script = fake_r
    # merged design: one re-run on the long clock, then a CONTROL translation; the control runs,
    # so the harness works and the failure is the player's own
    script += [proc, proc, _ok({})]
    res = scorer.score({"r_code": "quit(status = 1)"}, _gt())
    assert not _is_harness_error(res), res
    assert res["primary"] == 0.0 and res["findings"][0]["category"] == "does_not_execute"
    assert len(calls) == 3


@pytest.mark.parametrize("proc", [
    subprocess.CompletedProcess(["Rscript"], 1, stdout="",
                                stderr="Error in library(jsonlite) : there is no package called 'jsonlite'"),
    subprocess.CompletedProcess(["Rscript"], 0, stdout="", stderr=""),
], ids=["jsonlite_missing", "silent_exit_in_preamble"])
def test_a_failure_before_the_player_code_runs_is_a_harness_error(fake_r, proc):
    """Consult 2026-11-28 round 2 F6: R stopping inside harvest.R's own preamble scored 0."""
    calls, script = fake_r
    script += [proc]
    res = scorer.score({"r_code": "x <- 1"}, _gt())
    assert _is_harness_error(res) and "harness_preamble_failed" in res["breakdown"]["error"], res


def test_the_preambles_package_refusal_stays_the_players_fault(fake_r):
    """Control for F6: the package check runs before the ready line, and its refusal is a verdict
    on the player's code (an `__arena_error__`), never a harness fault."""
    calls, script = fake_r
    script += [subprocess.CompletedProcess(["Rscript"], 0, stdout=json.dumps(
        {"__arena_error__": "the code loads a package outside the allowed list: foo"}), stderr="")]
    res = scorer.score({"r_code": "library(foo)"}, _gt())
    assert not _is_harness_error(res), res
    assert res["primary"] == 0.0 and res["findings"][0]["category"] == "does_not_execute"


def test_a_temp_folder_failure_is_a_harness_error_not_an_exception(fake_r, monkeypatch):
    """Consult 2026-11-28 round 2 F5: a full disk or a locked file raised out of score()."""
    calls, script = fake_r

    def boom(*a, **k):
        raise OSError("No space left on device")

    monkeypatch.setattr(r_runner.tempfile, "TemporaryDirectory", boom)
    res = scorer.score({"r_code": "x <- 1"}, _gt())
    assert _is_harness_error(res) and "harness_io_failed" in res["breakdown"]["error"], res
    assert calls == [], "no player code ran"


@pytest.mark.skipif(r_runner.find_rscript() is None, reason="needs R")
def test_the_real_harvester_signals_ready_before_the_players_code(tmp_path):
    """Control on the real R: the ready line precedes the player's code, so a player's own
    `quit(status = 1)` stays a player fault and a clean run is still clean."""
    data = tmp_path / "ready_probe.csv"
    data.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    bad = r_runner.run_r("quit(status = 1)", data)
    assert not bad.harness_fault and bad.error == "nonzero_exit_1", bad
    assert r_runner.HARNESS_READY in bad.stderr
    good = r_runner.run_r("mean_a <- mean(data$a)", data)
    assert good.ok and not good.harness_fault, good
    assert r_runner.HARNESS_READY in good.stderr


@pytest.mark.skipif(r_runner.find_rscript() is None, reason="needs R")
@pytest.mark.parametrize("code", ["library(, quietly = TRUE)", "`::`()"], ids=["empty-arg", "bare-colons"])
def test_code_the_package_check_cannot_read_is_the_players_fault_not_the_harness(tmp_path, code):
    """Consult 2026-11-28 round 3 F5: the package walk reads the player's code before the ready
    line; an error in it was a harness fault, so odd code was excused."""
    data = tmp_path / "d.csv"
    data.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    res = r_runner.run_r(code, data, allowed_packages=r_runner.ALLOWED_PACKAGES_V2)
    assert not res.harness_fault, res
    assert not res.ok


@pytest.mark.skipif(r_runner.find_rscript() is None, reason="needs R")
def test_a_nested_json_diagnostic_does_not_crash_the_harvest(tmp_path):
    """Consult 2026-11-28 round 3 F6: `put` errored on a nested JSON value after the player's
    code ran, so a correct translation that also printed a diagnostic scored 0."""
    data = tmp_path / "d.csv"
    data.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    res = r_runner.run_r('mean_a <- mean(data$a)\ncat(\'{"diag": {"x": [1, 2]}}\')', data,
                         required=["mean_a"])
    assert res.ok and res.stats.get("mean_a") == 2.0, res


@pytest.mark.skipif(r_runner.find_rscript() is None, reason="needs R")
@pytest.mark.parametrize("damage", [
    'file.remove(Sys.getenv("ARENA_DATA")); quit(status = 1)',
    'writeLines("x", Sys.getenv("ARENA_DATA")); quit(status = 1)',
], ids=["delete", "overwrite"])
def test_player_code_cannot_damage_the_shared_dataset(tmp_path, damage):
    """Consult 2026-12-04 (Sonnet) finding 1: ARENA_DATA pointed at the shared fixture, so player
    code could delete or overwrite it; the control then failed in the preamble, the record was
    excluded instead of scoring 0, and every later task on that dataset broke or read wrong data.
    Each run now gets its own copy of the dataset."""
    data = tmp_path / "shared.csv"
    original = "a,b\n1,2\n3,4\n"
    data.write_text(original, encoding="utf-8")
    bad = r_runner.run_r(damage, data)
    assert not bad.harness_fault and bad.error == "nonzero_exit_1", bad
    assert data.exists() and data.read_text(encoding="utf-8") == original
    control = r_runner.run_r("mean_a <- mean(data$a)", data, required=["mean_a"])
    assert control.ok and control.stats.get("mean_a") == 2.0, control
