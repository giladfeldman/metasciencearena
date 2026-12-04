"""Execute an R script and recover the JSON statistics it prints.

This is the heart of the arena: scoring is EXECUTABLE EQUIVALENCE, so a player's
emitted R has to actually run against the fixed dataset and produce numbers we
can compare to gold. Textual similarity to a reference translation is explicitly
not the standard — a script that looks right but computes a different quantity
must score near zero.

Safety: the code being run is model-generated and therefore untrusted. Every
execution is bounded by a timeout, runs in a scratch working directory, and is
launched with --vanilla so no user profile, site file, or saved workspace can
influence it (that also keeps results reproducible across machines).
"""
from __future__ import annotations

import functools
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

DEFAULT_TIMEOUT_S = 60

# Candidate Rscript locations. R is frequently installed on Windows without
# being added to PATH, so fall back to the standard install root before giving
# up — an arena that reports "does not execute" for every player because R is
# merely unfindable would be silently, uniformly wrong.
_WINDOWS_R_ROOTS = (
    Path(r"C:\Program Files\R"),
    Path(r"C:\Program Files (x86)\R"),
)


def find_rscript() -> str | None:
    """Locate an Rscript binary, or None when R is unavailable."""
    env = os.environ.get("ARENA_RSCRIPT")
    if env and Path(env).exists():
        return env
    which = shutil.which("Rscript")
    if which:
        return which
    for root in _WINDOWS_R_ROOTS:
        if not root.is_dir():
            continue
        # Newest R version first (R-4.10 must sort above R-4.9).
        def _ver_key(p: Path) -> list[int]:
            return [int(x) for x in re.findall(r"\d+", p.name)] or [0]

        for d in sorted((p for p in root.iterdir() if p.is_dir()), key=_ver_key, reverse=True):
            cand = d / "bin" / "Rscript.exe"
            if cand.exists():
                return str(cand)
    return None


@dataclass
class RResult:
    """Outcome of one R execution.

    `ok` means the script ran AND printed parseable JSON. Anything else carries
    an `error` explaining which of those two failed, so the scorer can
    distinguish "did not execute" from "ran but emitted nothing usable".

    `harness_fault` marks a failure the player's code could not have caused, or may not
    have (R missing, the process refused to start, the time budget ran out): the scorer
    reports it as a harness error, never as a wrong answer (d-bf8331).
    """

    ok: bool
    stats: dict
    stdout: str
    stderr: str
    error: str | None = None
    harness_fault: bool = False


TIMEOUT_PREFIX = "timeout_after_"


def _extract_json(text: str) -> dict | None:
    """Recover the JSON object from R stdout.

    Players routinely print extra output (a stray `print()`, a package startup
    message that escaped stderr). Rather than demand pristine stdout, take the
    last complete {...} block -- the contract says the JSON is printed last --
    through the one shared reader (framework.answer_parse, owner ruling 1,
    2026-12-03). The greedy regex spanned from the first `{` to the last
    `}`, so stdout with two JSON blocks gave no statistics at all.
    """
    from framework.answer_parse import extract_json_object
    if not text.strip():
        return None
    try:
        return extract_json_object(text)
    except ValueError:
        return None


HARVESTER = Path(__file__).resolve().parent / "harvest.R"
#: harvest.R writes this to stderr once its own preamble has run, just before the player's code
HARNESS_READY = "__arena_harness_ready__"


@functools.lru_cache(maxsize=None)
def _r_library_paths(binary: str) -> str:
    """`.libPaths()` as OUR environment resolves it, joined for R_LIBS.

    Run once per binary with the trusted environment -- this is our own
    one-liner, not player code. Raises if R cannot answer: guessing a library
    path would make a missing package look like a bad translation.
    """
    proc = subprocess.run(
        [binary, "--vanilla", "-e", "cat(.libPaths(), sep='\\n')"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=60,
    )
    paths = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if proc.returncode != 0 or not paths:
        raise RuntimeError(f"could not read .libPaths() from {binary}: {proc.stderr[:300]}")
    return os.pathsep.join(paths)


#: Task set v2 (d-a94716): the packages the player's R may load beyond those that ship
#: with R (priority base or recommended). The v1 prompt said "only base R plus jsonlite
#: and car" while the harness attached dplyr and the converter runtimes and checked
#: nothing. v2 states THIS list in its prompt (players/prompts/code_translation_r_v2.txt)
#: and harvest.R refuses any other namespace the player's code loads. The converter
#: runtimes are on it because deterministic translators emit calls into them.
ALLOWED_PACKAGES_V2 = ("jsonlite", "car", "dplyr", "jmv", "stata2r", "restorepoint", "repboxUtils")

DISALLOWED_PACKAGE_PREFIX = "disallowed_package:"


def run_r(r_code: str, data_csv: Path, *, required: list[str] | None = None,
          timeout_s: int = DEFAULT_TIMEOUT_S, rscript: str | None = None,
          allowed_packages: tuple[str, ...] | list[str] | None = None) -> RResult:
    """Run `r_code` against `data_csv` and HARVEST the statistics it produced.

    The player's code is executed verbatim by ``harvest.R``, which then walks the
    resulting environment and recovers the requested statistics from whatever it
    finds — a jmv results object, an ``lm``/``htest``, an ANOVA table, plain
    named variables, or an explicit JSON block.

    This is deliberately permissive about FORM and strict about VALUE. The arena
    asks whether a translation is accurate, not whether the translator happened
    to adopt our print contract; requiring a JSON block scored real converters
    0.00 for emitting perfectly correct analyses in their own idiom.

    The dataset path travels in ARENA_DATA so no script hard-codes a path.

    `allowed_packages` (task set v2): when given, the harvester reads the player's code
    before running it and fails the run if the code names any package (library, require,
    requireNamespace, pkg::) that neither ships with R nor is on this list, or calls
    install.packages. None (v1) leaves the harvester exactly as it was.
    """
    binary = rscript or find_rscript()
    if binary is None:
        return RResult(False, {}, "", "", error="rscript_not_found", harness_fault=True)

    try:
        # our own one-liner, run before any player code: a failure here is the harness's
        # (consult 2026-11-28 S6: it raised out of score() and the runner scored the answer 0)
        r_libs = _r_library_paths(binary)
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as e:
        return RResult(False, {}, "", "", error=f"r_library_paths_failed: {str(e)[:200]}", harness_fault=True)

    try:
        return _run_in_tmp(binary, r_libs, r_code, data_csv, required, timeout_s, allowed_packages)
    except OSError as e:
        # round 2 F5: our temp folder, the script file or the environment failed (a full disk, an
        # antivirus lock) before or around the player's run: the harness's, never a scored 0
        return RResult(False, {}, "", "", error=f"harness_io_failed: {str(e)[:200]}", harness_fault=True)


def _run_in_tmp(binary, r_libs, r_code, data_csv, required, timeout_s, allowed_packages) -> RResult:
    with tempfile.TemporaryDirectory(prefix="arena-r-") as tmp:
        script = Path(tmp) / "player.R"
        script.write_text(r_code, encoding="utf-8")
        # Consult 2026-12-04 finding 1: the player's code gets its OWN copy of the dataset. Given
        # the shared fixture, it could delete or overwrite it, which made the control fail (the
        # record was excluded instead of scoring 0) and broke or falsified every later task.
        data_copy = Path(tmp) / "data" / Path(data_csv).name
        data_copy.parent.mkdir()
        shutil.copyfile(data_csv, data_copy)
        # The player's R is MODEL-WRITTEN code: it gets an allowlisted
        # environment, never ours (2026-09-27: `{**os.environ}` handed it the
        # private seed and the real profile). Imported lazily: this module may be
        # loaded with only its own directory on sys.path.
        from framework import hermetic
        env = hermetic.untrusted_code_env(Path(tmp), {
            "ARENA_DATA": str(data_copy),
            "ARENA_PLAYER_FILE": str(script),
            "ARENA_REQUIRED": ",".join(required or []),
            # R finds its user library through the profile the allowlist
            # replaces; without this, jsonlite/jmv/car vanish and every run
            # becomes a harness error.
            "R_LIBS": r_libs,
        })
        if allowed_packages is not None:
            env["ARENA_ALLOWED_PACKAGES"] = ",".join(allowed_packages)
        try:
            proc = subprocess.run(
                [binary, "--vanilla", str(HARVESTER)],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=timeout_s, cwd=tmp, env=env,
            )
        except subprocess.TimeoutExpired:
            return RResult(False, {}, "", "", error=f"{TIMEOUT_PREFIX}{timeout_s}s", harness_fault=True)
        except OSError as e:  # binary vanished, permission denied, ...
            return RResult(False, {}, "", "", error=f"spawn_failed: {e}", harness_fault=True)

    early = _extract_json(proc.stdout) if proc.returncode == 0 else None
    if HARNESS_READY not in (proc.stderr or "") and not (isinstance(early, dict) and "__arena_error__" in early):
        # round 2 F6: R stopped inside the harvester's own preamble (jsonlite missing from R_LIBS,
        # the data unreadable) before any player code ran. The preamble's own verdict on the
        # player's code (a package outside the allowed list) is an `__arena_error__`: the player's.
        return RResult(False, {}, proc.stdout, proc.stderr,
                       error=f"harness_preamble_failed_exit_{proc.returncode}", harness_fault=True)

    if proc.returncode != 0:
        return RResult(False, {}, proc.stdout, proc.stderr,
                       error=f"nonzero_exit_{proc.returncode}")

    stats = _extract_json(proc.stdout)
    if stats is None:
        # The harvester prints a JSON object unless the player's code stops it first
        # (`quit(status = 0)` mid-script, or a `sink()` that swallows the print), so this is
        # player-reachable and stays a player fault (tests/test_harness_faults.py).
        return RResult(False, {}, proc.stdout, proc.stderr, error="harvester_produced_no_output")

    # The harvester reports the player's own failure this way, so a broken
    # translation is distinguishable from a broken harness.
    if "__arena_error__" in stats:
        return RResult(False, {}, proc.stdout, proc.stderr,
                       error=str(stats["__arena_error__"])[:300])

    return RResult(True, stats, proc.stdout, proc.stderr)
