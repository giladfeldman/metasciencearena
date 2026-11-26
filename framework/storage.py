"""JSONL storage for run records, validated against the contract schema."""
from __future__ import annotations

import datetime
import json
import logging
import time
from pathlib import Path
from typing import Iterator

from jsonschema import Draft202012Validator

from framework.paths import schema_path

logger = logging.getLogger(__name__)

# Package data, not a checkout path — see framework/paths.py.
RUN_RECORD_SCHEMA_PATH = schema_path("run_record.schema.json")



def _replace_with_retry(src: Path, dest: Path, attempts: int = 10, wait_s: float = 1.0) -> None:
    """Path.replace, retried on PermissionError: on Windows a scanner or sync client can hold a just-written
    file open for a moment (WinError 32). Measured 2026-11-07: two runs died here, after their API calls were
    already paid for. Any other error, or the last attempt, raises."""
    for i in range(attempts):
        try:
            src.replace(dest)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(wait_s)

class RunRecordValidationError(Exception):
    pass


def _load_validator() -> Draft202012Validator:
    with RUN_RECORD_SCHEMA_PATH.open("r", encoding="utf-8") as f:
        return Draft202012Validator(json.load(f))


class RunRecordWriter:
    """Context manager that writes validated run records to a JSONL file.

    By default opens in APPEND mode (``overwrite=False``) — the historical
    behavior. Re-running a tournament with the same output path then SILENTLY
    DOUBLES every record, and downstream aggregation double-counts (the
    2026-06-07 operational trap, DR-0013). Two mitigations:

      * ``overwrite=True`` opens in 'w' mode, so a re-run replaces rather than
        appends (the ``framework run --overwrite`` CLI flag wires this).
      * In append mode, opening on a NON-EMPTY file logs a WARNING naming the
        path + existing size, so the doubling is at least visible.
    """

    def __init__(self, path: Path, *, overwrite: bool = False, same_answers: bool = False):
        self.path = path
        self.overwrite = overwrite
        # A RESCORE rewrites the SAME answers under a new scorer: the raw responses that
        # produced them still belong to the rewritten file, so the raw sidecars stay put.
        # Only a re-RUN (new answers) rotates them (d-818c10). The 2026-11-17 debt-100 i4r
        # rescore moved all 21 raw sidecars into _archive before this flag existed.
        self.same_answers = same_answers
        self._validator = _load_validator()
        self._fh = None

    def __enter__(self) -> "RunRecordWriter":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.overwrite:
            self._preserve_existing()
            self._fh = self.path.open("w", encoding="utf-8")
        else:
            if self.path.exists() and self.path.stat().st_size > 0:
                logger.warning(
                    "Appending run records to a non-empty file (%s, %d bytes) — "
                    "records will be ADDED, not replaced. Pass overwrite=True "
                    "(or `framework run --overwrite`) to replace instead.",
                    self.path, self.path.stat().st_size,
                )
            self._fh = self.path.open("a", encoding="utf-8")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None

    def _preserve_existing(self) -> None:
        """Move an existing non-empty run file aside before ``overwrite`` truncates it.

        ``overwrite=True`` used to open 'w' directly, destroying the previous records
        with no copy anywhere but git — and only if they had been committed. On
        2026-08-22 an in-place rescore moved a published mean from 0.3980 to 0.3887
        and the only surviving original was a blob in history; had that run been
        uncommitted, the numbers a leaderboard row was computed from would simply
        have ceased to exist.

        So the previous file is RENAMED into ``_archive/<date>-replaced/`` rather than
        truncated. This is deliberately not optional and not behind a flag: the caller
        asked to replace the CONTENTS of a path, which is not the same as asking to
        destroy the evidence that used to be there, and no caller has ever wanted the
        second thing.

        A same-day second replacement gets a ``.1``, ``.2`` suffix rather than
        clobbering the first — the whole point is that nothing here is ever overwritten.
        """
        if not self.path.exists() or self.path.stat().st_size == 0:
            return
        stamp = datetime.date.today().isoformat()
        dest_dir = self.path.parent / "_archive" / f"{stamp}-replaced"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / self.path.name
        n = 0
        while dest.exists():
            n += 1
            dest = dest_dir / f"{self.path.name}.{n}"
        _replace_with_retry(self.path, dest)
        logger.warning(
            "overwrite=True on a non-empty run file: preserved %d bytes as %s "
            "before replacing %s", dest.stat().st_size, dest, self.path)
        if not self.same_answers:
            self._rotate_raw_sidecars(dest.name, stamp)

    def _rotate_raw_sidecars(self, archived_name: str, stamp: str) -> None:
        """Move the run file's raw-response sidecars aside with it (d-818c10, d-3e4b98).

        The sidecar is named after the run file and opened for APPEND, so after an
        overwrite the new run's raw lines used to land in the same file as the replaced
        run's. The public one moves into the same ``_archive/<date>-replaced/`` folder
        as the run file, named as ``raw_sidecar_path`` names it for the ARCHIVED run file,
        so the pair is still found together; the held-out one in article custody moves
        into a ``_archive/<date>-replaced/`` folder beside it, never into the project.
        A sidecar that cannot be moved is logged, never a reason to lose the run file.
        """
        from framework import run_env

        parts = self.path.parts
        arena_id = parts[-4] if len(parts) >= 4 and parts[-3] == "runs" else None
        sides = [run_env.raw_sidecar_path(self.path, held_out=False, arena_id=arena_id or "")]
        if arena_id:
            try:
                sides.append(run_env.raw_sidecar_path(self.path, held_out=True, arena_id=arena_id))
            except RuntimeError:
                pass  # no ARTICLE_REPOSITORY: nothing in custody to rotate here
        for side in sides:
            if not side.exists():
                continue
            target_dir = side.parent / "_archive" / f"{stamp}-replaced"
            target_dir.mkdir(parents=True, exist_ok=True)
            base = archived_name.removesuffix(".jsonl") + ".raw.jsonl.gz"
            target = target_dir / base
            n = 0
            while target.exists():
                n += 1
                target = target_dir / f"{base}.{n}"
            try:
                _replace_with_retry(side, target)
                logger.warning("overwrite=True: moved raw sidecar %s to %s", side.name, target)
            except OSError as exc:
                logger.error("could not rotate raw sidecar %s (%s); new raw lines will append "
                             "to the replaced run's", side, exc)

    def append(self, record: dict) -> None:
        check_record(record, self._validator)
        if self._fh is None:
            raise RuntimeError("RunRecordWriter not opened (use 'with')")
        self._fh.write(json.dumps(record, sort_keys=True) + "\n")
        # Flush after every record so a crash, kill, or full disk loses at most
        # the in-flight record rather than the entire 8 KB write buffer. Cheap
        # at ~tens-of-records/second; vital for long LLM player runs.
        self._fh.flush()


def check_record(record: dict, validator=None) -> None:
    """Every check `RunRecordWriter.append` makes, callable before any file is touched.

    A caller that rewrites several files (scripts/rescore_formula.py) runs this over
    every record first, so a record that would fail never leaves an archived file behind
    an empty or partial replacement (tier-3 consult 2026-11-08).
    """
    validator = validator or _load_validator()
    errors = sorted(validator.iter_errors(record), key=lambda e: e.path)
    if errors:
        raise RunRecordValidationError("; ".join(e.message for e in errors))
    # DIRECTIVE (schema v12): a new record without an env_sha is rejected.
    # Records of an older shape (a rescore rewriting history) predate the
    # field and pass; anything claiming v12+ must name its run environment.
    if (record.get("schema_version") or 0) >= 12 and not record.get("env_sha"):
        raise RunRecordValidationError(
            "schema v12+ record has no env_sha: every run record must name its run "
            "environment (run_env/envs/<env_sha>.json)")
    if (record.get("schema_version") or 0) >= 12:
        from framework import run_env
        if not (run_env.store_root() / "envs" / f"{record['env_sha']}.json").exists():
            raise RunRecordValidationError(
                f"env_sha {str(record['env_sha'])[:12]} names no stored env "
                "(run_env/envs/<env_sha>.json): a hash with no record behind it is not provenance")


def _parse_line(line: str, path: Path, lineno: int) -> dict | None:
    """Parse one JSONL line, tolerating a single torn trailing record.

    `append` flushes per record, so a killed run can still leave ONE partially
    written line (observed 2026-08-03: a tournament interrupted mid-write left a
    fragment that made the whole 12-record file unparseable). A torn line is
    unrecoverable data, but it must not poison every valid record beside it —
    losing a whole tournament to one truncated write is far worse than dropping
    the fragment.

    Logged at WARNING rather than swallowed, so a corrupt file is visible rather
    than silently shortening a leaderboard.
    """
    try:
        return json.loads(line)
    except json.JSONDecodeError as e:
        logger.warning("%s:%d: skipping unparseable run record (%s): %.80r",
                       path, lineno, e, line)
        return None


def read_records(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    out = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if line:
                rec = _parse_line(line, path, lineno)
                if rec is not None:
                    out.append(rec)
    return out


def iter_records(path: Path) -> Iterator[dict]:
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if line:
                rec = _parse_line(line, path, lineno)
                if rec is not None:
                    yield rec
