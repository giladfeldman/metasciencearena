"""The one way to call an arena scorer (d-b37565, 2026-11-12; schema gate d-7989df, 2026-11-28).

A scorer used to see only ``(player_output, ground_truth)``. That cannot tell WHERE a quoted
phrase sits in the task input, so a quote of the same words at another place, or of the whole
input, was credited (significance-language, reporting-completeness). A scorer that needs the
input now declares a keyword parameter ``envelope``:

    def score(player_output, ground_truth, *, envelope=None): ...

and refuses (raises) when it is not given - it never silently falls back to a text-only rule.
Every caller goes through :func:`score_task`, which passes the task envelope to such a scorer
and calls every other scorer exactly as before.

THE SCHEMA GATE (d-7989df / d-b4eb14 / d-863839). The runner validates every answer against
the arena's output schema and records a refused one as ``output_schema_violation`` with
primary 0.0. Every other caller (tests, contributor triage, ``verify_records``, the attack
library, arena tools) used to call the scorer straight away, and a scorer handed ``{}``,
``None`` or prose gives whatever its abstain branch gives: an empty object scored .375 on
GRIM, .40 on SPRITE, .857 on the reporting checklist, and F1 1.0 on clean code-paper tasks.
:func:`score_task` now applies the runner's gate itself, so a non-answer earns nothing on any
path that scores through here. The gate is the same one the runner applies (same schema
file, same error text), so a path that gates twice gives the same answer as one that gates
once. ``validator`` lets a caller that already holds the validator (runner, rescore) pass it.
"""
from __future__ import annotations

import functools
import inspect
import json
from pathlib import Path

#: The error-text prefix the runner writes for a refused answer (runner._play_one). Kept
#: identical so report.py, build-data.mjs and rescore classify both the same way.
SCHEMA_VIOLATION = "output_schema_violation"


class SchemaUnavailable(LookupError):
    """The scorer's arena has no output schema to gate on: refuse rather than score ungated."""


def wants_envelope(scorer) -> bool:
    """True when the scorer module's ``score`` declares an ``envelope`` parameter."""
    fn = getattr(scorer, "score", None)
    if fn is None:
        return False
    try:
        return "envelope" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _arena_dir_of(scorer) -> Path:
    f = getattr(scorer, "__file__", None)
    if not f:
        raise SchemaUnavailable(
            f"{scorer!r} has no __file__, so its arena's output schema cannot be found; pass "
            "validator= (an output-schema validator) to score_task")
    return Path(f).resolve().parent


def schema_path_for(arena_dir: Path, task_set_version: str | None) -> Path:
    """Same rule as ``framework.discovery.output_schema_path_for`` (per-version schema first)."""
    if task_set_version:
        per = arena_dir / "schemas" / str(task_set_version) / "output.schema.json"
        if per.is_file():
            return per
    whole = arena_dir / "schemas" / "output.schema.json"
    if not whole.is_file():
        raise SchemaUnavailable(f"no output schema at {whole.as_posix()}")
    return whole


def _current_task_set(arena_dir: Path) -> str | None:
    manifest = arena_dir / "arena.yaml"
    if not manifest.is_file():
        return None
    from framework.discovery import load_arena, resolve_task_set_version
    return resolve_task_set_version(load_arena(arena_dir)["manifest"])


@functools.lru_cache(maxsize=256)
def _validator_at(schema_path: str, mtime_ns: int):
    from jsonschema import Draft202012Validator
    return Draft202012Validator(json.loads(Path(schema_path).read_text(encoding="utf-8")))


def output_validator(scorer, envelope=None, task_set_version: str | None = None):
    """The validator the runner would use for this scorer's arena and the envelope's task set."""
    arena_dir = _arena_dir_of(scorer)
    ts = task_set_version or ((envelope or {}).get("task_set_version") if isinstance(envelope, dict) else None)
    if not ts:
        ts = _current_task_set(arena_dir)
    p = schema_path_for(arena_dir, ts)
    return _validator_at(str(p), p.stat().st_mtime_ns)


def schema_rejection(validator, player_output) -> dict | None:
    """The runner's refusal score for an answer the schema refuses, else None."""
    errs = sorted(validator.iter_errors(player_output), key=lambda e: list(e.path))
    if not errs:
        return None
    return {"primary": 0.0,
            "breakdown": {"error": f"{SCHEMA_VIOLATION}: " + "; ".join(e.message for e in errs)}}


def score_task(scorer, player_output, ground_truth, envelope=None, *, validator=None) -> dict:
    """Score one answer. ``envelope`` is the task envelope the player saw (its ``input``).

    An answer the arena's output schema refuses (a non-answer: None, prose, ``{}`` where the
    schema requires fields) is never handed to the scorer: it gets the runner's refusal,
    primary 0.0 with ``breakdown.error`` = ``output_schema_violation: ...``.
    """
    v = validator if validator is not None else output_validator(scorer, envelope)
    refused = schema_rejection(v, player_output)
    if refused is not None:
        return refused
    if wants_envelope(scorer):
        return scorer.score(player_output, ground_truth, envelope=envelope)
    return scorer.score(player_output, ground_truth)


def input_text(envelope) -> str:
    """The task's input text, or raise: a scorer that locates quotes cannot work without it."""
    text = ((envelope or {}).get("input") or {}).get("text") if isinstance(envelope, dict) else None
    if not isinstance(text, str) or not text:
        raise ValueError("this scorer locates quoted phrases in the task input and needs the task "
                         "envelope (call framework.scoring.dispatch.score_task with the envelope)")
    return text
