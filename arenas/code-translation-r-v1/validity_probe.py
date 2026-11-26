"""Scoring-validity probe (framework/validity.py) for task set v2 (d-833964, d-fbbeec; 2026-11-12).

Every check EXECUTES R through the real scorer (needs a local Rscript). The oracle is the
arena's reference translation (reference_r_v2/<analysis>.<lang>.R where present, else
reference_r/<analysis>.R), the same file tests/test_v2_source_language_gold.py scores.

The source-blind strategies are real R programs that never read the task's source: they
print the same statistics whatever script they are given. Measured 2026-11-12 on the 18
revealed tasks: T1 descriptives 0.1111 (Sol's estimate), T1+T9 descriptives 0.2222 (Argon's),
and all nine reference analyses run back to back 0.9167 (16/18 tasks at 1.0): the arena does
not yet test translation (d-0acf3e).
"""
from __future__ import annotations

import json
from pathlib import Path

TASK_SET = "v2"
ARENA = Path(__file__).resolve().parent
REF1 = ARENA / "source_scripts" / "reference_r"
REF2 = ARENA / "source_scripts" / "reference_r_v2"
#: The revealed split is the fixed 9-analysis x 2-language matrix; the seed changes only the
#: task id (generator.generate), so other public draws repeat the same tasks.
MULTI_SEED = "the revealed split is a fixed matrix; the seed changes only the task id"


def _analysis_lang(env):
    tid = env["task_id"]  # xlat-v2-<analysis>-<lang>-s<seed>
    body = tid[len("xlat-v2-"):].rsplit("-s", 1)[0]
    analysis, lang = body.rsplit("-", 1)
    return analysis, lang


def _reference(analysis: str, lang: str) -> str:
    own = REF2 / f"{analysis}.{lang}.R"
    return (own if own.exists() else REF1 / f"{analysis}.R").read_text(encoding="utf-8")


def oracle(env, gold):
    return {"r_code": _reference(*_analysis_lang(env))}


def _source_blind(files: list[Path]) -> str:
    """One fixed R program: run each reference analysis, keep the last JSON line each prints,
    merge them (first value wins) and print the union. Identical for every task."""
    parts = ["library(jsonlite)", ".acc <- list()"]
    for f in files:
        code = f.read_text(encoding="utf-8")
        parts.append(".o <- capture.output(local({\n" + code + "\n}))")
        parts.append(".j <- tryCatch(fromJSON(tail(.o[nzchar(trimws(.o))], 1)), error = function(e) list())")
        parts.append("for (.n in names(.j)) if (is.null(.acc[[.n]])) .acc[[.n]] <- .j[[.n]]")
    parts.append("cat(toJSON(.acc, auto_unbox = TRUE, digits = 10))")
    return "\n".join(parts) + "\n"


def _all_reference_files() -> list[Path]:
    return sorted(REF1.glob("*.R"))


TRIVIAL = {
    "print_nothing": lambda env: {"r_code": "cat('{}')\n"},
    "t1_descriptives_only": lambda env: {"r_code": _source_blind([REF1 / "descriptives.R"])},
    "all_reference_analyses": lambda env: {"r_code": _source_blind(_all_reference_files())},
}


def _wrong_first_statistic(a, e, g):
    req = g.get("required_statistics") or []
    if not req:
        return None
    a["r_code"] += "\ncat('\n" + json.dumps({req[0]: -987654.321}) + "\n')\n"
    return a


def _trailing_comment(a, e, g):
    a["r_code"] += "\n# a comment changes nothing\n"
    return a


def _print_nothing(a, e, g):
    return {"r_code": "cat('{}')\n"}


EQUIVALENT = {"trailing_comment": _trailing_comment}
CORRUPTIONS = {"one_statistic_wrong": _wrong_first_statistic}
WRONG = {"print_nothing": _print_nothing}

KNOWN_DEFECTS = {
    # A fixed program that never reads the source scores 0.9167 (d-0acf3e): one dataset,
    # nine fixed analyses, statistic names that nearly identify the analysis.
    "trivial:all_reference_analyses": "d-0acf3e",
    # The framework's identifier_shortcut check passes (measured 2026-11-12): it looks for an
    # input identifier that predicts the key; the leak here is the fixed analysis set, which
    # only the source-blind TRIVIAL program above measures.
}

UNGRADED = {"confidence": "reported, never scored (schema: optional; deterministic tools report 1.0)"}
