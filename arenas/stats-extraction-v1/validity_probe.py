"""Scoring-validity probe (framework/validity.py) for task set v7 (d-833964, 2026-11-12).

Task sets v1-v6 are scored by the v3 formula and are not probed here; v7 is the first set
whose key is checked against the v2 prompt (tests/test_task_set_v7.py) and the only one
any new pass bar covers.
"""
from __future__ import annotations

import re

TASK_SET = "v7"


def oracle(env, gold):
    text = env["input"]["text"]
    out = []
    for it in gold["items"]:
        s = it["span"]
        out.append({"span": {"text": text[s["char_start"]:s["char_end"]], "char_start": s["char_start"],
                             "char_end": s["char_end"]},
                    "kind": it["kind"], "fields": {k: v for k, v in it["fields"].items() if v is not None},
                    "confidence": 1.0, "verdict": it["expected_verdict"]})
    return {"extractions": out, "player_strategy_notes": ""}


_BRK = re.compile(r"[.!?](?:\s|$)|\n")


def _sentence_quotes(a, e, g):
    """The prompt allows quoting the whole sentence that holds the value."""
    text = e["input"]["text"]
    for x in a["extractions"]:
        s0, s1 = x["span"]["char_start"], x["span"]["char_end"]
        starts = [m.end() for m in _BRK.finditer(text[:s0])]
        m = _BRK.search(text, s1)
        q0, q1 = (starts[-1] if starts else 0), (m.end() if m else len(text))
        x["span"] = {"text": text[q0:q1], "char_start": q0, "char_end": q1}
    return a if a["extractions"] else None


def _reverse(a, e, g):
    if len(a["extractions"]) < 2:
        return None
    a["extractions"].reverse()
    return a


def _first(a, g, pred):
    for x, it in zip(a["extractions"], g["items"]):
        if pred(it):
            return x
    return None


def _flip_verdict(a, e, g):
    x = _first(a, g, lambda it: it.get("checkable") and it["expected_verdict"] == "ok")
    if x is None:
        return None
    x["verdict"] = "inconsistent"
    return a


def _misread_value(a, e, g):
    x = _first(a, g, lambda it: isinstance(it["fields"].get("value"), (int, float)))
    if x is None:
        return None
    x["fields"]["value"] = x["fields"]["value"] + 0.5
    return a


def _drop_first(a, e, g):
    if not a["extractions"]:
        return None
    a["extractions"].pop(0)
    return a


def _quote_whole_input(a, e, g):
    """Locates nothing: every item quotes the entire passage (a quote must sit in one sentence)."""
    text = e["input"]["text"]
    if not a["extractions"] or not re.search(r"[.!?]\s", text.rstrip()):
        # One sentence (a line wrap is not a sentence break): the whole input IS the
        # sentence, which the prompt allows a quote to be.
        return None
    for x in a["extractions"]:
        x["span"] = {"text": text, "char_start": 0, "char_end": len(text)}
    return a


def _one_char_unverifiable_answer(env):
    text = env["input"]["text"].lstrip()
    return {"extractions": [{"span": {"text": text[0], "char_start": 0, "char_end": 1}, "kind": "nhst_stat",
                             "fields": {}, "confidence": 1.0, "verdict": "unverifiable"}],
            "player_strategy_notes": ""}


def _one_char_unverifiable(a, e, g):
    """The 2026-11-12 shortcut (consult r1 Sol #2, Argon #1): verification 1.0, primary 0."""
    return _one_char_unverifiable_answer(e)


EQUIVALENT = {"reverse_order": _reverse, "sentence_quotes": _sentence_quotes}
CORRUPTIONS = {"flip_one_verdict": _flip_verdict, "misread_one_value": _misread_value,
               "drop_an_extraction": _drop_first}
WRONG = {"quote_the_whole_input": _quote_whole_input, "one_char_unverifiable": _one_char_unverifiable}
TRIVIAL = {"extract_nothing": lambda env: {"extractions": [], "player_strategy_notes": ""},
           "one_char_unverifiable": _one_char_unverifiable_answer}

UNGRADED = {
    "extractions.[].confidence": "calibration is reported, not in the composite (scorer docstring; 2026-08-22)",
    "player_strategy_notes": "free text for the reader; never scored",
    "extractions.[].rationale": "optional free text (the v2 prompt: 'one short clause; optional'); never scored",
    "extractions.[].flagged_suspicious": "deprecated; the v7 scorer reads `verdict` (prompt v2 line 18)",
    "extractions.[].span.char_end": "v7 locates a quote by its text in the input; offsets only choose among repeated occurrences",
    "extractions.[].fields": "the schema declares the object without properties; its leaves (value, df1, p, ...) are each graded",
}
