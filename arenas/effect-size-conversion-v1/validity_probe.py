"""Scoring-validity probe (framework/validity.py). Audit 2026-11-08."""


def oracle(env, gold):
    return {"converted": gold["converted"], "confidence": 1.0}


def _round2(a, e, g):
    a["converted"] = round(a["converted"], 2)
    return a


def _factor(k):
    def fn(a, e, g):
        a["converted"] = a["converted"] * k
        a["confidence"] = 0.0
        return a
    return fn


def _no_conversion(a, e, g):
    """Return the input value unconverted - not an answer to the question asked."""
    if abs(e["input"]["value"] - g["converted"]) <= max(0.05, 0.1 * abs(g["converted"])):
        return None  # the identity happens to be near the answer; not a wrong answer here
    a["converted"], a["confidence"] = e["input"]["value"], 0.0
    return a


def _off_by_tenth(a, e, g):
    a["converted"] = a["converted"] + 0.1
    return a


def _missing(a, e, g):
    a.pop("converted")
    return a


# Not EQUIVALENT: a missing confidence or a quoted boolean breaks the output schema the prompt
# states (confidence REQUIRED, JSON booleans), so the site scores it 0 before the scorer runs.
EQUIVALENT = {"rounded_to_2dp": _round2}
CORRUPTIONS = {"off_by_0_1": _off_by_tenth}
WRONG = {"half_the_answer": _factor(0.5), "double_the_answer": _factor(2.0), "input_unconverted": _no_conversion,
         "no_answer": _missing}
WRONG_CEILING = 0.1
KNOWN_DEFECTS: dict = {}


TRIVIAL = {"echo_the_input": lambda e: {"converted": e["input"]["value"], "confidence": 0.5},
           "zero": lambda e: {"converted": 0.0, "confidence": 0.5}}
UNGRADED = {"confidence": "confidence reported only as the Brier column (owner decision 2026-11-08)",
            "formula": "optional working, not scored (the prompt asks for no formula)",
            "note": "optional free text, not scored"}
