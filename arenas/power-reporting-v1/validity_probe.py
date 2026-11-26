"""Scoring-validity probe (framework/validity.py). Audit 2026-11-07; v3 scorer 2026-11-08."""
import re


def oracle(env, gold):
    return {"has_power_analysis": gold["has_power_analysis"], "kind": gold["kind"],
            "fields": dict(gold["fields"]), "confidence": 1.0}


def _field(name, rewrite):
    def fn(a, e, g):
        v = a["fields"].get(name)
        new = rewrite(v) if v is not None else None
        if new is None or new == v:
            return None
        a["fields"][name] = new
        return a
    return fn


def _leading_zero(v):
    return "0" + v if re.fullmatch(r"\.\d+", v) else None


def _percent(v):
    return f"{round(float(v) * 100)}%" if re.fullmatch(r"\.\d+", v) else None


def _bare_number(v):
    """'a total of 64 participants' -> '64': the prompt asks to extract the sample, not to copy a phrase."""
    nums = re.findall(r"\d+", v)
    return nums[0] if len(nums) == 1 and nums[0] != v else None


def _wrong_value(v):
    return "zzz"


def _wrong_kind(a, e, g):
    if not g["has_power_analysis"]:
        return None
    a["kind"] = {"apriori": "posthoc", "posthoc": "apriori", "sensitivity": "apriori"}[a["kind"]]
    return a


def _strip_article(v):
    for art in ("a ", "an ", "the "):
        if v.lower().startswith(art):
            return v[len(art):]
    return None


def _effect_bare_pair(v):
    """'a medium effect (d = 0.50)' -> 'd = 0.50'."""
    m = re.search(r"\b([dfr]) = (\.?\d[\d.]*)", v)
    return f"{m.group(1)} = {m.group(2)}" if m and m.group(0) != v else None


def _hedged(a, e, g):
    a["confidence"] = 0.6
    return a


def _no_pa_extracts_named_test(a, e, g):
    """A no-power excerpt that names its test may be extracted from (prompt: 'extract the fields the text reports')."""
    if g["has_power_analysis"]:
        return None
    a["fields"] = {"test": "a test the excerpt names"}
    return a


def _no_verdict(a, e, g):
    a.pop("has_power_analysis")
    return a


EQUIVALENT = {"power_leading_zero": _field("power", _leading_zero),
              "power_as_percent": _field("power", _percent),
              "sample_as_number": _field("sample", _bare_number),
              "test_without_article": _field("test", _strip_article),
              "software_without_article": _field("software", _strip_article),
              "effect_size_as_metric_and_value": _field("effect_size", _effect_bare_pair),
              "hedged_confidence": _hedged, "no_pa_fields_not_graded": _no_pa_extracts_named_test}
# Not EQUIVALENT: a missing confidence or a quoted boolean breaks the output schema the prompt
# states (confidence REQUIRED, JSON booleans), so the site scores it 0 before the scorer runs.
CORRUPTIONS = {"power_wrong": _field("power", _wrong_value), "sample_wrong": _field("sample", _wrong_value),
               "wrong_kind": _wrong_kind, "no_verdict": _no_verdict}
KNOWN_DEFECTS: dict = {}

_FIELDS = ("test", "sample", "alpha", "power", "effect_size", "software")


def units(output):
    """Per task: the detection call, the kind, and whether each field is reported (presence, not wording)."""
    f = output.get("fields") or {}
    u = {"has_power_analysis": bool(output.get("has_power_analysis")), "kind": output.get("kind")}
    u.update({f"reports:{k}": k in f for k in _FIELDS})
    return u


def gold_units(gold):
    u = {"has_power_analysis": bool(gold["has_power_analysis"]), "kind": gold["kind"]}
    u.update({f"reports:{k}": k in gold["fields"] for k in _FIELDS})
    return u



def _flip_detection(a, e, g):
    """The wrong detection call, with nothing else claimed (no kind, no fields)."""
    return {"has_power_analysis": not a["has_power_analysis"], "kind": None, "fields": {}, "confidence": 1.0}


#: Per task, not on the mean: v3 paid this answer 2/3 on every excerpt WITHOUT a power
#: analysis (kind and fields were 1.0 whatever the verdict). Found 2026-11-08.
WRONG = {"detection_flipped": _flip_detection}

TRIVIAL = {"yes_extract_nothing": lambda e: {"has_power_analysis": True, "kind": None, "fields": {}, "confidence": 0.5},
           "always_no": lambda e: {"has_power_analysis": False, "kind": None, "fields": {}, "confidence": 0.5}}
UNGRADED = {"confidence": "confidence reported only as the Brier column (owner decision 2026-11-08)"}


def _keyword_cue(env):
    """A power analysis iff the text says "power"; a priori; no fields extracted."""
    has = "power" in env["input"]["text"].lower()
    return {"has_power_analysis": has, "kind": "apriori" if has else None, "fields": {}, "confidence": 0.9}


CUES = {"power_keyword": _keyword_cue}
