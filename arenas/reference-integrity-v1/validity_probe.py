"""Scoring-validity probe (framework/validity.py). Audit 2026-11-07."""


def oracle(env, gold):
    return {"records": [{"reference_id": r["reference_id"], "flagged": r["flagged"], "issue_kind": r["issue_kind"],
                         "confidence": 1.0} for r in gold["references"]]}


def _reverse(a, e, g):
    a["records"].reverse()
    return a


def _omit_clean(a, e, g):
    a["records"] = [r for r in a["records"] if r["flagged"]]
    return a


def _conf_as_p_flagged(a, e, g):
    for r in a["records"]:
        r["confidence"] = 0.95 if r["flagged"] else 0.05
    return a


def _flip(a, e, g):
    for r in a["records"]:
        r["flagged"] = not r["flagged"]
        r["issue_kind"] = "retracted" if r["flagged"] else None
    return a


def _wrong_kind(a, e, g):
    hit = False
    for r in a["records"]:
        if r["flagged"]:
            r["issue_kind"], hit = ("invalid_doi" if r["issue_kind"] != "invalid_doi" else "retracted"), True
    return a if hit else None


def _phantom_flag(a, e, g):
    a["records"].append({"reference_id": "no-such-reference", "flagged": True, "issue_kind": "retracted",
                         "confidence": 1.0})
    return a


EQUIVALENT = {"reverse_order": _reverse, "omit_clean_records": _omit_clean,
              "confidence_as_p_flagged": _conf_as_p_flagged}
CORRUPTIONS = {"flip_all": _flip, "wrong_kind": _wrong_kind, "flag_a_phantom_reference": _phantom_flag}


def _constant(flag):
    """A no-effort answer (env only): every listed reference gets the same verdict, a flagged one
    the fixed kind `retracted`; dangling markers are not reported. Measured 2026-11-28 (mean over
    the 25 revealed tasks): v1 all_clean 0.240, flag_all 0.034, coin 0.057; v2 0.240, 0.029, 0.029;
    v3 0.240, 0.026, 0.036."""
    def fn(env):
        r = __import__("random").Random(env["task_id"])
        recs = []
        for ref in env["input"]["references"]:
            f = flag(r)
            recs.append({"reference_id": ref["reference_id"], "flagged": f,
                         "issue_kind": "retracted" if f else None, "confidence": 0.5})
        return {"records": recs}
    return fn


#: No-effort strategies (d-b4d75d). framework/tests/test_scoring_validity.py holds each to the 0.6
#: ceiling; arenas/reference-integrity-v1/tests/test_probe_trivial.py to 0.35 on v1, v2 and v3.
TRIVIAL = {"all_clean": _constant(lambda r: False),
           "flag_all": _constant(lambda r: True),
           "coin": _constant(lambda r: r.random() < 0.5)}
KNOWN_DEFECTS: dict = {}


def units(output):
    return {r["reference_id"]: bool(r.get("flagged")) for r in output.get("records", []) if "reference_id" in r}


def gold_units(gold):
    return {r["reference_id"]: bool(r["flagged"]) for r in gold["references"]}


UNGRADED = {"records.[].confidence": "confidence reported only as the Brier column (owner decision 2026-11-08; d-76d165)"}
