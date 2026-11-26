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
KNOWN_DEFECTS: dict = {}


def units(output):
    return {r["reference_id"]: bool(r.get("flagged")) for r in output.get("records", []) if "reference_id" in r}


def gold_units(gold):
    return {r["reference_id"]: bool(r["flagged"]) for r in gold["references"]}


UNGRADED = {"records.[].confidence": "confidence reported only as the Brier column (owner decision 2026-11-08; d-76d165)"}
