"""Scoring-validity probe (framework/validity.py). Audit 2026-11-08."""


def oracle(env, gold):
    g = {r["target"]: r["issue_kind"] for r in gold["records"]}
    return {"records": [{"target": t, "flagged": g.get(t) is not None, "issue_kind": g.get(t), "confidence": 1.0}
                        for t in env["input"]["targets"]]}


def _reverse(a, e, g):
    a["records"].reverse()
    return a


def _omit_clean(a, e, g):
    a["records"] = [r for r in a["records"] if r["flagged"]]
    return a


def _flag_everything(a, e, g):
    for r in a["records"]:
        if not r["flagged"]:
            r["flagged"], r["issue_kind"] = True, "broken_link"
    return a


def _phantom(a, e, g):
    a["records"].append({"target": "no-such-file.R", "flagged": True, "issue_kind": "missing_file_load",
                         "confidence": 1.0})
    return a


EQUIVALENT = {"reverse_order": _reverse, "omit_clean_records": _omit_clean}
CORRUPTIONS = {"flag_everything": _flag_everything, "flag_a_phantom_target": _phantom}
KNOWN_DEFECTS: dict = {}


def units(output):
    return {r["target"]: bool(r.get("flagged")) for r in output.get("records", []) if "target" in r}


def gold_units(gold):
    return {r["target"]: r["issue_kind"] is not None for r in gold["records"]}


UNGRADED = {"records.[].evidence": "d-048b7a",
            "records.[].confidence": "confidence reported only as the Brier column (owner decision 2026-11-08; d-76d165)"}
