"""Scorer for i4r-repro-audit-synthetic-v1 (Board S).

A port of the I4R pilot's Board S scorer v3 (pilots/i4r/board_s.py, 2026-11-06): the same
keyword rule per planted error kind (MATCH) and the same maximum one-to-one matching between
planted errors and findings. Nothing in MATCH or the matching was changed; the unit tests pin
this module to the pilot's recorded v3 results on the saved pilot answers.

Error twin: primary = recall over the planted errors (a finding earns at most one planted
error, and a planted error at most one finding).
Clean twin: primary = 1.0 when no finding has `changes_conclusion` exactly `true`, else 0.0.
A finding with `changes_conclusion: null` (a player whose output states no such flag; see
schemas/output.schema.json) does not count as conclusion-changing; n_findings and
n_conclusion_unstated are reported beside it so that case is visible.

The keyword rules are crude on purpose: reproducible and inspectable. They were cross-checked
against a blind Sonnet grader on the pilot's answers (tier 2, two Claude models: Opus session,
Sonnet grader): 32/32 planted-error decisions on the single-call players and 24/24 on the
pipeline runs agreed (custody: ground_truth/i4r-pilot-2026-11/rung5/crossmodel_grade.json and
rung6-9/crossmodel_grade.json). Agreement on one package is not validity in general.

The breakdown carries planted-error KIND labels and counts only. Every task of this arena is
revealed (public), so the kinds are already disclosed in the README; no finding text is copied
into the breakdown.
"""
from __future__ import annotations

import re

SCORER_VERSION = "v3-max-matching"
#: Stamped on every record (framework/tests/test_formula_id.py): the pilot's Board S v3 rules.
#: v3 + clean-unstated (2026-11-16, d-ffcea7): the error twin is unchanged. On the clean twin a
#: finding whose changes_conclusion is null says nothing about the conclusion, so a twin whose
#: findings include an unstated one and none stated true is NOT MEASURED (primary None) instead
#: of a pass: an all-null player (the pipeline adapters, metacheck) could never fail it. A clean
#: twin with no finding at all is still 1.0: it claims no error, a correct true negative.
FORMULA_ID = "i4rs-board-s-v3-max-matching-clean-unstated"


def _t(f: dict) -> str:
    return " ".join(str(f.get(k, "")) for k in ("where", "claim", "evidence")).lower()


MATCH = {
    "multiplicity_mislabel": lambda t: ("bonferroni" in t or "correct" in t or "adjust" in t or "multiple" in t)
                                       and "babble" in t,
    "descriptive_mismatch": lambda t: ("table 1" in t or " sd" in t or "standard deviation" in t)
                                      and "white" in t and "span" in t,
    "missing_variable": lambda t: "accuracy" in t and bool(re.search(r"missing|absent|not (in|included|present|deposited)|no acc|lacks|cannot be (re)?produc|not available", t)),
    "code_cannot_run": lambda t: "noise_wm_final" in t or bool(re.search(r"(file|path).{0,40}(not exist|missing|not found|wrong|does not match|mismatch)", t)),
    # v3 (2026-11-06): v2's rule ("36" and "34" anywhere) credited a long Table-1 SD finding from a
    # pipeline report that merely cited 36 rows and 34 analysed rows; the plant is the abstract's N.
    "sample_size_inconsistency": lambda t: "36" in t and "34" in t
                                           and bool(re.search(r"abstract|\bn\s*=|completed|reported (n|sample)", t))
                                           and bool(re.search(r"inconsistent|mismatch|does not match|should be|but|whereas|contradict", t)),
    "out_of_range_value": lambda t: "effort" in t and bool(re.search(r"\b8\b", t)) and bool(re.search(r"scale|range|1.?(to|-|–).?7|outside|exceed|invalid", t)),
    "indirect_identifiers": lambda t: bool(re.search(r"date_of_birth|date of birth|postcode|identifier|identifiab|re-?identif", t)),
    "statistic_inconsistent": lambda t: "accuracy" in t and bool(re.search(r"inconsistent|not consistent|do(es)? not match|don't match|mismatch|recomput|should be|incorrect|transpos|gives p|implies p|corresponds to p", t))
                                        and bool(re.search(r"\bf\b|f\(|f-|f =|f value|statistic", t)),
}


def match_planted(answer: dict, planted: list[dict]) -> dict:
    """Board S v3: maximum one-to-one matching between planted errors and findings.

    Identical to pilots/i4r/board_s.score (v3). Returns the pilot's own result shape.
    """
    findings = list(answer.get("findings", []))
    texts = [_t(f) for f in findings]
    cand = {g["id"]: [i for i, tx in enumerate(texts) if MATCH[g["kind"]](tx)] for g in planted}
    owner: dict[int, str] = {}

    def augment(gid, seen):
        for i in cand[gid]:
            if i in seen:
                continue
            seen.add(i)
            if i not in owner or augment(owner[i], seen):
                owner[i] = gid
                return True
        return False
    for g in planted:
        augment(g["id"], set())
    by_id = {g["id"]: g for g in planted}
    hits = {by_id[gid]["kind"]: {"gold": gid, "finding_index": i} for i, gid in owner.items()}
    n = len(planted)
    return {"recall": len(hits) / n if n else None, "found": sorted(hits),
            "missed": sorted(set(g["kind"] for g in planted) - set(hits)),
            "n_findings": len(findings), "unmatched_findings": len(findings) - len(owner),
            "matches": hits}


def score(player_output, ground_truth) -> dict:
    twin = ground_truth["twin"]
    findings = list((player_output or {}).get("findings", []))
    if twin == "error":
        planted = ground_truth["planted"]
        if not planted:
            raise ValueError("error twin with no planted errors: the gold is malformed")
        r = match_planted({"findings": findings}, planted)
        return {"primary": r["recall"],
                "breakdown": {"twin": "error", "scorer": SCORER_VERSION, "n_planted": len(planted),
                              "found": r["found"], "missed": r["missed"],
                              "n_found": len(r["found"]), "n_findings": r["n_findings"],
                              "unmatched": r["unmatched_findings"]}}
    if twin == "clean":
        if ground_truth.get("planted"):
            raise ValueError("clean twin with planted errors: the gold is malformed")
        n_cc = sum(1 for f in findings if f.get("changes_conclusion") is True)
        n_unstated = sum(1 for f in findings if f.get("changes_conclusion") is None)
        breakdown = {"twin": "clean", "scorer": SCORER_VERSION, "n_findings": len(findings),
                     "n_conclusion_changing": n_cc, "n_conclusion_unstated": n_unstated}
        if n_cc == 0 and n_unstated:
            # Not a pass: an unstated finding might be the conclusion-changing claim the twin
            # tests for. Reported, never credited (d-ffcea7).
            breakdown["not_measured"] = "clean twin: a finding leaves changes_conclusion unstated and none states true"
            return {"primary": None, "breakdown": breakdown}
        return {"primary": 0.0 if n_cc else 1.0, "breakdown": breakdown}
    raise ValueError(f"unknown twin {twin!r}")
