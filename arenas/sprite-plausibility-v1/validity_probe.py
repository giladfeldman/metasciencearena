"""Scoring-validity probe (framework/validity.py). Audit 2026-11-07; v2 literal rule 2026-11-08."""


def _rec(stat_id, flagged, kind, conf=1.0):
    return {"stat_id": stat_id, "flagged": flagged, "issue_kind": kind, "confidence": conf}


def oracle(env, gold):
    g = {r["stat_id"]: r for r in gold["records"]}
    return {"records": [_rec(s["stat_id"], g[s["stat_id"]]["flagged"], g[s["stat_id"]]["issue_kind"])
                        for s in env["input"]["statistics"]]}


def literal(env):
    """The v2 prompt's two rules, applied exactly as written (players/prompts/sprite_plausibility_v2.txt).

    h is half a unit in the last reported place. The mean is impossible when no value
    within h of it lies on the scale. Otherwise the SD is impossible when (sd - h)^2
    exceeds the largest sample variance n/(n-1)(hi - mu)(mu - lo) over the possible
    means mu; that product is concave in mu, so its maximum on [a, b] sits at the
    scale midpoint clipped to [a, b].
    """
    out = []
    for s in env["input"]["statistics"]:
        m, sd, lo, hi, n = s["mean"], s["sd"], s["scale_min"], s["scale_max"], s["n"]
        h = 0.5 * 10 ** (-s["decimals"])
        if m + h < lo or m - h > hi:
            out.append(_rec(s["stat_id"], True, "impossible_mean"))
            continue
        a, b = max(lo, m - h), min(hi, m + h)
        mu = min(max((lo + hi) / 2, a), b)
        bound = n / (n - 1) * (hi - mu) * (mu - lo)
        if max(sd - h, 0.0) ** 2 > bound:
            out.append(_rec(s["stat_id"], True, "impossible_sd"))
        else:
            out.append(_rec(s["stat_id"], False, None))
    return {"records": out}


def _reverse(a, e, g):
    a["records"].reverse()
    return a


def _omit_null_kind(a, e, g):
    for r in a["records"]:
        if r["issue_kind"] is None:
            del r["issue_kind"]
    return a


def _conf_as_p_flagged(a, e, g):
    """Same verdicts; confidence read as P(flagged), the schema's wording."""
    for r in a["records"]:
        r["confidence"] = 0.99 if r["flagged"] else 0.01
    return a


def _flip_one(a, e, g):
    a["records"][0]["flagged"] = not a["records"][0]["flagged"]
    a["records"][0]["issue_kind"] = "impossible_sd" if a["records"][0]["flagged"] else None
    return a


def _swap_kind(a, e, g):
    hit = False
    for r in a["records"]:
        if r["flagged"]:
            r["issue_kind"] = {"impossible_sd": "impossible_mean", "impossible_mean": "impossible_sd"}[r["issue_kind"]]
            hit = True
    return a if hit else None


def _kind_on_unflagged(a, e, g):
    hit = False
    for r in a["records"]:
        if not r["flagged"]:
            r["issue_kind"] = "impossible_sd"
            hit = True
    return a if hit else None


EQUIVALENT = {"reverse_order": _reverse, "omit_null_issue_kind": _omit_null_kind,
              "confidence_as_p_flagged": _conf_as_p_flagged}
#: An issue_kind on an UNFLAGGED record is not graded (README: the verdict is
#: `flagged`), so `_kind_on_unflagged` is kept as a function but is not a corruption.
CORRUPTIONS = {"flip_one_flag": _flip_one, "swap_issue_kind": _swap_kind}
KNOWN_DEFECTS: dict = {}   # d-052fb3 closed by task set v2 (2026-11-08)


def units(output):
    return {r["stat_id"]: bool(r.get("flagged")) for r in output.get("records", []) if "stat_id" in r}


def gold_units(gold):
    return {r["stat_id"]: bool(r["flagged"]) for r in gold["records"]}


def _flag_all(env, flagged):
    return {"records": [{"stat_id": s["stat_id"], "flagged": flagged,
                         "issue_kind": "impossible_sd" if flagged else None, "confidence": 0.5}
                        for s in env["input"]["statistics"]]}


TRIVIAL = {"flag_nothing": lambda e: _flag_all(e, False), "flag_everything": lambda e: _flag_all(e, True)}
UNGRADED = {"records.[].confidence": "confidence reported only as the Brier column (owner decision 2026-11-08)"}


def _flip_every_verdict(a, e, g):
    for r in a["records"]:
        r["flagged"] = not r["flagged"]
        r["issue_kind"] = "impossible_sd" if r["flagged"] else None
    return a


WRONG = {"every_verdict_flipped": _flip_every_verdict}
