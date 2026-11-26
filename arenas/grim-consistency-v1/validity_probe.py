"""Scoring-validity probe (framework/validity.py). Audit 2026-11-08; v2 scorer 2026-11-08.

`literal` applies the prompt's own arithmetic and nothing else: a mean is possible when
some integer total in [n*scale_min, n*scale_max] gives total/n that rounds to the
reported mean at the reported decimals; a percentage when some integer count k in
[0, n] gives 100*k/n that rounds to it. The prompt names no rounding convention, so an
exact half may round up or down (scrutiny's default ``rounding = "up_or_down"``) and the
literal player flags only values impossible under both. Independent check, run
2026-11-08: R scrutiny 0.6 grim() agreed with the key on 2,496/2,496 statistics over
public seeds 0-25.
"""
from decimal import ROUND_HALF_DOWN, ROUND_HALF_UP, Decimal


def oracle(env, gold):
    return {"records": [{"stat_id": r["stat_id"], "flagged": r["flagged"], "issue_kind": r["issue_kind"],
                         "confidence": 1.0} for r in gold["records"]]}


def _rounds_to(x: Decimal, reported, decimals: int) -> bool:
    q = Decimal(1).scaleb(-decimals)
    target = Decimal(str(reported)).quantize(q)
    return any(x.quantize(q, rounding=r) == target for r in (ROUND_HALF_UP, ROUND_HALF_DOWN))


def _possible(s) -> bool:
    n, dec = int(s["n"]), int(s["decimals"])
    if s["stat_type"] == "mean":
        lo, hi = int(s["scale_min"]) * n, int(s["scale_max"]) * n
        return any(_rounds_to(Decimal(t) / Decimal(n), s["mean"], dec) for t in range(lo, hi + 1))
    return any(_rounds_to(Decimal(100 * k) / Decimal(n), s["percent"], dec) for k in range(n + 1))


def literal(env):
    out = []
    for s in env["input"]["statistics"]:
        bad = not _possible(s)
        kind = ("grim_inconsistent" if s["stat_type"] == "mean" else "grim_percent_inconsistent") if bad else None
        out.append({"stat_id": s["stat_id"], "flagged": bad, "issue_kind": kind, "confidence": 1.0})
    return {"records": out}


def _reverse(a, e, g):
    a["records"].reverse()
    return a


def _conf_as_p_flagged(a, e, g):
    for r in a["records"]:
        r["confidence"] = 0.95 if r["flagged"] else 0.05
    return a


def _flip_all(a, e, g):
    for r in a["records"]:
        r["flagged"] = not r["flagged"]
        r["issue_kind"] = None if not r["flagged"] else "grim_inconsistent"
    return a


def _phantom_flag(a, e, g):
    a["records"].append({"stat_id": "phantom__s99", "flagged": True, "issue_kind": "grim_inconsistent",
                         "confidence": 1.0})
    return a


# Not EQUIVALENT: a missing confidence or a quoted boolean breaks the output schema the prompt
# states (confidence REQUIRED, JSON booleans), so the site scores it 0 before the scorer runs.
EQUIVALENT = {"reverse_order": _reverse, "confidence_as_p_flagged": _conf_as_p_flagged}
CORRUPTIONS = {"flip_all": _flip_all, "flag_a_phantom_statistic": _phantom_flag}
KNOWN_DEFECTS: dict = {}


def units(output):
    return {r["stat_id"]: bool(r.get("flagged")) for r in output.get("records", []) if "stat_id" in r}


def gold_units(gold):
    return {r["stat_id"]: bool(r["flagged"]) for r in gold["records"]}


def _flag_all(env, flagged):
    return {"records": [{"stat_id": s["stat_id"], "flagged": flagged,
                         "issue_kind": "grim_inconsistent" if flagged else None, "confidence": 0.5}
                        for s in env["input"]["statistics"]]}


TRIVIAL = {"flag_nothing": lambda e: _flag_all(e, False), "flag_everything": lambda e: _flag_all(e, True)}
UNGRADED = {"records.[].confidence": "confidence reported only as the Brier column (owner decision 2026-11-08)"}


def _flip_every_verdict(a, e, g):
    for r in a["records"]:
        r["flagged"] = not r["flagged"]
        r["issue_kind"] = "grim_inconsistent" if r["flagged"] else None
    return a


WRONG = {"every_verdict_flipped": _flip_every_verdict}


def _slot(stat_id: str) -> int:
    return int(stat_id.rsplit("__s", 1)[1])


def _layout_only(env):
    """Opus 5.5 final review (2026-11-09): no granularity arithmetic at all, only the task's
    layout (which slots hold percentages; the tier matrix fixes which slots are injected).
    Scores 0.74 over 26 public draws against 0.375 for flag_nothing: a generator-knowledge
    shortcut, stated in the design document; the layout is randomised in the next task set
    (debt d-ae2394)."""
    st = env["input"]["statistics"]
    pct = {_slot(s["stat_id"]) for s in st if s["stat_type"] == "percent"}
    flag: set = set()
    if len(pct) == 1:
        j = next(iter(pct))
        flag = {j - 1, j, j + 1}
    elif pct in ({1, 3, 5}, {0, 2, 4}):
        flag = set(range(6))
    out = []
    for s in st:
        f = _slot(s["stat_id"]) in flag
        kind = ("grim_percent_inconsistent" if s["stat_type"] == "percent" else "grim_inconsistent") if f else None
        out.append({"stat_id": s["stat_id"], "flagged": f, "issue_kind": kind, "confidence": 0.5})
    return {"records": out}


CUES = {"layout_only": _layout_only}
