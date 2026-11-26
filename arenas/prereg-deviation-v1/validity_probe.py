"""Scoring-validity probe (framework/validity.py). Audit 2026-11-07."""


def oracle(env, gold):
    return {"deviations": [{"dimension": d["dimension"], "deviation": d["deviation"],
                            "deviation_kind": d["deviation_kind"] if d["deviation"] else None,
                            "confidence": 1.0, "registered_summary": "x", "paper_summary": "y"}
                           for d in gold["dimensions"]]}


def _reverse(a, e, g):
    a["deviations"].reverse()
    return a


def _relabel(src, dst):
    """Both labels appear in the prompt's list; the prompt never says which dimension takes which."""
    def fn(a, e, g):
        hit = False
        for d in a["deviations"]:
            if d["deviation_kind"] == src:
                d["deviation_kind"], hit = dst, True
        return a if hit else None
    return fn


def _miss_a_deviation(a, e, g):
    for d in a["deviations"]:
        if d["deviation"]:
            d["deviation"], d["deviation_kind"] = False, None
            return a
    return None


def _wrong_kind(a, e, g):
    hit = False
    for d in a["deviations"]:
        if d["deviation"]:
            d["deviation_kind"] = "data_source_change" if d["deviation_kind"] != "data_source_change" else "sample_size_change"
            hit = True
    return a if hit else None


# --- task set v3 (the current set, which this probe loads; d-3cc7d9, 2026-11-16) -------------
import importlib.util as _ilu
from pathlib import Path as _Path

_spec = _ilu.spec_from_file_location("pd_validity_g3", _Path(__file__).resolve().parent / "generator_v3.py")
_g3 = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_g3)


def _modes(env) -> dict:
    """Per-dimension mode (consistent / clear / subtle) of a v3 task. `structure(i)` depends on the
    task index only, never the seed; the index is the third field of `pdv3-t{tier}-{i}-{tag}`."""
    tid = env["task_id"]
    if not tid.startswith("pdv3-"):
        return {}
    return _g3.structure(int(tid.split("-")[2]))["modes"]


def _subtle_called_consistent(a, e, g):
    """'consistent' on a subtle row must lose: the half of v3's deviations that a skim misses."""
    subtle = {d for d, m in _modes(e).items() if m == "subtle"}
    hit = False
    for d in a["deviations"]:
        if d["dimension"] in subtle:
            d["deviation"], d["deviation_kind"], hit = False, None, True
    return a if hit else None


def _reworded_consistent_flagged(a, e, g):
    """A consistent row is always reworded in v3 (half as look-alike traps); calling the
    rewording a deviation must lose, so an oracle that keeps them consistent is what scores."""
    hit = False
    for d in a["deviations"]:
        if not d["deviation"] and _modes(e).get(d["dimension"]) == "consistent":
            d["deviation"], d["deviation_kind"], hit = True, _g3.KIND[d["dimension"]], True
    return a if hit else None


def _constant(pick):
    def fn(env):
        r = __import__("random").Random(env["task_id"])
        return {"deviations": [{"dimension": dim, "deviation": (b := pick(r)),
                                "deviation_kind": _g3.KIND.get(dim) if b else None, "confidence": 0.5}
                               for dim in env["input"]["dimensions"]]}
    return fn


# v1's `complete_cases_equals_listwise` was dropped from EQUIVALENT here: v3 never pairs
# listwise deletion with complete cases, so on the set this probe loads it touched 0 of 40
# tasks and its strict xfail hid a vacuous check. The v1 catalog keeps the defect
# (catalogs/dimensions.yaml missing_data; v1 is superseded and withdrawn from ranking).
EQUIVALENT = {"reverse_order": _reverse,
              "primary_outcome_switch_as_outcome_switch": _relabel("primary_outcome_switch", "outcome_switch")}
CORRUPTIONS = {"miss_a_deviation": _miss_a_deviation, "wrong_kind": _wrong_kind,
               "subtle_called_consistent": _subtle_called_consistent,
               "reworded_consistent_flagged": _reworded_consistent_flagged}
#: No-effort strategies (env only). The v3 `primary` bar (arena.yaml, 0.73) is the best of
#: these + 0.10; `beats_no_effort` (pass_bars_exploratory) reads them from here.
TRIVIAL = {"all_consistent": _constant(lambda r: False),
           "all_deviation_own_kind": _constant(lambda r: True),
           "coin": _constant(lambda r: r.random() < 0.5)}
KNOWN_DEFECTS = {"equivalent:primary_outcome_switch_as_outcome_switch": "d-611c85",
                 # Flag-everything with each dimension's own kind scores 0.621 > the 0.6 ceiling:
                 # detection F1 of flag-all at a 30-70% deviation share, and kind_accuracy free
                 # because each dimension has exactly one kind (found 2026-11-16; the approved
                 # v3 bar 0.73 sits 0.10 above it).
                 "trivial:all_deviation_own_kind": "d-3cc7d9"}


def units(output):
    return {d["dimension"]: bool(d.get("deviation")) for d in output.get("deviations", []) if "dimension" in d}


def gold_units(gold):
    return {d["dimension"]: bool(d["deviation"]) for d in gold["dimensions"]}


UNGRADED = {"deviations.[].paper_summary": "d-50e5e1", "deviations.[].registered_summary": "d-50e5e1",
            "deviations.[].confidence": "confidence reported only as the Brier column (owner decision 2026-11-08; d-76d165)"}
