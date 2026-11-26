"""Scorer formula stats-extraction-PxRxV-v4 (v7 gold only) - one test per class member.

MECHANISM: the scorer credited something other than what the passage prints and the
prompt asks for (d-ba0c8f, d-da5c8e, d-e22dbc). Members: the value read loosely (.01),
spans matched by offsets only, fields other than the value ungraded, a separate interval
record unmatched, an impostor lost when the player chose another kind, and a prompt that
called a scored decline free. Each test has a CONTROL on the v1-v6 path (formula v3)
showing the old behaviour, which v1-v6 gold keeps unchanged.
"""
from __future__ import annotations

import copy
import importlib.util
import re
import statistics
import sys
from pathlib import Path

import pytest

ARENA_DIR = Path(__file__).resolve().parents[1]
ROOT = ARENA_DIR.parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


gen = _load("_stats_extraction_v1_generator_sv7", ARENA_DIR / "generator.py")
sc = _load("_stats_extraction_v1_scorer_sv7", ARENA_DIR / "scorer.py")
_CACHE: dict = {}


def _tasks(version, seed=0, split="revealed"):
    key = (version, seed, split)
    if key not in _CACHE:
        gen._GROUND_TRUTH_CACHE.clear()
        envs = list(gen.generate(version, seed, split))
        _CACHE[key] = [(e, copy.deepcopy(gen.ground_truth(e["task_id"]))) for e in envs]
    return _CACHE[key]


_BRK = re.compile(r"[.!?](?:\s|$)|\n")


def _sentence(text, s):
    starts = [m.end() for m in _BRK.finditer(text[:s["char_start"]])]
    m = _BRK.search(text, s["char_end"])
    return (starts[-1] if starts else 0), (m.end() if m else len(text))


def _oracle(env, gt, *, quote="anchor", verdict=None):
    text = env["input"]["text"]
    out = []
    for it in gt["items"]:
        s = it["span"]
        q0, q1 = (s["char_start"], s["char_end"]) if quote == "anchor" else _sentence(text, s)
        f = {k: v for k, v in it["fields"].items() if v is not None}
        out.append({"span": {"text": text[q0:q1], "char_start": q0, "char_end": q1},
                    "kind": it["kind"], "fields": f, "confidence": 1.0,
                    "verdict": verdict or it["expected_verdict"]})
    return {"extractions": out, "player_strategy_notes": ""}


def _score(env, gt, out):
    return sc.score(copy.deepcopy(out), copy.deepcopy(gt), envelope=env)


def _first(version, pred):
    for env, gt in _tasks(version):
        for i, it in enumerate(gt["items"]):
            if pred(it):
                return env, gt, i
    raise AssertionError(f"{version}: no item for the predicate - the probe is broken")


def _with(env, gt, i, mutate, version="v7"):
    out = _oracle(env, gt)
    mutate(out["extractions"][i])
    return _score(env, gt, out)["primary"]


_NHST_OK = lambda it: it["kind"] == "nhst_stat" and it["expected_verdict"] == "ok" and it["fields"].get("df2")
_ES_CI = lambda it: it["kind"] == "effect_size" and "ci_low" in it["fields"] and it["expected_verdict"] == "ok"


# --- the instrument before the members ------------------------------------------------

def test_the_oracle_scores_one_on_every_v7_task():
    for env, gt in _tasks("v7"):
        assert _score(env, gt, _oracle(env, gt))["primary"] == 1.0, env["task_id"]
        assert _score(env, gt, _oracle(env, gt, quote="sentence"))["primary"] == 1.0, env["task_id"]


def test_constant_verdicts_score_the_recorded_baselines():
    got = {v: round(statistics.mean(_score(e, g, _oracle(e, g, verdict=v))["primary"]
                                    for e, g in _tasks("v7")), 4)
           for v in ("ok", "inconsistent", "unverifiable")}
    assert got == {"ok": 0.8114, "inconsistent": 0.1621, "unverifiable": 0.0266}


def test_v7_gold_without_the_task_envelope_is_refused():
    env, gt = _tasks("v7")[0]
    with pytest.raises(Exception):
        sc.score(_oracle(env, gt), copy.deepcopy(gt))


def test_formula_id_is_per_gold():
    assert sc.formula_id_for(_tasks("v7")[0][1]) == "stats-extraction-PxRxV-v4"
    assert sc.formula_id_for(_tasks("v6")[0][1]) == sc.FORMULA_ID == "stats-extraction-PxRxV-v3"


# --- member: the value is read exactly (d-ba0c8f: -.641 accepted for -.65) -----------

def _nudge(e):
    e["fields"]["value"] = round(e["fields"]["value"] + 0.009, 4)


def test_a_value_off_by_less_than_a_hundredth_is_wrong():
    env, gt, i = _first("v7", _NHST_OK)
    assert _with(env, gt, i, _nudge) < 1.0


def test_control_v6_credits_a_value_off_by_less_than_a_hundredth():
    env, gt, i = _first("v6", _NHST_OK)
    assert _with(env, gt, i, _nudge) == 1.0


# --- member: the quote is located by its text, not by offsets alone -----------------

def _shift_offsets(e):
    e["span"]["char_start"] += 7
    e["span"]["char_end"] += 7


def test_a_quote_with_miscounted_offsets_is_found_by_its_text():
    env, gt, i = _first("v7", _NHST_OK)
    assert _with(env, gt, i, _shift_offsets) == 1.0


def test_control_v6_loses_a_quote_with_miscounted_offsets():
    env, gt, i = _first("v6", _NHST_OK)
    assert _with(env, gt, i, _shift_offsets) < 1.0


def test_a_quote_not_in_the_text_matches_nothing():
    env, gt, i = _first("v7", _NHST_OK)
    r = _with(env, gt, i, lambda e: e["span"].update(text="t(999) = 9.99, p = .999"))
    assert r < 1.0


def test_a_quote_running_across_sentences_matches_nothing():
    env, gt, i = next((e, g, i) for e, g in _tasks("v7") for i, it in enumerate(g["items"])
                      if _NHST_OK(it) and _sentence(e["input"]["text"], it["span"])[1] < len(e["input"]["text"]))
    text = env["input"]["text"]
    q0 = _sentence(text, gt["items"][i]["span"])[0]
    out = _oracle(env, gt)
    out["extractions"][i]["span"] = {"text": text[q0:], "char_start": q0, "char_end": len(text)}
    res = _score(env, gt, out)
    assert res["primary"] < 1.0 and res["breakdown"]["n_quotes_not_found"] == 1


def test_control_v6_credits_a_whole_text_span():
    env, gt, i = _first("v6", _NHST_OK)
    text = env["input"]["text"]
    out = _oracle(env, gt)
    out["extractions"][i]["span"] = {"text": text, "char_start": 0, "char_end": len(text)}
    # v6 greedy match pairs this whole-text span with its own item first (containment = 1.0)
    assert sc.score(out, copy.deepcopy(gt))["breakdown"]["n_matched"] == len(gt["items"])


# --- member: every printed field is graded (d-e22dbc) -------------------------------

_FIELD_EDITS = {
    "test_type": lambda f: f.update(test_type="z" if f["test_type"] != "z" else "t"),
    "df1": lambda f: f.update(df1=f["df1"] + 1),
    "df2": lambda f: f.update(df2=f["df2"] + 1),
    "p": lambda f: f.update(p=round(f["p"] + 0.001, 4)),
    "p_rel": lambda f: f.update(p_rel="<" if f.get("p_rel", "=") != "<" else "="),
}


@pytest.mark.parametrize("field", sorted(_FIELD_EDITS))
def test_a_misread_nhst_field_is_wrong(field):
    env, gt, i = _first("v7", _NHST_OK)
    assert _with(env, gt, i, lambda e: _FIELD_EDITS[field](e["fields"])) < 1.0


@pytest.mark.parametrize("field", sorted(_FIELD_EDITS))
def test_control_v6_ignores_a_misread_nhst_field(field):
    env, gt, i = _first("v6", _NHST_OK)
    assert _with(env, gt, i, lambda e: _FIELD_EDITS[field](e["fields"])) == 1.0


def test_a_df_the_passage_does_not_print_is_wrong():
    env, gt, i = _first("v7", lambda it: it["kind"] == "nhst_stat" and it["expected_verdict"] == "ok"
                        and it["fields"].get("df1") and it["fields"].get("df2") is None)
    assert _with(env, gt, i, lambda e: e["fields"].update(df2=10)) < 1.0


_ES_EDITS = {
    "effect_size_type": lambda f: f.update(effect_size_type="OR" if f["effect_size_type"] != "OR" else "d"),
    "ci_low": lambda f: f.update(ci_low=round(f["ci_low"] - 0.01, 4)),
    "ci_high": lambda f: f.update(ci_high=round(f["ci_high"] + 0.01, 4)),
}


@pytest.mark.parametrize("field", sorted(_ES_EDITS))
def test_a_misread_effect_size_field_is_wrong(field):
    env, gt, i = _first("v7", _ES_CI)
    assert _with(env, gt, i, lambda e: _ES_EDITS[field](e["fields"])) < 1.0


@pytest.mark.parametrize("field", sorted(_ES_EDITS))
def test_control_v6_ignores_a_misread_effect_size_field(field):
    env, gt, i = _first("v6", lambda it: it["kind"] == "effect_size" and "ci_low" in it["fields"]
                        and it["fields"].get("effect_size_type"))
    assert _with(env, gt, i, lambda e: _ES_EDITS[field](e["fields"])) == 1.0


# --- member: a separate confidence_interval record (d-da5c8e) -----------------------

def _split_ci(env, gt, i):
    out = _oracle(env, gt)
    e = out["extractions"][i]
    ci = {"ci_low": e["fields"].pop("ci_low"), "ci_high": e["fields"].pop("ci_high")}
    out["extractions"].append({"span": dict(e["span"]), "kind": "confidence_interval",
                               "fields": ci, "confidence": 1.0, "verdict": e["verdict"]})
    return out


def test_a_separate_interval_record_scores_as_the_merged_form():
    for env, gt in _tasks("v7"):
        for i, it in enumerate(gt["items"]):
            if it["kind"] == "effect_size" and "ci_low" in it["fields"]:
                res = _score(env, gt, _split_ci(env, gt, i))
                assert res["primary"] == 1.0 and res["breakdown"]["n_ci_records_absorbed"] == 1


def test_control_v6_charges_a_separate_interval_record():
    env, gt, i = _first("v6", lambda it: it["kind"] == "effect_size" and "ci_low" in it["fields"])
    assert sc.score(_split_ci(env, gt, i), copy.deepcopy(gt))["primary"] < 1.0


# --- member: an impostor is matched whatever kind the player chose ------------------

def _as_effect_size(e):
    """Report the item in the OTHER kind (a v6 impostor's gold kind is effect_size)."""
    e["kind"] = "nhst_stat" if e["kind"] == "effect_size" else "effect_size"


def test_an_impostor_reported_as_an_effect_size_is_still_matched():
    env, gt, i = _first("v7", lambda it: it["expected_verdict"] == "not_a_stat")
    assert _with(env, gt, i, _as_effect_size) == 1.0


def test_control_v6_loses_an_impostor_reported_in_another_kind():
    env, gt, i = _first("v6", lambda it: it["expected_verdict"] == "not_a_stat")
    assert _with(env, gt, i, _as_effect_size) < 1.0


def test_a_checkable_item_needs_the_right_kind():
    env, gt, i = _first("v7", _NHST_OK)
    assert _with(env, gt, i, _as_effect_size) < 1.0


# --- member: declining is charged, and the prompt now says so (d-ba0c8f) ------------

def _decline(e):
    e["verdict"] = "unverifiable"


def test_declining_a_checkable_item_costs_and_the_v2_prompt_says_so():
    env, gt, i = _first("v7", _NHST_OK)
    assert _with(env, gt, i, _decline) < 1.0
    p2 = (ROOT / "players" / "prompts" / "stats_extraction_v2.txt").read_text(encoding="utf-8")
    assert "neither credited nor penalised" not in p2
    assert 'saying "unverifiable" about a result that can be checked counts as a wrong answer' in p2


def test_control_v1_prompt_called_a_charged_decline_free():
    env, gt, i = _first("v6", _NHST_OK)
    assert _with(env, gt, i, _decline) < 1.0  # the v3 formula charges it ...
    p1 = (ROOT / "players" / "prompts" / "stats_extraction.txt").read_text(encoding="utf-8")
    assert "neither credited nor penalised" in p1  # ... while the v1 prompt said it was free
