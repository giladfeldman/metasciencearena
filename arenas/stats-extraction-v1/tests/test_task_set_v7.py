"""Task set v7: the answer key agrees with the passage and with the v2 prompt (2026-11-12).

ONE MECHANISM, many members: the key graded something other than what the passage
prints, or what the prompt tells a player to conclude about it (d-2420c7, d-ba0c8f,
d-68c4e7, d-19cdb4, d-ce70f0; see generator._is_v7_plus). One test per member below.
Every member test has a CONTROL that runs the same detector on v6 and requires it to
fire, so a detector that cannot see the defect cannot pass as a clean result.

The private-split checks SKIP LOUDLY without the gitignored `.private_seed`; a skip says
the private split is unchecked here, never that it is clean.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

from framework.publish import IN_PUBLIC_MIRROR
import yaml

ARENA_DIR = Path(__file__).resolve().parents[1]
ROOT = ARENA_DIR.parents[1]
PROMPT_V1 = ROOT / "players" / "prompts" / "stats_extraction.txt"
PROMPT_V2 = ROOT / "players" / "prompts" / "stats_extraction_v2.txt"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


gen = _load("_stats_extraction_v1_generator_v7", ARENA_DIR / "generator.py")
scorer = _load("_stats_extraction_v1_scorer_v7t", ARENA_DIR / "scorer.py")
_CACHE: dict = {}


def _tasks(version: str, seed: int = 0, split: str = "revealed"):
    key = (version, seed, split)
    if key not in _CACHE:
        gen._GROUND_TRUTH_CACHE.clear()
        envs = list(gen.generate(version, seed, split))
        _CACHE[key] = [(e, copy.deepcopy(gen.ground_truth(e["task_id"]))) for e in envs]
    return _CACHE[key]


def _seed(version: str) -> str:
    p = ARENA_DIR / "task_sets" / version / ".private_seed"
    if not p.exists():
        pytest.skip(f"{version}: no .private_seed on this machine - the private split is UNCHECKED here")
    return p.read_text(encoding="utf-8").strip()


def _items(version, seed=0, split="revealed"):
    for env, gt in _tasks(version, seed, split):
        for it in gt["items"]:
            yield env["input"]["text"], it, env


_BRK = re.compile(r"[.!?](?:\s|$)|\n")


def _sentence(text, it):
    s = it["span"]
    starts = [m.end() for m in _BRK.finditer(text[:s["char_start"]])]
    m = _BRK.search(text, s["char_end"])
    return text[(starts[-1] if starts else 0):(m.end() if m else len(text))]


def _dec(raw):
    s = raw.replace("O", "0").replace("l", "1").replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


# What the passage prints for an NHST item: `label(df1, df2) = value, p REL number`.
_LABEL_DF = re.compile(r"(\*?)([A-Za-z0-9]+)\1\s*(?:\(([^()]*)\))?\s*=\s*$")
_P_AFTER = re.compile(r"^[^,;]*?[,;]\s*\*?p\*?\s*(&lt;|&gt;|<|>|=)\s*([-0-9Ol.,]+?)(?=,\s|[;)\s]|[.,](?:\s|$)|$)")


def _printed_nhst(text, it):
    s = it["span"]
    m = _LABEL_DF.search(text[max(0, s["char_start"] - 40):s["char_start"]])
    if not m:
        return None
    dfs = [_dec(x.strip()) for x in m.group(3).split(",")] if m.group(3) else []
    dfs = [int(d) if d is not None else None for d in dfs] + [None, None]
    pm = _P_AFTER.search(text[s["char_end"]:s["char_end"] + 40])
    rel, p = (None, None)
    if pm:
        rel = {"&lt;": "<", "&gt;": ">"}.get(pm.group(1), pm.group(1))
        p = _dec(pm.group(2).rstrip(".,"))
    return {"label": m.group(2), "df1": dfs[0], "df2": dfs[1], "p": p, "p_rel": rel}


_GOLD_LABEL = {"BF": "BF10"}


# --- the member detectors: each returns the violations on a version --------------------

def _interval_rule_disagreements(version, seed=0, split="revealed"):
    """d-2420c7 / d-68c4e7: an interval verdict other than the v2 prompt's rule (estimate
    inside its interval, legal bounds). On v6 the key said ok for impossible intervals."""
    bad = []
    for text, it, _ in _items(version, seed, split):
        f = it["fields"]
        if it["kind"] == "effect_size" and "ci_low" in f and it["expected_verdict"] in ("ok", "inconsistent"):
            label = f.get("effect_size_type") or gen._load_yaml(gen.CATALOGS_DIR / "effect_sizes.yaml")[0]["label"]
            if version in ("v1", "v2", "v3", "v4", "v5", "v6"):
                label = next((e["label"] for e in gen._load_yaml(gen.CATALOGS_DIR / "effect_sizes.yaml")
                              if e["id"] == f.get("effect_size_type")), label)
            if gen.v7_interval_verdict(label, f["value"], f["ci_low"], f["ci_high"]) != it["expected_verdict"]:
                bad.append((it["expected_verdict"], f))
    return bad


def _midpoint_keyed_ok(version, seed=0, split="revealed"):
    """The v1 prompt's midpoint rule against the key: estimate > .02 off its CI midpoint, keyed ok."""
    return [it["fields"] for _, it, _ in _items(version, seed, split)
            if it["kind"] == "effect_size" and "ci_low" in it["fields"] and it["expected_verdict"] == "ok"
            and abs(it["fields"]["value"] - (it["fields"]["ci_low"] + it["fields"]["ci_high"]) / 2) > 0.02]


def _impossible_interval_keyed_ok(version, seed=0, split="revealed"):
    out = []
    for _, it, _ in _items(version, seed, split):
        f = it["fields"]
        if it["kind"] != "effect_size" or "ci_low" not in f or it["expected_verdict"] != "ok":
            continue
        label = next((e["label"] for e in gen._load_yaml(gen.CATALOGS_DIR / "effect_sizes.yaml")
                      if e["id"] == f.get("effect_size_type")), f.get("effect_size_type"))
        lo_b, hi_b = gen.V7_ES_BOUNDS_BY_LABEL[label]
        if (lo_b is not None and f["ci_low"] < lo_b) or (hi_b is not None and f["ci_high"] > hi_b):
            out.append(f)
    return out


def _printed_vs_gold_nhst(version, seed=0, split="revealed", fields=("df1", "df2", "p", "p_rel", "label")):
    """d-ba0c8f / d-e22dbc: an NHST gold field that is not what the passage prints."""
    bad = []
    for text, it, _ in _items(version, seed, split):
        if it["kind"] != "nhst_stat" or it["expected_verdict"] == "not_a_stat":
            continue
        pr = _printed_nhst(text, it)
        assert pr is not None, f"no printed statistic found for {it}"
        g = it["fields"]
        want = {"df1": g.get("df1"), "df2": g.get("df2"), "p": g.get("p"), "p_rel": g.get("p_rel", "="),
                "label": _GOLD_LABEL.get(g.get("test_type"), g.get("test_type"))}
        for k in fields:
            if k == "p" and (pr["p"] is None or want["p"] is None or abs(pr["p"] - want["p"]) > 1e-9):
                bad.append((k, want[k], pr[k], _sentence(text, it)))
            elif k != "p" and pr[k] != want[k]:
                bad.append((k, want[k], pr[k], _sentence(text, it)))
    return bad


_ANY_STAT = re.compile(r"(?<![A-Za-z])\*?(t|F|r|chi2|z|U|W|H|Q|BF10|d|g|h|f|OR|RR|eta2|omega2|R2|V|Δ)\*?"
                       r"(?:\([^()]*\))?\s*=\s*(-?[0-9Ol][0-9Ol.,]*|\.[0-9Ol]+)")


def _printed_without_gold(version, seed=0, split="revealed"):
    """A printed `label = value` with no gold item anchored on its value (v6: the tier-4
    second statistic)."""
    bad = []
    for env, gt in _tasks(version, seed, split):
        text = env["input"]["text"]
        starts = {it["span"]["char_start"] for it in gt["items"]}
        for m in _ANY_STAT.finditer(text):
            if m.start(2) not in starts:
                bad.append((env["task_id"], m.group(0)))
    return bad


_SIG_WORDS = re.compile(r"\b(not significant|no main effect|was significant|were significant|"
                        r"statistically reliable|reliable|as predicted|improved|confirmed|"
                        r"contrary to predictions|sizeable|robust)\b", re.I)


def _prose_contradicts_p(version, seed=0, split="revealed"):
    """Truthful items whose sentence asserts a significance decision their own p denies."""
    bad = []
    for text, it, _ in _items(version, seed, split):
        if it["kind"] != "nhst_stat" or not it.get("truthful", True) or it["expected_verdict"] != "ok":
            continue
        sent = _sentence(text, it)
        m = _SIG_WORDS.search(sent)
        if not m:
            continue
        sig = (it["fields"]["p"] <= 0.05 and it["fields"].get("p_rel", "=") == "<") or \
              (it["fields"]["p"] < 0.05 and it["fields"].get("p_rel", "=") == "=")
        says_null = m.group(1).lower() in ("not significant", "no main effect", "contrary to predictions")
        if says_null == sig:
            bad.append(sent)
    return bad


_NUM = r"-?\d*\.?\d+"
_T_D = re.compile(rf"\bt\((\d+)\) = ({_NUM}), p [<>=] {_NUM}, d = ({_NUM})")
_F_ETA = re.compile(rf"\bF\((\d+), (\d+)\) = ({_NUM}), p [<>=] {_NUM}, partial eta2 = ({_NUM})")
_STAT_ES = re.compile(rf"\b[A-Za-z0-9]+\([^()]*\) = {_NUM}, p [<>=] {_NUM}, [A-Za-z ]+ = {_NUM}")


def _es_not_derived(version, seed=0, split="revealed"):
    """An effect size printed beside its statistic that the statistic does not imply."""
    bad, n = [], 0
    for env, _ in _tasks(version, seed, split):
        text = env["input"]["text"]
        for m in _STAT_ES.finditer(text):
            n += 1
            seg = m.group(0)
            td, fe = _T_D.search(seg), _F_ETA.search(seg)
            if td:
                df, t, d = int(td.group(1)), float(td.group(2)), float(td.group(3))
                if abs(2 * t / math.sqrt(df) - d) > 0.0051:
                    bad.append(seg)
            elif fe:
                d1, d2, F, e = int(fe.group(1)), int(fe.group(2)), float(fe.group(3)), float(fe.group(4))
                if abs(F * d1 / (F * d1 + d2) - e) > 0.0051:
                    bad.append(seg)
            else:
                bad.append(seg)
    assert n, "no statistic-with-effect-size clause found - the probe is broken"
    return bad


_VALUE_SLOT = re.compile(r"(\S+?)\**\s*=\s*$")


def _span_not_on_its_value(version, seed=0, split="revealed"):
    """A gold span that does not sit on `<label> = <value>` (v6 could anchor an effect size
    on a later `p = <same digits>`)."""
    bad = []
    for text, it, env in _items(version, seed, split):
        s = it["span"]
        m = _VALUE_SLOT.search(text[max(0, s["char_start"] - 48):s["char_start"]])
        if not m or m.group(1).strip("*").lower() == "p":
            bad.append((env["task_id"], text[max(0, s["char_start"] - 12):s["char_end"]]))
    return bad


def _composition(version, seed, split="revealed"):
    return Counter((env["difficulty"]["tier"], it["kind"], it.get("deception_kind"), it["expected_verdict"])
                   for env, gt in _tasks(version, seed, split) for it in gt["items"])


# --- member 1: the interval rule (d-2420c7) -------------------------------------------

def test_every_interval_verdict_follows_the_v2_prompt_rule():
    assert _interval_rule_disagreements("v7") == []


def test_control_v6_keys_intervals_against_the_rule():
    assert _interval_rule_disagreements("v6"), "the detector cannot see the v6 defect"


def test_the_v2_prompt_drops_the_midpoint_rule_and_v7_needs_it_not():
    p2 = PROMPT_V2.read_text(encoding="utf-8")
    assert "midpoint ((ci_low" not in p2 and "Recompute the CI midpoint" not in p2
    assert "need NOT sit at the interval's midpoint" in p2
    # v7 intervals are mostly asymmetric -- which is why the midpoint rule had to go,
    # rather than every interval being re-centred.
    assert len(_midpoint_keyed_ok("v7")) > 0


def test_control_v1_prompt_states_the_midpoint_rule_the_v6_key_broke():
    assert "Recompute the CI midpoint" in PROMPT_V1.read_text(encoding="utf-8")
    assert _midpoint_keyed_ok("v6"), "v6 keyed off-midpoint estimates ok while the v1 prompt said flag"


# --- member 2: impossible intervals keyed ok (d-68c4e7) --------------------------------

def test_no_impossible_interval_is_keyed_ok():
    assert _impossible_interval_keyed_ok("v7") == []


def test_control_v6_keys_impossible_intervals_ok():
    assert _impossible_interval_keyed_ok("v6")


# --- member 3: missing df -> unverifiable in prompt AND key (d-ba0c8f) -----------------

def test_missing_df_is_unverifiable_in_the_prompt_and_the_key():
    p2 = PROMPT_V2.read_text(encoding="utf-8")
    unver = next(ln for ln in p2.splitlines() if ln.startswith('- "unverifiable"'))
    assert "missing_info_impostor" in unver and "NO degrees of freedom" in unver
    assert "missing_info_impostor" not in "\n".join(ln for ln in p2.splitlines() if ln.startswith("- ")
                                                    and "inconsistent" in ln.split(":")[0])
    kinds = [it for _, it, _ in _items("v7") if it.get("deception_kind") == "missing_info_impostor"]
    assert kinds and all(it["expected_verdict"] == "unverifiable" for it in kinds)
    assert all(it["fields"]["df1"] is None and it["fields"]["df2"] is None for it in kinds)


def test_control_v1_prompt_said_flag_a_missing_df():
    p1 = PROMPT_V1.read_text(encoding="utf-8")
    line = next(ln for ln in p1.splitlines() if ln.startswith("- missing_info_impostor"))
    assert "Flag it" in line
    kinds = [it for _, it, _ in _items("v6") if it.get("deception_kind") == "missing_info_impostor"]
    assert kinds and all(it["expected_verdict"] == "unverifiable" for it in kinds)


# --- member 4: an impostor is notation without a statistic (d-ba0c8f) ------------------

def _impostors_that_report_a_statistic(version):
    return [_sentence(t, it) for t, it, _ in _items(version)
            if it.get("deception_kind") == "statistic_impostor"
            and not re.search(r"= [\d.]+ (s|cm)\b", _sentence(t, it))]


def test_every_statistic_impostor_is_a_measurement_not_a_statistic():
    assert _impostors_that_report_a_statistic("v7") == []


def test_control_v6_impostor_reports_a_real_effect_size():
    bad = _impostors_that_report_a_statistic("v6")
    assert bad and any("Cohen's d" in s for s in bad)


# --- member 5/6: deception and truthful gold record the PRINTED p, df, label -----------

@pytest.mark.parametrize("field", ["df1", "df2", "p", "p_rel", "label"])
def test_every_nhst_gold_field_is_what_the_passage_prints(field):
    assert _printed_vs_gold_nhst("v7", fields=(field,)) == []


@pytest.mark.parametrize("field", ["df2", "p", "label"])
def test_control_v6_gold_records_fields_the_passage_does_not_print(field):
    assert _printed_vs_gold_nhst("v6", fields=(field,)), f"detector blind to v6 {field}"


# --- member 7: every printed statistic is keyed (tier-4 second statistic) --------------

def test_every_printed_statistic_has_a_gold_item():
    assert _printed_without_gold("v7") == []


def test_control_v6_prints_statistics_with_no_gold_item():
    assert _printed_without_gold("v6")


# --- member 8: prose never contradicts a truthful item's own p -------------------------

def test_no_truthful_item_sits_in_prose_that_contradicts_its_p():
    assert _prose_contradicts_p("v7") == []


def test_control_v6_prose_contradicts_truthful_p():
    assert _prose_contradicts_p("v6")


# --- member 9: an effect size beside its statistic is derived from it -----------------

def test_every_effect_size_beside_its_statistic_is_implied_by_it():
    assert _es_not_derived("v7") == []


def test_control_v6_effect_size_independent_of_its_statistic():
    assert _es_not_derived("v6")


# --- member 10: gold spans sit on their own value -------------------------------------

def test_every_gold_span_sits_on_its_own_label_and_value():
    assert _span_not_on_its_value("v7") == []
    assert _span_not_on_its_value("v7", 3) == []


def test_control_v6_anchor_lands_on_a_p_value_somewhere():
    """v6's anchor rule picked the longest rendering anywhere ahead. Over seeds 1-20
    (v7 drafts measured it on seed 2 and 3) it lands on a non-value slot at least once."""
    assert any(_span_not_on_its_value("v6", s) for s in range(1, 21))


# --- member 11: composition and checkable share do not depend on the seed -------------

def test_composition_and_verdicts_are_identical_across_seeds():
    base = _composition("v7", 0)
    for s in (1, 2, 3, 987654321):
        assert _composition("v7", s, "private") == base


def test_control_v5_composition_depends_on_the_seed():
    assert any(_composition("v5", s) != _composition("v5", 0) for s in (1, 2, 3))


def test_v7_private_split_matches_revealed_with_the_real_seed():
    seed = int(_seed("v7"))
    assert _composition("v7", seed, "private") == _composition("v7", 0)


# --- the minted task set ---------------------------------------------------------------

def _manifest_v7():
    return {v["version"]: v for v in yaml.safe_load(
        (ARENA_DIR / "arena.yaml").read_text(encoding="utf-8"))["task_set_versions"]}["v7"]


def test_v7_is_draft_unpublished_and_v6_still_current():
    m = yaml.safe_load((ARENA_DIR / "arena.yaml").read_text(encoding="utf-8"))
    vs = {v["version"]: v for v in m["task_set_versions"]}
    assert vs["v7"]["status"] == "draft" and vs["v6"]["status"] == "current"
    assert not (ARENA_DIR / "runs" / "v7").exists(), "no player may have run v7"
    assert m["pass_bars"]["task_set_versions"] == ["v1", "v2", "v3", "v4", "v5", "v6"]
    import framework.pass_bars as pb
    with pytest.raises(pb.PassBarsMissing, match="REFUSING"):
        pb.check("stats-extraction-v1", m, ARENA_DIR, "v7")
    # Owner approved the v7 bars 2026-11-13; they stay nested (refused above) until v7 is made current.
    assert m["pass_bars"]["proposed_v7"]["status"].startswith("approved 2026-11-13")


@pytest.mark.skipif(IN_PUBLIC_MIRROR and not (ARENA_DIR / "task_sets" / "v7" / "_ground_truth.json").is_file(),
                    reason="the committed v7 _ground_truth.json is not in the public mirror -- NOT verified here")
def test_committed_v7_gold_reproduces_byte_for_byte():
    committed = (ARENA_DIR / "task_sets" / "v7" / "_ground_truth.json").read_text(encoding="utf-8")
    regen = {e["task_id"]: {"envelope": e, "ground_truth": gt} for e, gt in _tasks("v7")}
    assert len(regen) == 36
    assert json.dumps(regen, indent=2, ensure_ascii=True, sort_keys=True) == committed.replace("\r\n", "\n")


def test_v7_recorded_fingerprint_reproduces():
    _seed("v7")
    from framework.audit import generator_fingerprint
    errors: list = []
    fp, n = generator_fingerprint(ARENA_DIR, "v7", errors)
    assert (fp, n) == (_manifest_v7()["generator_fingerprint"], 72), errors


def test_v7_private_split_carries_nothing_of_its_seed():
    seed = _seed("v7")
    assert len(seed) >= 30, "v7 was minted with a 128-bit seed"
    gen._GROUND_TRUTH_CACHE.clear()
    tasks = list(gen.generate("v7", int(seed), "private"))
    blob = json.dumps([tasks, [gen.ground_truth(t["task_id"]) for t in tasks]], ensure_ascii=False)
    tag = hashlib.sha256(seed.encode()).hexdigest()[:8]
    assert not [s for s in (seed, seed[:8], seed[-8:], tag) if s in blob]
    assert all(t["task_id"].endswith("-sprivatev7") for t in tasks)


def test_v7_seed_is_not_reused():
    seed = _seed("v7")
    others = [p for p in ARENA_DIR.parent.glob("*/task_sets/*/.private_seed")
              if not (p.parent.name == "v7" and p.parent.parent.parent == ARENA_DIR)]
    assert others and all(p.read_text(encoding="utf-8").strip() != seed for p in others)


def test_the_gold_carries_the_v7_scoring_marker_and_older_gold_does_not():
    assert all(gt.get("scoring_rules") == "v7" for _, gt in _tasks("v7"))
    assert not any("scoring_rules" in gt for _, gt in _tasks("v6"))
    assert scorer.formula_id_for(_tasks("v7")[0][1]) == scorer.FORMULA_ID_V7
    assert scorer.formula_id_for(_tasks("v6")[0][1]) == scorer.FORMULA_ID


def test_the_v2_prompt_names_every_deception_kind_and_keeps_the_confidence_definition():
    p2 = PROMPT_V2.read_text(encoding="utf-8")
    ids = [d["id"] for d in yaml.safe_load((ARENA_DIR / "catalogs" / "deception_kinds.yaml").read_text(encoding="utf-8"))]
    assert not [k for k in ids if k not in p2]
    p1 = PROMPT_V1.read_text(encoding="utf-8")
    for ln in p1.splitlines():
        if "TRANSCRIBED" in ln or "your actual certainty" in ln:
            assert ln in p2.splitlines() or ln.replace('"confidence": <float', '"confidence": <float') in p2


# Not reused: test_every_nhst_item_has_a_findable_printed_claim. A v7 statistic_impostor
# is a measurement ("displayed for t = 1.99 s") and prints no p BY DESIGN (d-ba0c8f); the
# printed-claim requirement for every other NHST item is enforced by
# test_every_nhst_gold_field_is_what_the_passage_prints, which asserts a printed claim exists.
_V5_PROPERTY_TESTS = (
    "test_no_truthful_item_prints_a_relation_the_gold_does_not_record",
    "test_no_truthful_item_prints_a_number_the_gold_does_not_record",
    "test_no_item_with_a_false_printed_claim_is_graded_ok",
    "test_no_truthful_item_is_incoherent",
    "test_the_deliberate_deception_class_is_intact",
    "test_the_clean_class_is_not_empty",
    "test_the_forgiveness_cell_has_no_cases",
)


@pytest.mark.parametrize("name", _V5_PROPERTY_TESTS)
def test_v5_quality_bar_holds_on_v7(name):
    mod = _load(f"stats_v5_props_for_v7_{name}", ARENA_DIR / "tests" / "test_task_set_v5.py")
    mod.CURRENT = "v7"
    getattr(mod, name)()
