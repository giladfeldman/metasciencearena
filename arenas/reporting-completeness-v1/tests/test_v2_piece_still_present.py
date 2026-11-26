"""Task set v2 (d-a6994c): a defect is never keyed while the knocked-out piece is still reported.

Mechanism (one sentence): the generator keys a sentence as missing a reporting piece (an
effect size, a CI, a df, an exact p, a test statistic) by deleting ONE catalog field, so the
key is wrong whenever the same piece is still present in another field of that sentence
(v1: rc-t4-0-s0 keyed missing_effect_size on "b = 0.52, t(243) = 3.04, ..., 95% CI
[0.18, 0.86]", where b is the effect size; 1 of 25 stored players agreed).

Class members, one test each: every knock-out defect kind (missing_effect_size, missing_ci,
missing_df, imprecise_p, unspecified_test), over every template and value option, checked at
the render level and on generated v2 tasks; the catalog flag that marks a statistic carrying
an effect size (checked against every effect-size form, not just b and r); the missing_ci
anchor on templates whose CI belongs to the effect size in the statistic; and v1 left as
published.
"""
import importlib.util
import re
import sys
from pathlib import Path

import pytest

ARENA_DIR = Path(__file__).resolve().parents[1]


def _load(mod_name, filename):
    spec = importlib.util.spec_from_file_location(mod_name, ARENA_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


gen = _load("_rc_generator_v2class", "generator.py")
scorer = _load("_rc_scorer_v2class", "scorer.py")

# Every effect-size form a results sentence can carry. Longest alternatives first.
_ES_FORMS = (r"Cramers?'?\s*V|eta_?p?\^?2|eta|omega_?p?\^?2|omega|epsilon\^?2|R\^?2|r\^2|d_z|d_av|"
             r"Hedges'?\s*g|Cohen'?s?\s*[dfhw]|beta|B|b|r|d|g|OR|RR|HR|IRR|phi|f\^?2|f|w|h|"
             r"MD|SMD|mean difference|M_?diff")
ES_RE = re.compile(r"(?<![A-Za-z_^])(?:" + _ES_FORMS + r")\s*(?:\([^)]*\))?\s*=")
CI_RE = re.compile(r"\bCI\b|\[[^\]]*,[^\]]*\]|\bSE\b|confidence interval")
DF_RE = re.compile(r"(?<![A-Za-z_])(?:t|F|z|r|chi\^2|chi2|W|U|H)\s*\(|\bN\s*=|\bdf\s*=")
EXACT_P_RE = re.compile(r"\bp\s*=\s*0?\.\d*[1-9]")
STAT_RE = re.compile(r"(?<![A-Za-z_^])(?:t|F|z|chi\^2|chi2|r|b|B|W|U|H)\s*(?:\([^)]*\))?\s*=")

TEMPLATES = gen._load_tests()
COMBOS = [(t, i, opt) for t in TEMPLATES for i, opt in enumerate(t["value_options"])]
SENTENCE_SPLIT = re.compile(r"(?<=[.])\s+(?=[A-Z])")


def _rendered(defect):
    """(template id, option index, sentence) for every combination v2 may render."""
    out = []
    for t, i, opt in COMBOS:
        if not gen._eligible(t, defect):
            continue
        s, _meta = gen._render_sentence(
            opt, defect, ci_anchor_whole_estimate=bool(t.get("stat_is_effect_size")))
        out.append((t["id"], i, s))
    assert out, f"no template renders {defect}"
    return out


def _gold_sentences(version, seeds, category):
    """(task_id, sentence holding the flag, flag, sentence start) for every gold flag of `category`."""
    out = []
    for seed in seeds:
        for env in gen.generate(version, seed, split="revealed"):
            text = env["input"]["text"]
            for f in gen.ground_truth(env["task_id"])["flags"]:
                if f["category"] != category:
                    continue
                pos = 0
                for sent in SENTENCE_SPLIT.split(text):
                    start = text.index(sent, pos)
                    if start <= f["span"]["char_start"] < start + len(sent):
                        out.append((env["task_id"], sent, f, start))
                        break
                    pos = start + len(sent)
    return out


SEEDS = range(0, 26)


# ---- member: missing_effect_size --------------------------------------------------
def test_missing_effect_size_sentence_reports_no_effect_size_in_any_form():
    bad = [(tid, i, s) for tid, i, s in _rendered("missing_effect_size") if ES_RE.search(s)]
    assert not bad, f"keyed missing_effect_size but an effect size is still reported: {bad}"


def test_v2_tasks_never_key_missing_effect_size_beside_an_effect_size():
    found = _gold_sentences("v2", SEEDS, "missing_effect_size")
    assert found, "v2 emits no missing_effect_size at all - the category was dropped, not fixed"
    bad = [(tid, s) for tid, s, _f, _st in found if ES_RE.search(s)]
    assert not bad, bad[:3]


def test_v1_still_keys_the_recorded_miskeyed_item_as_published():
    """v1 is frozen as published: rc-t4-0-s0 keeps its (miskeyed) flag; item_review.yaml says so."""
    found = {tid: s for tid, s, _f, _st in _gold_sentences("v1", [0], "missing_effect_size")}
    assert "b = 0.52" in found["rc-t4-0-s0"]


# ---- member: the catalog flag covers every effect-size form in `stat` --------------
@pytest.mark.parametrize("tid", [t["id"] for t in TEMPLATES])
def test_stat_is_effect_size_flag_matches_the_statistic(tid):
    t = next(x for x in TEMPLATES if x["id"] == tid)
    carries = {bool(ES_RE.search(opt["stat"])) for opt in t["value_options"]}
    assert len(carries) == 1, f"{tid}: options disagree on whether stat carries an effect size"
    assert bool(t.get("stat_is_effect_size")) == carries.pop(), (
        f"{tid}: stat_is_effect_size does not match its statistic {t['value_options'][0]['stat']!r}")


@pytest.mark.parametrize("stat,expected", [
    ("b = 0.34, t(196) = 2.71", True), ("B = 1.20, t(50) = 2.0", True), ("beta = .19, t(9) = 2", True),
    ("r(98) = .27", True), ("d = 0.41", True), ("g = 0.30", True), ("OR = 2.10", True),
    ("RR = 1.4", True), ("eta_p^2 = .09", True), ("omega^2 = .05", True), ("f^2 = .02", True),
    ("R^2 = .12", True), ("Cramers V = .17", True), ("phi = .18", True), ("MD = 3.2", True),
    ("t(48) = 2.43", False), ("F(2, 87) = 4.10", False), ("chi^2(1, N = 200) = 6.40", False),
    ("z = 2.10", False), ("p = .019", False),
])
def test_effect_size_detector_knows_every_form(stat, expected):
    """Two-sided control for the detector the tests above rely on."""
    assert bool(ES_RE.search(stat)) is expected


# ---- member: missing_ci --------------------------------------------------------------
def test_missing_ci_sentence_reports_no_interval_in_any_form():
    bad = [(tid, i, s) for tid, i, s in _rendered("missing_ci") if CI_RE.search(s)]
    assert not bad, bad


def test_v2_missing_ci_anchor_covers_every_effect_size_in_its_sentence():
    """The CI belonged to the estimate; on b / r templates that is the statistic itself."""
    bad = []
    for tid, sent, f, start in _gold_sentences("v2", SEEDS, "missing_ci"):
        for m in ES_RE.finditer(sent):
            at = start + m.start()
            if not f["span"]["char_start"] <= at < f["span"]["char_end"]:
                bad.append((tid, sent[m.start():m.end()], f["span"]["text"]))
    assert not bad, bad[:3]


def test_v2_quote_of_b_is_credited_as_missing_ci():
    """v1: 9 stored answers quoted "b = 0.52" for missing_ci on rc-t6-0-s0 and were not located."""
    envs = {e["task_id"]: e for e in gen.generate("v2", 0, split="revealed")}
    env = envs["rc-t6-0-s0"]
    gt = gen.ground_truth("rc-t6-0-s0")
    g = next(f for f in gt["flags"] if f["category"] == "missing_ci")
    quote = g["span"]["text"].split(",")[0]          # "b = 0.34"
    assert quote.startswith("b = ")
    i = env["input"]["text"].index(quote)
    others = [dict(f, confidence=1.0) for f in gt["flags"] if f is not g]
    out = {"flags": others + [{"span": {"text": quote, "char_start": i, "char_end": i + len(quote)},
                               "category": "missing_ci", "confidence": 1.0}]}
    assert scorer.score(out, gt, envelope=env)["primary"] == pytest.approx(1.0)


# ---- member: missing_df --------------------------------------------------------------
def test_missing_df_sentence_reports_no_df_or_n_in_any_form():
    bad = [(tid, i, s) for tid, i, s in _rendered("missing_df") if DF_RE.search(s)]
    assert not bad, bad


# ---- member: imprecise_p -------------------------------------------------------------
def test_imprecise_p_sentence_reports_no_exact_p():
    bad = [(tid, i, s) for tid, i, s in _rendered("imprecise_p") if EXACT_P_RE.search(s)]
    assert not bad, bad


# ---- member: unspecified_test --------------------------------------------------------
def test_unspecified_test_sentence_names_no_test_statistic():
    bad = [(tid, i, s) for tid, i, s in _rendered("unspecified_test") if STAT_RE.search(s)]
    assert not bad, bad


# ---- v2 envelope hygiene ---------------------------------------------------------------
def test_v2_envelopes_carry_their_version_and_private_ids_carry_no_seed():
    seed = 2 ** 127 + 12345
    for env in gen.generate("v2", seed, split="private"):
        assert env["task_set_version"] == "v2"
        assert str(seed) not in env["task_id"]
        assert env["visibility"] == "held_out"
    assert all(e["task_set_version"] == "v1" for e in gen.generate("v1", 0))


# ---- member: the prompt the v2 key is played with -----------------------------------
V2_PROMPT = ARENA_DIR.parents[1] / "players" / "prompts" / "reporting_completeness_v3.txt"


def test_v2_prompt_does_not_ask_for_an_effect_size_beside_r_or_b():
    """v1/v2 prompts list "r" among the tests that need an effect size; the v2 key treats r and
    b as effect sizes, so the prompt played on v2 must say so."""
    line = next(ln for ln in V2_PROMPT.read_text(encoding="utf-8").splitlines()
                if ln.startswith("- missing_effect_size:"))
    listed = line.split("reported with")[0]
    assert not re.search(r"\br\b", listed), line
    assert re.search(r"correlation r\b", line) and re.search(r"regression coefficient", line), line
