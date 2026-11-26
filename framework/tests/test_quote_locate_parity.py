"""The v3 quote-locating rule (d-b37565): one block, two scorers, one member test each.

The mechanism: a flag's quote was compared with the gold phrase's TEXT only, so a quote
credited a gold phrase it does not point at. Members tested here, on hand-built inputs:
  1. the same words at another place in the input (sl-t3-2-s0, "caused" in a control);
  2. the whole input quoted;
  3. one keyword that occurs more than once, at a guessed offset;
  4. a quote running past the gold phrase's sentence;
and the honest shapes that must keep credit:
  5. the gold phrase's whole sentence;
  6. a distinctive fragment of a gold clause, where the prompt asks for a substring;
  7. an exact quote with loose offsets, nearest occurrence.
A scorer called without the task input refuses (no silent text-only fallback).
"""
import importlib.util
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ARENAS = ("significance-language-v1", "reporting-completeness-v1")
START = "# ---------------------------------------------------------------- locating a quote (v3)"


def _scorer(arena):
    name = f"_parity_{arena.replace('-', '_')}"
    spec = importlib.util.spec_from_file_location(name, ROOT / "arenas" / arena / "scorer.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _block(arena):
    src = (ROOT / "arenas" / arena / "scorer.py").read_text(encoding="utf-8")
    a = src.index(START)
    m = re.search(r"\n\ndef _covers\(.*?\n(?=\n\n)", src[a:], re.S)
    assert m, f"{arena}: no _covers after the locate block"
    return src[a:a + m.end()]


def test_the_block_is_identical_in_both_scorers():
    a, b = (_block(x) for x in ARENAS)
    assert a == b


TEXT = ("In this survey, higher use caused lower self-esteem. Because participants were "
        "randomly assigned, the manipulation caused the change. Of the 90 participants, "
        "18 (12.0%) were excluded. The effect was marginally significant (p = .067), and a "
        "second test was significant (p = .003).")


def _span(text, sub, nth=0):
    i = -1
    for _ in range(nth + 1):
        i = TEXT.index(sub, i + 1)
    return {"text": text if text is not None else sub, "char_start": i, "char_end": i + len(sub)}


def _flag(cat, span):
    return {"category": cat, "span": span, "confidence": 1.0}


ENV = {"input": {"text": TEXT}}
CAUSED = _span(None, "caused")                              # gold: the first "caused"
CLAUSE = _span(None, "Of the 90 participants, 18 (12.0%) were excluded")
MARGINAL = _span(None, "marginally significant")


def _primary(arena, gold_span, cat, pred_span, env=ENV):
    sc = _scorer(arena)
    gt = {"flags": [{"category": cat, "span": gold_span}]}
    return sc.score({"flags": [_flag(cat, pred_span)]}, gt, envelope=env)["primary"]


# ---- consult 2026-11-12 (Sonnet, docs/consults/2026-11-12-quote-locate) regressions

@pytest.mark.parametrize("arena", ARENAS)
def test_consult_f1_an_empty_quote_spanning_the_whole_input_earns_nothing(arena):
    """Finding 1: a flag with no text was placed by its offsets under v2's any-overlap rule,
    so offsets 0..len(input) credited every gold phrase."""
    pred = {"text": "", "char_start": 0, "char_end": len(TEXT)}
    assert _primary(arena, CAUSED, "causal_overclaim", pred) == 0.0
    exact = {"text": "", "char_start": CAUSED["char_start"], "char_end": CAUSED["char_end"]}
    assert _primary(arena, CAUSED, "causal_overclaim", exact) == 1.0


SECOND_P = _span(None, "a second test was significant (p = .003)")


@pytest.mark.parametrize("arena,credited", [("significance-language-v1", 0.0), ("reporting-completeness-v1", 1.0)])
def test_consult_f4_a_repeated_fragment_pinned_by_its_offsets_counts_where_substrings_do(arena, credited):
    """Finding 4: "significant (p = ." occurs twice; with offsets on the second one it names
    that clause. Only a fragment arena credits a part of the gold clause."""
    frag = "significant (p = ."
    pred = _span(frag, frag, nth=1)
    assert TEXT.count(frag) == 2
    assert _primary(arena, SECOND_P, "imprecise_p", pred) == credited
    # the same fragment with offsets on the OTHER occurrence names nothing
    assert _primary(arena, SECOND_P, "imprecise_p", _span(frag, frag, nth=0)) == 0.0


@pytest.mark.parametrize("arena", ARENAS)
def test_consult_f5_curly_quote_marks_around_an_exact_quote_keep_credit(arena):
    """Finding 5: models wrap quotes in curly marks or keep the closing punctuation."""
    sub = "In this survey, higher use caused lower self-esteem"
    pred = _span("“" + sub + ".”", sub)
    assert _primary(arena, CAUSED, "causal_overclaim", pred) == 1.0


ETAL = ("As Smith et al. (2020) showed in a survey, screen time caused poor sleep. "
        "A second paragraph follows here.")


@pytest.mark.parametrize("arena", ARENAS)
def test_consult_f7_et_al_does_not_end_a_sentence(arena):
    """Finding 7: "et al." was read as a sentence end, so the honest whole sentence ran
    "past" its own sentence."""
    i = ETAL.index("caused")
    gold = {"text": "caused", "char_start": i, "char_end": i + 6}
    sub = "As Smith et al. (2020) showed in a survey, screen time caused poor sleep."
    pred = {"text": sub, "char_start": 0, "char_end": len(sub)}
    assert _primary(arena, gold, "causal_overclaim", pred, env={"input": {"text": ETAL}}) == 1.0


@pytest.mark.parametrize("arena", ARENAS)
def test_same_words_at_another_place_earn_nothing(arena):
    pred = _span("the manipulation caused the change", "the manipulation caused the change")
    assert _primary(arena, CAUSED, "causal_overclaim", pred) == 0.0
    second = _span("caused", "caused", nth=1)
    assert _primary(arena, CAUSED, "causal_overclaim", second) == 0.0


@pytest.mark.parametrize("arena", ARENAS)
def test_the_whole_input_earns_nothing(arena):
    pred = {"text": TEXT, "char_start": 0, "char_end": len(TEXT)}
    assert _primary(arena, CAUSED, "causal_overclaim", pred) == 0.0


@pytest.mark.parametrize("arena", ARENAS)
def test_a_repeated_keyword_at_a_guessed_offset_earns_nothing(arena):
    pred = {"text": "significant", "char_start": 0, "char_end": 11}
    assert _primary(arena, MARGINAL, "marginal_significance", pred) == 0.0


@pytest.mark.parametrize("arena", ARENAS)
def test_a_quote_past_the_sentence_earns_nothing(arena):
    sub = "caused lower self-esteem. Because participants"
    assert _primary(arena, CAUSED, "causal_overclaim", _span(sub, sub)) == 0.0


@pytest.mark.parametrize("arena", ARENAS)
def test_the_whole_sentence_keeps_credit(arena):
    sub = "In this survey, higher use caused lower self-esteem."
    assert _primary(arena, CAUSED, "causal_overclaim", _span(sub, sub)) == 1.0


@pytest.mark.parametrize("arena,credited", [("significance-language-v1", 0.0), ("reporting-completeness-v1", 1.0)])
def test_a_unique_fragment_counts_only_where_the_prompt_asks_for_a_substring(arena, credited):
    """reporting-completeness asks for "the offending substring", significance-language for
    "the offending phrase" (one word of "produced a significant change" is not the phrase)."""
    assert _primary(arena, CLAUSE, "percent_count_mismatch", _span("18 (12.0%)", "18 (12.0%)")) == credited
    assert _scorer(arena).QUOTE_MAY_BE_A_FRAGMENT is bool(credited)


@pytest.mark.parametrize("arena", ARENAS)
def test_an_exact_quote_with_loose_offsets_keeps_credit(arena):
    pred = dict(CAUSED, char_start=CAUSED["char_start"] - 17, char_end=CAUSED["char_end"] - 17)
    assert _primary(arena, CAUSED, "causal_overclaim", pred) == 1.0


@pytest.mark.parametrize("arena", ARENAS)
def test_a_scorer_without_the_task_input_refuses(arena):
    sc = _scorer(arena)
    gt = {"flags": [{"category": "causal_overclaim", "span": CAUSED}]}
    with pytest.raises(ValueError):
        sc.score({"flags": []}, gt)
