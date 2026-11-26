"""Scorer for significance-language-v1.

Matches player-flagged phrases to gold phrases, one to one, by the TEXT the prompt
demands, and computes:
  - detection precision/recall/F1 on locating the problem phrases;
  - category_accuracy = of located flags, fraction with the right category;
  - composite (primary) = f1 * category_accuracy;
  - brier = mean (confidence - correct)^2 over the player's flags, reported apart
    (lower is better), reading `confidence` as the probability that the flag (place
    and category) is right.

v2 (2026-11-11, d-5de7ba / d-76d165). v1 was f1 * (1 - ECE): the category the prompt
asks for (one of five named values) never entered the score, so every category wrong
at confidence 0 scored 1.0, and offsets alone decided credit although the prompt says
"Copy the offending phrase EXACTLY and give your best character offsets". Now a flag
is located by its `span.text`: it matches a gold phrase whose text it contains or is
contained in (whitespace and case ignored; the shorter at least 4 characters), or
shares a run of characters at least half their union. Offsets only break ties
(nearest char_start) and locate a flag alone only when it carries no text (then any
character overlap, as v1). Pairs are assigned one to one, same category first, so the
order of the flags never changes the score.

The T2 false-alarm trap is the key discriminator: the excerpt is built entirely
from clean controls (legitimate hedging, exact-significant claims, randomised
causal claims), so any flag is a false alarm that tanks precision -> F1 -> composite.

error_categories (arena.yaml): flag_missed (major), flag_false_alarm (major),
category_mislabel (minor).
"""
from __future__ import annotations


#: Names the scoring FORMULA this module implements, stamped into every record's
#: `instrument` block by framework/runner.py::_build_instrument. Two records with a
#: different formula_id are not comparable and must never be averaged into one
#: leaderboard row. Bump the suffix when the FORMULA changes; never when the code
#: merely moves.
#:
#: v1 "significance-language-F1xCAL-v1": f1 * (1 - ECE_5), offsets only.
#: v2: primary = f1 * category_accuracy, flags located by their text.
#: v3: as v2, but a flag's quote is located IN THE TASK INPUT and credited only where it
#: sits (d-b37565; see the block below).
#: v4 (2026-11-16, d-c011d5): primary unchanged. precision is None with no flag, recall None
#: with no gold flag, category_accuracy None with
#: no true positive: an empty denominator is not evaluated, never 1.0. A clean
#: task answered with no flag still scores 1.0: a correct true negative (adjudicated d-e13da3).
FORMULA_ID = "significance-language-F1xCAT-LOC-v4"

def _confidence(v):
    """A stated probability in [0, 1], or None when absent or not a number."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if 0.0 <= v <= 1.0 else None


def _norm(text) -> str:
    return " ".join(text.split()).casefold() if isinstance(text, str) else ""


def _as_span(obj: dict) -> tuple[int | None, int | None]:
    span = obj.get("span") or {}
    if not isinstance(span, dict):
        return None, None
    try:
        return int(span.get("char_start")), int(span.get("char_end"))
    except (TypeError, ValueError):
        return None, None


def _text(obj: dict) -> str:
    span = obj.get("span") if isinstance(obj, dict) else None
    return _norm(span.get("text")) if isinstance(span, dict) else ""


#: The prompt asks for "the exact offending PHRASE": a fragment of the gold phrase (one word
#: of "produced a significant change") is not the phrase, however unique (d-b37565).
QUOTE_MAY_BE_A_FRAGMENT = False


# ---------------------------------------------------------------- locating a quote (v3)
# v3 (2026-11-12, d-b37565). v2 compared a flag's quote with the gold phrase's TEXT only,
# so a quote of the same words at another place in the input (sl-t3-2-s0: "caused" in a
# control sentence), of one keyword, or of the whole input was credited. v3 finds the quote
# IN THE TASK INPUT and credits it only where it sits:
#   1. the quote must occur in the input verbatim, at least MIN_QUOTE_CHARS characters -
#      the prompt says to copy it EXACTLY. Ignored: whitespace, case, curly vs straight
#      quote marks and dashes, and quote marks or punctuation wrapped around the quote;
#   2. when it occurs more than once, the occurrence nearest the flag's char_start is the
#      one meant (models count characters loosely; an honest "caused" 17 characters off is
#      still the nearer "caused"); no usable offset, or a tie, locates nothing;
#   3. the located quote must stay inside the sentence that holds the gold phrase, and
#      either cover MORE than MIN_COVERAGE of it, or - where the scorer's prompt asks for a
#      substring rather than a phrase (QUOTE_MAY_BE_A_FRAGMENT, set beside FORMULA_ID) -
#      lie wholly inside it and be pinned to that place: it occurs only once in the input,
#      or the flag's own offsets overlap the occurrence (a distinctive fragment such as
#      "18 (12.0%)" of the clause "Of the 90 participants, 18 (12.0%) were excluded").
# A flag with no text is placed by its offsets, which then meet rule 3 as a quote would
# (consult 2026-11-12, Sonnet finding 1: an empty text spanning the whole input was credited
# by v2's any-overlap rule for offsets).
# Labelled limits (consult 2026-11-12, findings 3 and 6): a repeated quote whose offsets drift
# past the midpoint between two occurrences is placed on the wrong one; and "more than half"
# is counted in characters, so one word of a gold phrase passes for some span options
# ("significantly" of "significantly improved") and not others. Scoring a sentence id
# instead of a free quote would remove both (logged as a new task-set design). The phrase itself or its whole sentence names
#      the problem; a quote that runs into another sentence (a paragraph, the whole input)
#      names no single phrase. Chosen on the stored v1 records (2026-11-12): honest answers
#      often quote the whole sentence ("sleep duration drives memory consolidation" for the
#      gold "drives"), which a cap on extra characters wrongly rejected. "More than half"
#      refuses one word of a two-word gold phrase ("significant" for "marginally
#      significant"): the bare-keyword answer the quote_one_keyword probe plays.
# This block is kept IDENTICAL in significance-language-v1 and reporting-completeness-v1
# (framework/tests/test_quote_locate_parity.py): the Kaggle bundle copies scorer.py alone,
# so it cannot import a shared module.
MIN_QUOTE_CHARS = 4
MIN_COVERAGE = 0.5
_UNIFY = {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"}
_WRAP = " \"'.,;:!?"
_ABBREV = frozenset({"al", "vs", "fig", "figs", "eq", "cf", "e.g", "i.e", "approx", "no", "dr", "st", "resp"})


def _norm_with_map(text: str) -> tuple[str, list[int]]:
    """Whitespace-collapsed, casefolded text and, per character, its index in `text`."""
    out: list[str] = []
    idx: list[int] = []
    space = False
    for i, ch in enumerate(text):
        if ch.isspace():
            if space or not out:
                continue
            out.append(" ")
            idx.append(i)
            space = True
        else:
            for c in _UNIFY.get(ch, ch).casefold():
                out.append(c)
                idx.append(i)
            space = False
    while out and out[-1] == " ":
        out.pop()
        idx.pop()
    return "".join(out), idx


def _input_text(envelope) -> str:
    text = ((envelope or {}).get("input") or {}).get("text") if isinstance(envelope, dict) else None
    if not isinstance(text, str) or not text:
        raise ValueError("this scorer locates quoted phrases in the task input and needs the task "
                         "envelope (framework.scoring.dispatch.score_task passes it)")
    return text


def _locate_quote(quote, hint_start, norm_text: str, idx: list[int]) -> tuple[int, int, int] | None:
    """(start, end, pinned): where in the original input the quote sits, and whether that
    place is certain (the quote occurs once, or the flag's offsets overlap it); None when it
    is not found or cannot be placed."""
    q = " ".join("".join(_UNIFY.get(c, c) for c in quote).casefold().split()).strip(_WRAP) \
        if isinstance(quote, str) else ""
    if len(q) < MIN_QUOTE_CHARS:
        return None
    hits = []
    i = norm_text.find(q)
    while i != -1:
        hits.append((idx[i], idx[i + len(q) - 1] + 1, 0))
        i = norm_text.find(q, i + 1)
    if not hits:
        return None
    if len(hits) == 1:
        return (hits[0][0], hits[0][1], True)
    if not isinstance(hint_start, int) or isinstance(hint_start, bool):
        return None
    hits.sort(key=lambda h: (abs(h[0] - hint_start), h[0]))
    if abs(hits[0][0] - hint_start) == abs(hits[1][0] - hint_start):
        return None
    s, e, _ = hits[0]
    return (s, e, hint_start < e and s < hint_start + (e - s))


def _sentence_end(text: str, i: int) -> bool:
    """text[i] ends a sentence: a newline, or . ! ? followed by whitespace and then not a
    lower-case letter (so "e.g. the" and "p = .047" do not end one), or by the end; never
    the full stop of an abbreviation ("et al.", "vs.", "Fig.")."""
    ch = text[i]
    if ch == "\n":
        return True
    if ch not in ".!?":
        return False
    if ch == ".":
        k = i
        while k > 0 and not text[k - 1].isspace() and text[k - 1] not in "([{\"'":
            k -= 1
        if text[k:i].casefold() in _ABBREV:
            return False
    j = i + 1
    if j == len(text):
        return True
    if not text[j].isspace():
        return False
    while j < len(text) and text[j].isspace():
        j += 1
    return j == len(text) or not text[j].islower()


def _sentence_of(text: str, g0: int, g1: int) -> tuple[int, int]:
    """[start, end) of the sentence (or sentences) holding text[g0:g1], end mark included."""
    s = max(0, min(g0, len(text)))
    while s > 0 and not _sentence_end(text, s - 1):
        s -= 1
    e = max(s, min(len(text), g1) - 1)
    while e < len(text) and not _sentence_end(text, e):
        e += 1
    return s, min(len(text), e + 1)


def _covers(located: tuple[int, int, bool], g0: int, g1: int, text: str) -> bool:
    """The located quote names the gold phrase, within its sentence: more than half of it,
    or, where the prompt asks for a substring, a part of it pinned to that place."""
    s, e, pinned = located
    if g1 <= g0:
        return False
    s0, s1 = _sentence_of(text, g0, g1)
    if not (s0 <= s and e <= s1):
        return False
    inside = max(0, min(e, g1) - max(s, g0))
    return inside > MIN_COVERAGE * (g1 - g0) or (QUOTE_MAY_BE_A_FRAGMENT and pinned and g0 <= s and e <= g1)


def _locates(p: dict, g: dict, located, text: str) -> bool:
    """v3: a flag with text is credited where its quote sits in the input (`located`)."""
    if _text(p):
        g0, g1 = _as_span(g)
        return located is not None and None not in (g0, g1) and _covers(located, g0, g1, text)
    p0, p1 = _as_span(p)
    g0, g1 = _as_span(g)
    if None in (p0, p1, g0, g1) or p1 <= p0:
        return False
    return _covers((p0, p1, True), g0, g1, text)


def _distance(p: dict, g: dict) -> int:
    p0, g0 = _as_span(p)[0], _as_span(g)[0]
    return abs(p0 - g0) if p0 is not None and g0 is not None else 10**9


def score(player_output: dict, ground_truth: dict, *, envelope=None) -> dict:
    gold = ground_truth.get("flags", [])
    preds = [p for p in (player_output.get("flags") or []) if isinstance(p, dict)]
    text = _input_text(envelope)
    norm_text, idx = _norm_with_map(text)
    located = [_locate_quote((p.get("span") or {}).get("text") if isinstance(p.get("span"), dict) else None,
                             _as_span(p)[0], norm_text, idx) for p in preds]

    findings: list[dict] = []
    brier_terms: list[float] = []

    pairs = []
    for pi, p in enumerate(preds):
        for gi, g in enumerate(gold):
            if _locates(p, g, located[pi], text):
                pairs.append((0 if p.get("category") == g.get("category") else 1, _distance(p, g), pi, gi))
    pairs.sort()
    pred_to_gold: dict[int, int] = {}
    gold_matched = [False] * len(gold)
    for _, _, pi, gi in pairs:
        if pi in pred_to_gold or gold_matched[gi]:
            continue
        pred_to_gold[pi] = gi
        gold_matched[gi] = True

    tp = 0
    category_correct = 0
    for pi, p in enumerate(preds):
        p_start, p_end = _as_span(p)
        anchor = {"char_start": p_start, "char_end": p_end} if None not in (p_start, p_end) else None
        conf = _confidence(p.get("confidence"))
        gi = pred_to_gold.get(pi)
        right = gi is not None and p.get("category") == gold[gi].get("category")
        if conf is not None:
            brier_terms.append((conf - (1.0 if right else 0.0)) ** 2)
        if gi is None:
            findings.append({
                "category": "flag_false_alarm",
                "anchor": anchor,
                "evidence": str(p.get("category")),
            })
            continue
        tp += 1
        if right:
            category_correct += 1
        else:
            findings.append({
                "category": "category_mislabel",
                "anchor": anchor,
                "evidence": str(p.get("category")),
                "correct_value": gold[gi].get("category"),
            })

    # Unmatched gold flags are misses.
    for gi, g in enumerate(gold):
        if gold_matched[gi]:
            continue
        g_start, g_end = _as_span(g)
        anchor = None
        if g_start is not None and g_end is not None:
            anchor = {"char_start": g_start, "char_end": g_end}
        findings.append({
            "category": "flag_missed",
            "anchor": anchor,
            "correct_value": g.get("category"),
        })

    fp = len(preds) - tp
    fn = sum(1 for m in gold_matched if not m)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    category_accuracy = category_correct / tp if tp > 0 else 1.0
    composite = f1 * category_accuracy
    brier = sum(brier_terms) / len(brier_terms) if brier_terms else None

    return {
        "primary": composite,
        "breakdown": {
            "f1": f1,
            "precision": precision if (tp + fp) > 0 else None,
            "recall": recall if (tp + fn) > 0 else None,
            "category_accuracy": category_accuracy if tp > 0 else None,
            "brier": brier,
            "n_confidence": len(brier_terms),
            "composite": composite,
            "n_gold_flags": len(gold),
            "n_pred_flags": len(preds),
            "tp": tp, "fp": fp, "fn": fn,
        },
        "findings": findings,
    }
