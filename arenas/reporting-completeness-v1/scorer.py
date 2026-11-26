"""Scorer for reporting-completeness-v1.

Matches player flags to gold flags by the TEXT the prompt demands, one to one, and
computes:
  - detection precision / recall / F1 over flagged defects
  - composite   = detection_f1
  - brier       = mean (confidence - correct)^2 over the player's flags, reported
                  apart (lower is better), reading `confidence` as the probability
                  that the flag is right

Matching (v3, 2026-11-12, d-b37565): as v2, but a flag's quote is located IN THE TASK
INPUT and credited only where it sits, inside the sentence of the gold defect and covering
more than half of it (see the "locating a quote" block). v2 compared texts only, so the
whole input, or one keyword, quoted once per category, was credited.

Matching (v2, 2026-11-11, d-f51adc): the prompt says "Copy the offending substring
EXACTLY and give your best character offsets", so a flag is located by its
`span.text`: it can match a gold defect whose text it contains or is contained in
(whitespace and case ignored; the shorter at least 4 characters), or with which it
shares a run of characters at least half their union (the text form of v1's
IoU >= 0.5). Offsets only break ties (nearest char_start) and are used
alone only when the flag carries no text (then: containment OR IoU >= 0.5, as v1).
Pairs are assigned one to one, a same-category pair before a mislabel and the
nearest before the farther, so the order of the flags never changes the score (v1
took the first overlapping gold flag). A flag on the right defect with the wrong
category is a false positive AND leaves that defect missed (v1 charged precision only).

The T2 false-alarm trap is the key discrimination: a paragraph where every test
is reported completely and precisely must yield ZERO flags. Flagging a clean
report shows up as flag_false_alarm and tanks precision.

Findings (must match arena.yaml#error_categories):
  flag_missed       (major) - a gold defect the player did not flag (false neg)
  flag_false_alarm  (major) - a player flag with no matching gold defect (false pos)
  category_mislabel (minor) - player flag matches a gold defect but wrong category
"""
from __future__ import annotations


#: Names the scoring FORMULA this module implements, stamped into every record's
#: `instrument` block by framework/runner.py::_build_instrument. Two records with a
#: different formula_id are not comparable and must never be averaged into one
#: leaderboard row. Bump the suffix when the FORMULA changes; never when the code
#: merely moves.
#:
#: v1 "reporting-completeness-F1xCAL-v1": detection_f1 * (1 - ECE_5), offsets only.
#: v2: primary = detection_f1, flags located by their text (see module docstring);
#: confidence reported apart as a Brier score.
#: v3: as v2, but a flag's quote is located IN THE TASK INPUT (d-b37565).
#: v4 (2026-11-16, d-c011d5): primary unchanged. precision is None with no flag, recall None
#: with no gold flag: an empty denominator is not evaluated, never 1.0. A clean
#: task answered with no flag still scores 1.0: a correct true negative (adjudicated d-e13da3).
FORMULA_ID = "reporting-completeness-F1-LOC-v4"


def _confidence(v):
    """A stated probability in [0, 1], or None when absent or not a number."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if 0.0 <= v <= 1.0 else None


def _norm(text) -> str:
    return " ".join(str(text).split()).casefold() if isinstance(text, str) else ""


def _bounds(span: dict) -> tuple[int, int]:
    try:
        a = int(span.get("char_start"))
        b = int(span.get("char_end"))
    except (TypeError, ValueError):
        return (0, -1)  # empty / invalid
    return (a, b) if b >= a else (b, a)


#: The prompt asks for "the exact offending SUBSTRING", and the key holds whole clauses: a
#: distinctive part of the clause ("18 (12.0%)") names the defect when it is pinned to that
#: place (d-b37565).
QUOTE_MAY_BE_A_FRAGMENT = True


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


def _start(span: dict):
    try:
        return int(span.get("char_start"))
    except (TypeError, ValueError):
        return None


def _locates(p_span: dict, g_span: dict, located, text: str) -> bool:
    """v3: a flag with text is credited where its quote sits in the input (`located`)."""
    if _norm(p_span.get("text")):
        g0, g1 = _bounds(g_span)
        return located is not None and _covers(located, g0, g1, text)
    p0, p1 = _bounds(p_span)
    g0, g1 = _bounds(g_span)
    return p1 > p0 and _covers((p0, p1, True), g0, g1, text)


def _distance(p_span: dict, g_span: dict) -> int:
    p0, g0 = _bounds(p_span)[0], _bounds(g_span)[0]
    return abs(p0 - g0)


def _span(obj) -> dict:
    span = obj.get("span") if isinstance(obj, dict) else None
    return span if isinstance(span, dict) else {}


def score(player_output: dict, ground_truth: dict, *, envelope=None) -> dict:
    gold_flags = list(ground_truth.get("flags", []))
    preds = [p for p in (player_output.get("flags") or []) if isinstance(p, dict)]
    text = _input_text(envelope)
    norm_text, idx = _norm_with_map(text)
    located = [_locate_quote(_span(p).get("text"), _start(_span(p)), norm_text, idx) for p in preds]

    findings: list[dict] = []
    brier_terms: list[float] = []

    # Every (prediction, gold) pair that names the same text, best pairs first.
    pairs = []
    for pi, p in enumerate(preds):
        for gi, g in enumerate(gold_flags):
            if _locates(_span(p), _span(g), located[pi], text):
                same = p.get("category") == g.get("category")
                pairs.append((0 if same else 1, _distance(_span(p), _span(g)), pi, gi))
    pairs.sort()
    pred_to_gold: dict[int, int] = {}
    gold_taken: set[int] = set()
    for _, _, pi, gi in pairs:
        if pi in pred_to_gold or gi in gold_taken:
            continue
        pred_to_gold[pi] = gi
        gold_taken.add(gi)

    tp = fp = 0
    category_mislabels = 0
    gold_found: set[int] = set()
    for pi, p in enumerate(preds):
        p_span = _span(p)
        conf = _confidence(p.get("confidence"))
        gi = pred_to_gold.get(pi)
        right = gi is not None and p.get("category") == gold_flags[gi].get("category")
        if conf is not None:
            brier_terms.append((conf - (1.0 if right else 0.0)) ** 2)
        if gi is None:
            fp += 1
            findings.append({
                "category": "flag_false_alarm",
                "anchor": {"char_start": _bounds(p_span)[0], "char_end": _bounds(p_span)[1]},
                "evidence": str(p_span.get("text", "")),
            })
        elif right:
            tp += 1
            gold_found.add(gi)
        else:
            fp += 1
            category_mislabels += 1
            g_span = _span(gold_flags[gi])
            findings.append({
                "category": "category_mislabel",
                "anchor": {"char_start": _bounds(g_span)[0], "char_end": _bounds(g_span)[1]},
                "evidence": str(p.get("category")),
                "correct_value": str(gold_flags[gi].get("category")),
            })

    # Any gold defect not found with its category is a miss (a mislabel included).
    fn = 0
    for gi, g in enumerate(gold_flags):
        if gi not in gold_found:
            fn += 1
            findings.append({
                "category": "flag_missed",
                "anchor": {"char_start": _bounds(_span(g))[0], "char_end": _bounds(_span(g))[1]},
                "correct_value": str(g.get("category")),
            })

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    detection_f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    composite = detection_f1
    brier = sum(brier_terms) / len(brier_terms) if brier_terms else None

    return {
        "primary": composite,
        "breakdown": {
            "detection_f1": detection_f1,
            "precision": precision if (tp + fp) > 0 else None,
            "recall": recall if (tp + fn) > 0 else None,
            "brier": brier,
            "n_confidence": len(brier_terms),
            "composite": composite,
            "n_gold_flags": len(gold_flags),
            "n_pred_flags": len(preds),
            "tp": tp, "fp": fp, "fn": fn,
            "category_mislabels": category_mislabels,
        },
        "findings": findings,
    }
