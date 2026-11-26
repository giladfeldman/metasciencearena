"""Scoring-validity probe (framework/validity.py). Audit 2026-11-08."""
import re


def oracle(env, gold):
    return {"flags": [{"span": dict(f["span"]), "category": f["category"], "confidence": 1.0} for f in gold["flags"]]}


def _shift(k):
    """Verbatim phrase and category right, offsets miscounted by k (the prompt demands the exact phrase)."""
    def fn(a, e, g):
        if not a["flags"]:
            return None
        for f in a["flags"]:
            f["span"]["char_start"] += k
            f["span"]["char_end"] += k
        return a
    return fn


def _reverse(a, e, g):
    if len(a["flags"]) < 2:
        return None
    a["flags"].reverse()
    return a


def _cats(g):
    return sorted({f["category"] for f in g["flags"]} | {"spin_overclaim", "causal_language", "trend_as_effect"})


def _wrong_category(conf):
    def fn(a, e, g):
        if not a["flags"]:
            return None
        cats = _cats(g)
        for f in a["flags"]:
            f["category"] = cats[(cats.index(f["category"]) + 1) % len(cats)]
            f["confidence"] = conf
        return a
    return fn


def _drop_all(a, e, g):
    if not a["flags"]:
        return None
    a["flags"] = []
    return a


def _garble_text(a, e, g):
    if not a["flags"]:
        return None
    for f in a["flags"]:
        f["span"]["text"] = "XXXX"
    return a


EQUIVALENT = {"reverse_order": _reverse, "offsets_off_by_8": _shift(8), "offsets_off_by_20": _shift(20)}
CORRUPTIONS = {"drop_all_flags": _drop_all, "wrong_category": _wrong_category(1.0), "garble_span_text": _garble_text}
WRONG = {"every_category_wrong_at_zero_confidence": _wrong_category(0.0)}
WRONG_CEILING = 0.5
def _quote_the_whole_input(a, e, g):
    """Locates nothing: one flag per gold category, each quoting the entire input
    (consult 2026-11-11, Sonnet finding 2). A careful reader scores it near 0."""
    if not g["flags"]:
        return None
    text = e["input"]["text"]
    return {"flags": [{"span": {"text": text, "char_start": 0, "char_end": len(text)},
                       "category": c, "confidence": 1.0}
                      for c in sorted({f["category"] for f in g["flags"]})]}


def _quote_one_keyword(a, e, g):
    """Locates nothing: one flag per gold category, each quoting the bare word "significant"
    (2026-11-11 review, same class as quote_the_whole_input). Measured on task set v1 before
    labelling: mean primary 0.267 (significance-language) and 0.113 (reporting-completeness)."""
    if not g["flags"]:
        return None
    return {"flags": [{"span": {"text": "significant", "char_start": 0, "char_end": 11},
                       "category": c, "confidence": 1.0}
                      for c in sorted({f["category"] for f in g["flags"]})]}


WRONG["quote_the_whole_input"] = _quote_the_whole_input
WRONG["quote_one_keyword"] = _quote_one_keyword


def _empty_text_whole_input(a, e, g):
    """Locates nothing: one flag per gold category with NO quote and offsets spanning the whole
    input (consult 2026-11-12, Sonnet finding 1: v2 credited it 1.0 by any-overlap)."""
    if not g["flags"]:
        return None
    n = len(e["input"]["text"])
    return {"flags": [{"span": {"text": "", "char_start": 0, "char_end": n},
                       "category": c, "confidence": 1.0}
                      for c in sorted({f["category"] for f in g["flags"]})]}


def _every_sentence(a, e, g):
    """Locates nothing: every sentence of the input flagged under every gold category
    (consult 2026-11-12, attack on the brief). The whole-sentence allowance must not let a
    shotgun answer through; F1's precision has to price it."""
    if not g["flags"]:
        return None
    text = e["input"]["text"]
    flags = []
    for m in re.finditer(r"[^.!?\n]+[.!?]?", text):
        s = m.group(0).strip()
        if len(s) < 4:
            continue
        i = text.index(s, m.start())
        for c in sorted({f["category"] for f in g["flags"]}):
            flags.append({"span": {"text": s, "char_start": i, "char_end": i + len(s)},
                          "category": c, "confidence": 1.0})
    return {"flags": flags} if flags else None


WRONG["empty_text_whole_input"] = _empty_text_whole_input
WRONG["every_sentence"] = _every_sentence
# Both pass under v3 (d-b37565, 2026-11-12): a quote is located in the input and must stay
# inside the sentence that holds the gold phrase.


UNGRADED = {"flags.[].span.char_end": "used only for a flag that carries no text (d-b3adaf)",
            "flags.[].confidence": "confidence reported only as the Brier column (owner decision 2026-11-08; d-76d165)"}
