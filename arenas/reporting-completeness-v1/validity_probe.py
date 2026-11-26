"""Scoring-validity probe (framework/validity.py). Audit 2026-11-07."""
import json
from pathlib import Path
import re


def oracle(env, gold):
    return {"flags": [{"span": dict(f["span"]), "category": f["category"], "confidence": 1.0} for f in gold["flags"]]}


def _shift(k):
    """Verbatim text and category right, offsets miscounted by k. The prompt demands the exact text and
    only asks for best-effort character offsets."""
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


def _rotate_category(a, e, g):
    if not a["flags"]:
        return None
    cats = sorted({f["category"] for gg in [g] for f in gg["flags"]} | {"missing_ci", "imprecise_p"})
    for f in a["flags"]:
        f["category"] = cats[(cats.index(f["category"]) + 1) % len(cats)]
    return a


def _drop_first(a, e, g):
    if not a["flags"]:
        return None
    a["flags"].pop(0)
    return a


def _garble_text(a, e, g):
    hit = False
    for f in a["flags"]:
        if "text" in f["span"]:
            f["span"]["text"], hit = "XXXX", True
    return a if hit else None


EQUIVALENT = {"reverse_order": _reverse, "offsets_off_by_3": _shift(3), "offsets_off_by_10": _shift(10)}
CORRUPTIONS = {"rotate_category": _rotate_category, "drop_a_flag": _drop_first, "garble_span_text": _garble_text}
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


WRONG = {"quote_the_whole_input": _quote_the_whole_input, "quote_one_keyword": _quote_one_keyword}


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
#: every_sentence is priced by F1, not by locating: one gold defect among ~9 sentences gives
#: 1 hit in 17 flags, F1 = 2/18 = 0.111. Measured 2026-11-12 on v1 and 25 public seeds:
#: max 0.1111, mean 0.054. The bar stays at that arithmetic, so a scorer that credited a
#: second sentence would fail it.
WRONG_CEILINGS = {"every_sentence": 0.112}
# Both pass under v3 (d-b37565, 2026-11-12): a quote is located in the input and must stay
# inside the sentence that holds the gold defect, covering more than half of it.


def units(output):
    """Per task: which defect categories the player raised at all (location-free)."""
    cats = {f.get("category") for f in output.get("flags", [])}
    return {c: c in cats for c in _CATEGORIES}


def gold_units(gold):
    cats = {f["category"] for f in gold["flags"]}
    return {c: c in cats for c in _CATEGORIES}


_CATEGORIES = tuple(json.loads((Path(__file__).parent / "schemas" / "output.schema.json").read_text(
    encoding="utf-8"))["properties"]["flags"]["items"]["properties"]["category"]["enum"])


UNGRADED = {"flags.[].span.char_start": "v3 locates a flag by its text in the input; offsets only choose among repeated occurrences and pin a repeated fragment (the prompt asks for best-effort offsets; d-f51adc, d-b37565)",
            "flags.[].span.char_end": "used only for a flag that carries no text (d-b3adaf)",
            "flags.[].confidence": "confidence reported only as the Brier column (owner decision 2026-11-08; d-76d165)"}
