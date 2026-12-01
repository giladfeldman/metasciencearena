"""The one answer reader shared by our runner and the Kaggle export.

Stdlib only, on purpose: `framework.export_kaggle` copies this file VERBATIM into
every Kaggle bundle, so a Kaggle score and a metasciencearena.app score read a
model's reply with byte-identical code. A test asserts the bundled copy matches
this file; edit here, never in a bundle.
"""
from __future__ import annotations

import json


def extract_json_value(raw: str):
    """Parse the JSON value a CLI emitted, tolerating chatty model output.

    Text-CLI players (notably Opus, which sometimes wraps its answer in prose or
    emits a trailing sentence) do not always return *exactly* one bare JSON value
    on stdout. This permissively recovers the intended object/array:

      1. Strip a leading ```json … ``` fence, then try a strict ``json.loads``.
      2. Else scan for the first balanced ``{...}`` or ``[...]`` block anywhere in
         the text and parse that (handles leading prose, a fence mid-text, and the
         ``Extra data`` case where a sentence trails the JSON).

    Raises ``ValueError`` when there is genuinely no JSON to parse (an empty
    response or a pure-prose refusal) so the runner records it as an honest error
    rather than a fabricated empty object.
    """
    text = raw.strip()
    # 0. Reasoning models wrap a rehearsed draft answer in <think>...</think>; only
    # what follows the LAST closing tag is the answer. Parsing the first balanced
    # block would score the draft (a rehearsed answer once PASSED that way).
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1].strip()
    # 0b. A reply that ENDS inside an unclosed <think> block (cut off at the output
    # ceiling while still reasoning) has no answer at all. Scanning it would score a
    # draft from the thinking (d-9f599b, 2026-11-15). Only a block that OPENS the
    # remaining text counts, so "<think>" quoted inside a JSON answer is untouched.
    if text.startswith("<think>"):
        raise ValueError("reply ends inside an unclosed <think> block: no answer was given")
    # 1. Whole-output parse, after stripping a leading fence.
    candidate = text
    if candidate.startswith("```"):
        candidate = candidate.split("\n", 1)[-1]
        candidate = candidate.rsplit("```", 1)[0]
    candidate = candidate.strip()
    if candidate:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
    # 2. First *parseable* balanced {...} or [...] block anywhere in the text.
    # Try every candidate opening bracket, not just the first — a non-JSON brace
    # like "{ignored}" earlier in the prose must not abort the search.
    # A balanced block that does not parse (e.g. an outer {"records": [...]} with
    # `//` comments) is malformed AS A WHOLE: its inner records must not be returned
    # as if they were the answer, by either bracket pass.
    dead_spans: list[tuple[int, int]] = []

    def _first_balanced(open_ch: str, close_ch: str):
        search_from = 0
        while True:
            start = text.find(open_ch, search_from)
            if start == -1:
                return None
            inside = next((end for lo, end in dead_spans if lo <= start < end), None)
            if inside is not None:
                search_from = inside
                continue
            depth = 0
            in_str = False
            escape = False
            for i in range(start, len(text)):
                ch = text[i]
                if in_str:
                    if escape:
                        escape = False
                    elif ch == "\\":
                        escape = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == open_ch:
                    depth += 1
                elif ch == close_ch:
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(text[start : i + 1])
                        except json.JSONDecodeError:
                            dead_spans.append((start, i + 1))
                            break  # this block is malformed; skip all of it
            search_from = start + 1

    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        result = _first_balanced(open_ch, close_ch)
        if result is not None:
            return result
    raise ValueError(
        f"no parseable JSON in CLI output (len={len(raw)}): {raw.strip()[:200]!r}"
    )
