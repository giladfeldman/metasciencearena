"""The one answer reader shared by our runner and the Kaggle export.

Stdlib only, on purpose: `framework.export_kaggle` copies this file VERBATIM into
every Kaggle bundle, so a Kaggle score and a metasciencearena.app score read a
model's reply with byte-identical code. A test asserts the bundled copy matches
this file; edit here, never in a bundle.
"""
from __future__ import annotations

import json
import re

class NoJsonAnswer(ValueError):
    """The reply holds no parseable JSON answer at all (prose only, or empty).

    Distinct from a cut-off or reasoning-only reply (a plain ValueError), so a reader that
    takes a prose reply as text (the PDF text-extraction arenas) can tell the two apart.
    """


#: Tags reasoning models wrap their thinking in. Only `<think>` was handled until d-c05073
#: (2026-12-02); a `<thinking>` draft was scored as the answer the same way.
REASONING_TAGS = ("think", "thinking", "reasoning", "thought")
_CLOSE_TAG_RE = re.compile(r"</(?:%s)>" % "|".join(REASONING_TAGS), re.IGNORECASE)
#: An OPENING tag that starts a line. A JSON string cannot hold a raw newline, so a tag at
#: the start of a line is never inside a JSON answer (`{"note": "<think>"}` stays an answer).
_OPEN_TAG_AT_LINE_START_RE = re.compile(r"(?:^|\n)[ \t]*<(?:%s)>" % "|".join(REASONING_TAGS), re.IGNORECASE)


def _whole_json_document(text: str):
    """The reply parsed whole when it IS one JSON object/array, else None (d-6fe73b).

    A CLI envelope whose `result` string quotes a closing reasoning tag must not be cut at the
    tag inside its string. Reasoning tags sit OUTSIDE the JSON (`<think>..</think>{...}`), so a
    reply that parses whole as an object or array has no reasoning wrapper to strip.
    """
    text = text.strip()
    if text[:1] not in ("{", "["):
        return None
    try:
        whole = json.loads(text)
    except json.JSONDecodeError:
        return None
    return whole if isinstance(whole, (dict, list)) else None


def _strip_reasoning(text: str) -> str:
    """What follows the LAST closing reasoning tag; raise when the reply ends inside one."""
    closes = list(_CLOSE_TAG_RE.finditer(text))
    if closes:
        text = text[closes[-1].end():].strip()
    # A reply that ENDS inside an unclosed reasoning block (cut off at the output ceiling
    # while still reasoning) has no answer at all; scanning it would score a draft from the
    # thinking (d-9f599b, 2026-11-15). After d-c05073 the tag may follow leading prose.
    if _OPEN_TAG_AT_LINE_START_RE.search(text):
        raise ValueError("reply ends inside an unclosed reasoning (<think>) block: no answer was given")
    return text


def unfinished_block_start(text: str) -> int | None:
    """Where an unfinished JSON block opens, when the text ENDS inside one; else None.

    d-c05073: a reply cut off at the output ceiling inside `{"deviations":[{...},{` has an
    outer `{` that never closes, and the balanced-block scan then returned the first complete
    INNER record as "the answer"; a complete draft before such a cut-off final block won the
    same way. Brackets are tracked only inside a block (prose quotes do not open strings), a
    mismatched closer abandons the block, and only an opener that looks like JSON counts
    (`{` before `"` or `}`, `[` before `{`, `[`, `"` or `]`), so prose such as a half-open
    interval "[0.2, 0.5)" is never read as a cut-off answer.
    """
    stack: list[int] = []
    in_str = escape = False
    for i, ch in enumerate(text):
        if not stack:
            if ch in "{[":
                stack.append(i)
            continue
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
        elif ch in "{[":
            stack.append(i)
        elif ch in "}]":
            if text[stack[-1]] + ch in ("{}", "[]"):
                stack.pop()
            else:
                stack = []  # malformed: not JSON, abandon this block
    # The OUTERMOST unclosed opener that looks like JSON. Not simply stack[0]: an unclosed
    # prose bracket before the answer ("[0.2, 0.5) ... {"deviations":[{..},{") sits at the
    # bottom of the stack and hid the cut-off block above it (consult 2026-12-02, C1-a).
    for start in stack:
        nxt = text[start + 1:].lstrip()[:1]
        if nxt in ('"', "}") if text[start] == "{" else nxt in ("{", "[", '"', "]"):
            return start
    return None


def extract_json_value(raw: str):
    """Parse the JSON value a CLI emitted, tolerating chatty model output.

    Text-CLI players (notably Opus, which sometimes wraps its answer in prose or
    emits a trailing sentence) do not always return *exactly* one bare JSON value
    on stdout. This permissively recovers the intended object/array:

      1. Strip a leading ```json … ``` fence, then try a strict ``json.loads``.
      2. Else scan for complete balanced ``{...}`` blocks anywhere in the text (then,
         only if there is none outside a complete array, ``[...]`` blocks) and take the
         LAST one (handles leading
         prose, a fence mid-text, and the ``Extra data`` case where a sentence trails
         the JSON).

    LAST complete answer wins (owner ruling 1, 2026-12-03, d-33d80d + d-a7a8c5): a reply
    that gives an answer, then "Corrected output:" and a second answer is scored on the
    second; a reply that repeats its answer scores the same either way. Blocks nested
    inside a complete block are never candidates, so the last INNER record of an answer is
    never taken for the answer. Every JSON-answer reader in the repository goes through
    this function (``extract_json_object`` for readers that need an object).

    Raises ``NoJsonAnswer`` (a ``ValueError``) when there is genuinely no JSON to parse
    (an empty response or a pure-prose refusal) so the runner records it as an honest
    error rather than a fabricated empty object; a cut-off or reasoning-only reply raises
    a plain ``ValueError``.
    """
    text = raw.strip()
    # 0. Reasoning models wrap a rehearsed draft answer in <think>...</think> (or
    # <thinking>, <reasoning>, <thought>); only what follows the LAST closing tag is the
    # answer. Parsing the first balanced block would score the draft (a rehearsed answer
    # once PASSED that way). A reply ending inside an unclosed block raises.
    whole = _whole_json_document(text)
    if whole is not None:
        return whole
    text = _strip_reasoning(text)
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
    # 1b. The reply ENDS inside an unfinished JSON block: it was cut off (or the model stopped
    # without closing it -- 19 of 43 stored cases, 2026-12-03 sweep) while writing its
    # answer, so no complete block in it is the answer -- not an inner record of the cut-off
    # block, and not a draft written before it (d-c05073).
    cut = unfinished_block_start(text)
    if cut is not None:
        raise ValueError(f"reply ends inside an unfinished JSON block opened at offset {cut} "
                         f"(cut off, or a closing bracket missing): no complete answer was given")
    # 2. The LAST *parseable* balanced {...} block anywhere in the text (else the last
    # [...] block). Try every candidate opening bracket, not just the first -- a non-JSON
    # brace like "{ignored}" in the prose must not abort the search. A parsed block is
    # skipped WHOLE (its inner records are not candidates), and a balanced block that does
    # not parse (e.g. an outer {"records": [...]} with `//` comments) is malformed AS A
    # WHOLE: its inner records must not be returned as the answer, by either bracket pass.
    dead_spans: list[tuple[int, int]] = []

    def _complete_blocks(open_ch: str, close_ch: str):
        found: list = []  # (start, end, value) of every complete top-level block
        search_from = 0
        while True:
            start = text.find(open_ch, search_from)
            if start == -1:
                return found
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
                            found.append((start, i + 1, json.loads(text[start : i + 1])))
                        except json.JSONDecodeError:
                            pass
                        # parsed or malformed, the block is consumed WHOLE
                        dead_spans.append((start, i + 1))
                        break
            search_from = start + 1

    objects = _complete_blocks("{", "}")
    arrays = _complete_blocks("[", "]")
    # An object that sits inside a complete array is a record of that array, not an answer
    # ('Here: [{"x": 1}, {"x": 2}]' is the array, never its last record).
    objects = [o for o in objects if not any(a0 <= o[0] and o[1] <= a1 for a0, a1, _ in arrays)]
    if objects:
        return objects[-1][2]
    if arrays:
        return arrays[-1][2]
    raise NoJsonAnswer(
        f"no parseable JSON in CLI output (len={len(raw)}): {raw.strip()[:200]!r}"
    )


def extract_json_object(raw: str) -> dict:
    """``extract_json_value`` for readers whose answer must be a JSON object.

    The same rules (reasoning stripped, a cut-off block refused, LAST complete answer
    wins); a reply whose answer is not an object raises ``NoJsonAnswer``.
    """
    value = extract_json_value(raw)
    if not isinstance(value, dict):
        raise NoJsonAnswer(f"the reply's JSON answer is a {type(value).__name__}, not an object")
    return value
