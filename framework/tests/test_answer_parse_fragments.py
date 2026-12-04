"""d-c05073 (2026-12-02): text that is not the reply's final answer must never be scored.

Mechanism: the lenient reader returns SOME parseable JSON from the reply, so any text that
contains a well-formed fragment -- an inner record of a cut-off answer, a draft, a reasoning
block -- is scored as if it were the answer. Members of the class, one test each:

  M1  a cut-off outer block: '{"deviations":[{...},{' returned the first inner record;
  M1b the same with an outer array;
  M2  a complete draft block before an unfinished final block won;
  M3  <thinking> / <reasoning> / <thought> blocks were not stripped (only <think> was);
  M4  an unclosed reasoning tag after leading prose was not caught (only at the start);
  M5  the agentic adapter's own reader returned the LAST INNER object of an answer;
  M6  the adapter's reasoning-echo check matched only an exact copy (prefix/suffix missed).

Controls keep what must still parse: prose brackets after a complete answer (a half-open
interval "[0.2, 0.5)"), a tag inside a JSON string, a complete answer cut at the ceiling.
The self-corrected reply that holds TWO complete answers is d-33d80d / d-a7a8c5, decided by
owner ruling 1 (2026-12-03, last complete answer wins): test_answer_parse_last_answer_wins.py.
"""
from __future__ import annotations

import pytest

from framework.answer_parse import extract_json_value

CUT = '{"deviations": [{"type": "sample", "detail": "n"}, {"type": "anal'


def test_m1_cut_off_outer_object_is_not_mined_for_an_inner_record():
    with pytest.raises(ValueError, match="unfinished"):
        extract_json_value(CUT)


def test_m1_cut_off_outer_object_after_prose_and_fence():
    with pytest.raises(ValueError, match="unfinished"):
        extract_json_value("Here is the answer:\n```json\n" + CUT)


def test_m1b_cut_off_outer_array_is_not_mined_for_an_inner_record():
    with pytest.raises(ValueError, match="unfinished"):
        extract_json_value('[{"a": 1}, {"b": 2}, {"c": ')


def test_m2_complete_draft_before_an_unfinished_final_block_does_not_win():
    raw = 'Draft: {"verdict": "pass"}\nFinal answer:\n{"verdict": "fail", "reasons": ["x", '
    with pytest.raises(ValueError, match="unfinished"):
        extract_json_value(raw)


@pytest.mark.parametrize("tag", ["thinking", "reasoning", "thought", "THINK"])
def test_m3_other_reasoning_tags_are_stripped(tag):
    raw = f'<{tag}>draft: {{"verdict": "pass"}}</{tag}>\n{{"verdict": "fail"}}'
    assert extract_json_value(raw) == {"verdict": "fail"}


@pytest.mark.parametrize("tag", ["think", "thinking", "reasoning", "thought"])
def test_m3_reply_ending_inside_any_reasoning_tag_raises(tag):
    with pytest.raises(ValueError, match="reasoning"):
        extract_json_value(f'<{tag}>draft: {{"verdict": "pass"}} but wait')


def test_m4_unclosed_reasoning_after_leading_prose_raises():
    with pytest.raises(ValueError, match="reasoning"):
        extract_json_value('Okay, let me work through this.\n<think>\ndraft {"verdict": "pass"}')


# ---- controls: these must keep parsing exactly as before -----------------------------------

def test_control_prose_interval_after_a_complete_answer_is_not_a_cut_off():
    raw = '{"ci": [0.2, 0.5]}\nNote: the interval is [0.2, 0.5) when open.'
    assert extract_json_value(raw) == {"ci": [0.2, 0.5]}


def test_control_reasoning_tag_inside_a_json_string_is_not_a_block():
    assert extract_json_value('Answer: {"note": "<thinking> tag"}') == {"note": "<thinking> tag"}


def test_control_complete_answer_then_prose_still_parses():
    assert extract_json_value('{"a": [{"b": 1}]}\nThat is all.') == {"a": [{"b": 1}]}


def test_control_brace_in_prose_before_the_answer_is_skipped():
    assert extract_json_value('Use {x} notation. {"ok": true}') == {"ok": True}


def test_control_two_complete_answers_last_wins_owner_ruling_1():
    # d-33d80d / d-a7a8c5, owner ruling 1 (2026-12-03): the LAST complete answer is scored,
    # in every reader (one test per reader: test_answer_parse_last_answer_wins.py).
    raw = '{"v": 1}\nCorrected output:\n{"v": 2}'
    assert extract_json_value(raw) == {"v": 2}


# ---- M5: the agentic container adapter's own reader --------------------------------------

def test_m5_agentic_reader_returns_the_whole_answer_not_its_last_inner_record():
    from players.adapters.agentic_container import _last_json_object
    raw = 'Done. Final answer:\n{"effects": [{"d": 0.1}, {"d": 0.2}]}\nThanks.'
    assert _last_json_object(raw) == {"effects": [{"d": 0.1}, {"d": 0.2}]}


def test_m5_agentic_reader_keeps_the_last_of_several_complete_answers():
    from players.adapters.agentic_container import _last_json_object
    raw = 'step: {"tool": "ls"}\nfinal: {"effects": [{"d": 0.3}]}'
    assert _last_json_object(raw) == {"effects": [{"d": 0.3}]}


def test_m5_agentic_reader_refuses_a_cut_off_final_answer():
    from players.adapters.agentic_container import _last_json_object
    assert _last_json_object('final: {"effects": [{"d": 0.1}, {"d": ') is None


# ---- M6: reasoning echo with a prefix or suffix ------------------------------------------

@pytest.mark.parametrize("content", [
    "Answer draft:\nLet me think. " + "x" * 200,            # prefix + reasoning
    ("Let me think. " + "x" * 200)[:150],                   # a truncated copy
])
def test_m6_content_that_contains_or_is_cut_from_the_reasoning_is_an_echo(content):
    from players.adapters.openai_compatible import _content_echoes_reasoning
    raw = {"choices": [{"message": {"content": content,
                                     "reasoning_content": "Let me think. " + "x" * 200}}]}
    assert _content_echoes_reasoning(raw, content)


def test_m6_control_an_answer_distinct_from_the_reasoning_is_not_an_echo():
    from players.adapters.openai_compatible import _content_echoes_reasoning
    raw = {"choices": [{"message": {"content": '{"ok": true}',
                                     "reasoning_content": "Let me think. " + "x" * 200}}]}
    assert not _content_echoes_reasoning(raw, '{"ok": true}')


def test_m6_control_a_short_reasoning_quoted_in_an_answer_is_not_an_echo():
    # a model whose whole reasoning was "OK." must not have every answer containing "OK." refused
    from players.adapters.openai_compatible import _content_echoes_reasoning
    raw = {"choices": [{"message": {"content": '{"note": "OK."}', "reasoning_content": "OK."}}]}
    assert not _content_echoes_reasoning(raw, '{"note": "OK."}')


def test_m6_reasoning_copied_before_a_real_answer_is_dropped_before_parsing():
    from players.adapters.openai_compatible import _drop_echoed_reasoning
    reasoning = 'Let me think. draft {"ok": false} ' + "x" * 200
    content = reasoning + ' {"ok": true}'
    raw = {"choices": [{"message": {"content": content, "reasoning_content": reasoning}}]}
    assert _drop_echoed_reasoning(raw, content).strip() == '{"ok": true}'
    # control: a content that does not contain the reasoning is untouched
    assert _drop_echoed_reasoning(raw, '{"ok": true}') == '{"ok": true}'


# ---- consult 2026-12-02 (Sonnet, round 1): members the first fix missed --------------------

def test_c1a_unclosed_prose_bracket_before_a_cut_off_answer_does_not_hide_it():
    raw = 'Ranges like [0.2, 0.5) are half-open.\n{"deviations":[{"type":"a"},{"type":'
    with pytest.raises(ValueError, match="unfinished"):
        extract_json_value(raw)


def test_c1b_agentic_reader_skips_a_malformed_top_level_answer_whole():
    from players.adapters.agentic_container import _last_json_object
    assert _last_json_object('{"effects":[{"d":0.1},{"d":0.2},]}') is None


def test_c1b_agentic_reader_does_not_return_records_of_a_top_level_array():
    from players.adapters.agentic_container import _last_json_object
    assert _last_json_object('Here: [{"d":1},{"d":2}] done') is None


def test_c1d_a_correct_answer_also_written_inside_the_reasoning_is_not_an_echo():
    from players.adapters.openai_compatible import _content_echoes_reasoning
    ans = ('{"verdict": "fail", "reasons": ["the reported p does not match the statistic", '
           '"df inconsistent"], "n": 12345}')
    raw = {"choices": [{"message": {"content": ans,
                                     "reasoning_content": "Let me check. So final answer: " + ans + " Done."}}]}
    assert not _content_echoes_reasoning(raw, ans)


def test_c1c_stats_pdf_reader_refuses_a_draft_fence_before_a_cut_off_final_answer():
    from players.adapters.llm_stats_pdf import _load
    raw = 'Draft:\n```json\n{"results": [{"p": 0.01}]}\n```\nFinal:\n```json\n{"results": [{"p": 0.02}, {"p": '
    assert _load(raw) is None


def test_c1c_stats_pdf_reader_reads_past_a_reasoning_block():
    from players.adapters.llm_stats_pdf import _load
    assert _load('<thinking>```json\n{"results": []}\n```</thinking>\n{"results": [{"p": 0.5}]}') == {
        "results": [{"p": 0.5}]}


def test_c1c_pdf_text_reader_does_not_score_a_cut_off_json_answer_as_page_text():
    from players.adapters.llm_pdf import _coerce_output
    with pytest.raises(ValueError, match="cut off"):
        _coerce_output('{"full_text": "Introduction. The study')


def test_c1c_control_pdf_text_reader_still_takes_plain_prose_as_page_text():
    from players.adapters.llm_pdf import _coerce_output
    assert _coerce_output("Introduction. The study [1] found (a) and {b}.")["full_text"].startswith("Introduction")
