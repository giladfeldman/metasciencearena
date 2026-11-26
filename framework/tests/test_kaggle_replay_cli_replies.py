"""kaggle_replay reads Claude CLI replies (2026-11-08).

SPRITE task set v2 was played only by Claude CLI players, whose raw reply is the
`claude --print --output-format json` envelope. The replay skipped every one of them
("api_type cli:claude": 72), so SPRITE's site-vs-Kaggle parity rested on zero replies.
"""
import json

from framework.kaggle_replay import _SUPPORTED_API_TYPES, _reply_text
from framework.player_adapter import SubprocessCliAdapter


def test_the_cli_reply_is_the_text_the_adapter_parses():
    answer = '{"records": [{"stat_id": "s1", "flagged": false, "issue_kind": null, "confidence": 0.9}]}'
    stdout = json.dumps({"type": "result", "result": answer, "usage": {"input_tokens": 3, "output_tokens": 5}})
    assert "cli:claude" in _SUPPORTED_API_TYPES
    assert _reply_text({"cli": {"stdout": stdout, "stderr": ""}}, "cli:claude") == answer
    adapter = SubprocessCliAdapter.__new__(SubprocessCliAdapter)
    assert adapter._unwrap_claude_envelope(stdout) == answer


def test_a_cli_reply_without_an_envelope_is_not_guessed():
    assert _reply_text({"cli": {"stdout": "plain text"}}, "cli:claude") is None
    assert _reply_text({"cli": {"stdout": json.dumps({"usage": {}})}}, "cli:claude") is None
    assert _reply_text({}, "cli:claude") is None
