"""Is the model a provider says it served the model we asked for? (d-2ee7b7, 2026-12-02)

One rule for every consumer. Before this module the runner compared the served name with the
registry's ``player_version`` verbatim (so every Claude CLI record, ``claude-cli/claude-x`` vs
``claude-x``, was flagged), while ``arenas/code-paper-consistency-v1/tools/evaluate.py`` had its
own, correct comparison; and no publishing step read the runner's flag at all.

The requested model is, in order: the API model keys (``gemini_model``, ``openai_model``,
``anthropic_model``, ``codex_model``), the ``--model``/``-m`` of a CLI player's
``cli_command``, else ``player_version``. Names are compared after the provider path
(``private/nvidia/x`` is ``x``), case-insensitively. A requested name ending in ``-latest`` is a
provider alias: the served name must be the alias's words in order with only version numbers
added (``gemini-flash-lite-latest`` served as ``gemini-3.5-flash-lite``); a sibling with another
word is refused.
"""
from __future__ import annotations

import re

_API_KEYS = ("gemini_model", "openai_model", "anthropic_model", "codex_model")


def _cli_model(cmd) -> str | None:
    if isinstance(cmd, str):
        cmd = cmd.split()
    if not isinstance(cmd, (list, tuple)):
        return None
    toks = [str(t) for t in cmd]
    for i, t in enumerate(toks):
        if t in ("--model", "-m") and i + 1 < len(toks):
            return toks[i + 1]
        if t.startswith("--model="):
            return t.split("=", 1)[1]
    return None


def requested_model(entry: dict) -> str:
    for k in _API_KEYS:
        v = entry.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return (_cli_model(entry.get("cli_command")) or entry.get("player_version") or "").strip()


def model_words(name: str) -> list[str]:
    """The words of a model name in order, version numbers left out."""
    return [t for t in re.findall(r"[a-z0-9]+", name.lower()) if not t.isdigit()]


def _bare(name: str) -> str:
    return name.strip().lower().rsplit("/", 1)[-1]


def served_model_problem(entry: dict, served: str | None) -> str | None:
    """Why ``served`` is not the entry's requested model, or None when it is (or is unknown)."""
    want = requested_model(entry)
    if not served or not want:
        return None
    w, g = _bare(want), _bare(served)
    if w == g:
        return None
    if w.endswith("-latest") and model_words(w[: -len("-latest")]) == model_words(g):
        return None
    return f"served {served!r}, not the requested model {want!r}"
