"""The one way to call an arena scorer (d-b37565, 2026-11-12).

A scorer used to see only ``(player_output, ground_truth)``. That cannot tell WHERE a quoted
phrase sits in the task input, so a quote of the same words at another place, or of the whole
input, was credited (significance-language, reporting-completeness). A scorer that needs the
input now declares a keyword parameter ``envelope``:

    def score(player_output, ground_truth, *, envelope=None): ...

and refuses (raises) when it is not given - it never silently falls back to a text-only rule.
Every caller goes through :func:`score_task`, which passes the task envelope to such a scorer
and calls every other scorer exactly as before.
"""
from __future__ import annotations

import inspect


def wants_envelope(scorer) -> bool:
    """True when the scorer module's ``score`` declares an ``envelope`` parameter."""
    fn = getattr(scorer, "score", None)
    if fn is None:
        return False
    try:
        return "envelope" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def score_task(scorer, player_output, ground_truth, envelope=None) -> dict:
    """Score one answer. ``envelope`` is the task envelope the player saw (its ``input``)."""
    if wants_envelope(scorer):
        return scorer.score(player_output, ground_truth, envelope=envelope)
    return scorer.score(player_output, ground_truth)


def input_text(envelope) -> str:
    """The task's input text, or raise: a scorer that locates quotes cannot work without it."""
    text = ((envelope or {}).get("input") or {}).get("text") if isinstance(envelope, dict) else None
    if not isinstance(text, str) or not text:
        raise ValueError("this scorer locates quoted phrases in the task input and needs the task "
                         "envelope (call framework.scoring.dispatch.score_task with the envelope)")
    return text
