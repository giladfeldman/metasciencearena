"""A TRANSPORT TIMEOUT is our clock, not the player's answer — one definition.

OWNER'S DECISION, 2026-10-07 (d-545c62), on the recommendation given 2026-10-06:

  1. A transport timeout is NEVER scored. `report.apply_unscoreable_policy` zeroes
     an unscoreable record when another player scored the task; a timeout is
     excluded instead, like a crash, because it measures the wall we set and not
     the model. Zeroing it would publish our mistake as the player's.
  2. Any timeout in a live run file is a hard landing gate:
     `scripts/qa_coverage_checks.py` C11 fails until the tasks are re-run.
  3. `framework run` / `retry-failed` size their clock from the player's DECLARED
     `max_tokens` when `--timeout` is not given, so the default clock can always
     express the output ceiling the registry configures.

WHY ONE MODULE. The same question ("is this error our clock?") was answered by
three private marker lists: the runner's run summary, `scripts/run_health.py`, and
— implicitly, by not asking it — the scoring policy. Two of them already
disagreed (the runner knew `exited 124` / `exited 137`; run_health knew
`timed out`). A scoring rule keyed on a list that drifts from the gate's list is
how a timeout gets zeroed on the board while the gate calls it a timeout.

`leaderboard-app/scripts/lib/unscoreable.mjs` mirrors `TRANSPORT_TIMEOUT_MARKERS`
and `is_transport_timeout`; `unscoreable-parity.test.ts` reads this file and fails
if the two lists differ.
"""
from __future__ import annotations

import re

#: Lower-case markers that mean OUR wall expired. Where each may match (see
#: `is_transport_timeout`): the bare "timeout" ONLY in the exception TYPE
#: (TimeoutExpired, ReadTimeout, TimeoutError, TransportTimeout) — in free text it
#: is as likely to be "invalid timeout value"; the free-text markers "timed out"
#: (urllib/socket wording), "exited 124" / "exited 137" (GNU `timeout` exiting, and
#: SIGKILL after `-k` escalation) in the type or the first message segment.
TRANSPORT_TIMEOUT_MARKERS = ("timeout", "timed out", "exited 124", "exited 137")

#: An answer the arena's schema rejected is the model's output, whatever words it
#: contains — a violation message quoting a field named "timeout" is not our clock.
_MODEL_OUTPUT_PREFIX = "output_schema_violation"

# Measured decode floor for the local GGUF players on this machine: gpt-oss-20b Q8_0
# on the Vulkan iGPU sustains 7.3-8.3 tok/s, and drops to ~0.45 tok/s only under memory
# pressure (observed 2026-08-21, and that is a RAM verdict, not a budget to plan for).
# 6.0 is deliberately below the healthy range so a normal run never trips the ceiling.
DECODE_FLOOR_TOK_S = 6.0
# Prefill plus scheduling slack. Arena prompts here are 247-1553 tokens at ~80 tok/s.
TIMEOUT_OVERHEAD_S = 180


#: THE CONTAINER RE-WRAP (2026-11-17). `framework/container.py` plays a contained
#: player in Docker and re-raises the child's failure as
#: `RuntimeError(f"{type(exc).__name__}: {exc}")`, so every contained error reaches the
#: record with ONE extra `RuntimeError: ` in front of the real exception type:
#: `RuntimeError: RuntimeError: <player>: ... returned HTTP 429: ...` or
#: `RuntimeError: ProxyError: ...`. The anchored readers below saw `runtimeerror` as the
#: type and the inner type as free text, so a contained 429 read as the model's answer:
#: `retry-failed` settled it for good (the 429 body is kept as a raw, which reads as
#: "answered") and the board zeroed it. Measured 2026-11-17: 41 live idv1 records (Groq
#: 37, Mistral 1, Cohere ProxyError 3). Stripped only when what follows is itself an
#: exception-type name, so a player id or free text after `RuntimeError: ` is untouched.
CONTAINER_WRAP_PATTERN = r"^runtimeerror: (?=[a-z_][a-z0-9_]*(?:error|exception|timeout|expired|disconnected|incompleteread|failed): )"

_CONTAINER_WRAP_RE = re.compile(CONTAINER_WRAP_PATTERN)


def _unwrap_container(low: str) -> str:
    """Drop the container's one extra `runtimeerror: ` (lower-cased input)."""
    return _CONTAINER_WRAP_RE.sub("", low, count=1)


def is_transport_timeout(error: object) -> bool:
    """True when a record's error text says OUR wall expired, not the model's answer.

    ANCHORED, not a substring over the whole message (Sonnet consult 2026-10-07,
    reproduced): adapters embed model output and tool stderr AFTER the second
    ": " -- `ValueError: no parseable JSON in CLI output (len=40): '<model text>'`
    -- so a model that wrote "the request timed out" would have been excused as
    our clock. Only the exception TYPE (before the first ": ") and the first
    message segment (before the second) are read. Split on ": " rather than ":"
    because a Windows command path (`C:/.../claude.EXE exited 124`) carries a
    bare colon. Every real timeout in the archives (39 records) still matches on
    its type alone: TimeoutExpired, ReadTimeout, TimeoutError.
    """
    if not isinstance(error, str) or not error:
        return False
    low = _unwrap_container(error.lower().strip())
    if low.startswith(_MODEL_OUTPUT_PREFIX):
        return False
    parts = low.split(": ", 2)
    if "timeout" in parts[0]:
        return True
    # The bare word "timeout" counts only in the TYPE: in free text it is as likely
    # to be "invalid timeout value in config" (review 2026-10-08, reproduced).
    anchored = " ".join(parts[:2])
    return any(m in anchored for m in TRANSPORT_TIMEOUT_MARKERS if m != "timeout")


def record_is_transport_timeout(rec: dict) -> bool:
    return is_transport_timeout(_record_error(rec))


def _record_error(rec: dict) -> object:
    breakdown = (rec.get("score") or {}).get("breakdown")
    return breakdown.get("error") if isinstance(breakdown, dict) else None


# ---------------------------------------------------------------- transport errors
# A TRANSPORT ERROR — HTTP 429 / 5xx, or the connection itself failing — is the
# provider's or the network's, never the model's answer (d-685d09, 2026-10-19). It
# follows the timeout rule above: never scored, never makes a task an orphan.
#
# WHY IT NEEDS A CLASS. `holdout.sanitize_error` keeps only a held-out record's
# exception TYPE, and both adapters raise `RuntimeError: <player>: ... returned
# HTTP 429: <body>`, so a quota failure was stored as `RuntimeError` and read as the
# model failing: run_health filed it errored_deterministic and the board zeroed it.
# Measured 2026-10-19: gpt-oss-120b 306/419 and Flash-Lite 93/589 calls, all
# `RuntimeError`. Now sanitize keeps `TransportError` instead, as it keeps
# `TransportTimeout`.
#
# Unlike a timeout it is NOT a zero-tolerance landing gate: a 429 is independent of
# the task, so qa_coverage_checks C7's 10 % share applies.
#
# `leaderboard-app/scripts/lib/unscoreable.mjs` mirrors both constants;
# `unscoreable-parity.test.ts` reads them from this file, and both engines are held
# to `framework/tests/fixtures/transport_error_cases.json`.

#: Lower-case exception TYPES that are a transport failure by name. `TransportError`
#: is the class sanitize_error writes; the rest are what requests / urllib3 /
#: http.client / the OS raise when the connection, not the answer, fails.
#: `RunnerContainerFailed` and `RunRecordValidationError` (d-fdb92e, 2026-12-05) are OUR
#: infrastructure (the task container died; the run-record schema refused a record): never the
#: model's answer. `ScorerFault` (d-bf8331, 2026-12-02) is OUR scoring machinery dying on an answer the
#: player did give (code-translation's R harvester): the same rule, never scored.
TRANSPORT_ERROR_TYPES = ("transporterror", "connectionerror", "connectionreseterror", "connectionabortederror", "connectionrefusederror", "remotedisconnected", "chunkedencodingerror", "protocolerror", "proxyerror", "sslerror", "incompleteread", "brokenpipeerror", "scorerfault", "runnercontainerfailed", "runrecordvalidationerror")

#: The HTTP status, ANCHORED to the adapter's own wording before any provider body
#: or model text: `<Type>: [<player-id>: ]... returned HTTP <code>` (openai_compatible,
#: gemini_native), or requests' bare `HTTPError: <code> Client|Server Error`. The
#: optional player-id segment has no spaces and no segment may cross a colon or a
#: quote, so model text quoted after the second ": " can never match.
#: An exception TYPE (a name ending in error/exception) may repeat (`RuntimeError: RuntimeError:
#: <player>: ...`): a container
#: call's error is written as `Type: msg` inside the container and re-raised on the host
#: (2026-11-16: 257 prereg v3 gateway 503s were read as the model's failure).
TRANSPORT_HTTP_STATUS_PATTERN = r"^[a-z_][a-z0-9_.]*: (?:[a-z_][a-z0-9_.]*(?:error|exception): )*(?:[a-z0-9_.\-]+: )?(?:[^:'\"]*\breturned http (\d{3})\b|(\d{3}) (?:client|server) error\b)"

_HTTP_STATUS_RE = re.compile(TRANSPORT_HTTP_STATUS_PATTERN)


#: d-c378de (2026-11-17). The free AI gateway answers HTTP 503 `pool_exhausted` both when
#: every provider REFUSED (`provider_side: true`) and when a model ANSWERED but the answer was
#: unusable: cut off at max_tokens, or invalid JSON (`provider_side: false`, attempt outcome
#: `answered`; FreeAIGateway src/pool.ts: providerSide = tried && !anyAnswered). The second is
#: the model's output, not the provider failing. Read as transport it was excluded from C6/C7,
#: re-sent by `retry-failed` until it happened to parse, and left out of the mean: 6 published
#: prereg v3 records (nemotron-3.5-super-vl 4, ministral-3b 1, groq gpt-oss-20b 1).
#: `GatewayModelAnsweredError` is the class the adapter raises for it since then, so the
#: verdict survives a body cut at 500 characters and held-out redaction to the type.
#: Mirrored in leaderboard-app/scripts/lib/unscoreable.mjs (parity test reads both).
GATEWAY_ANSWERED_TYPES = ("gatewaymodelanswerederror", "gatewaytruncatederror")
GATEWAY_ANSWERED_PATTERN = r'"type":"pool_exhausted".*"provider_side":false.*"outcome":"answered"'
_GATEWAY_ANSWERED_RE = re.compile(GATEWAY_ANSWERED_PATTERN)
_TYPE_SEGMENT_RE = re.compile(r"^[a-z_][a-z0-9_.]*(?:error|exception)$")


def is_gateway_model_answered(error: object) -> bool:
    """True when a gateway 503 says a model ANSWERED and its answer was unusable (d-c378de)."""
    if not isinstance(error, str) or not error:
        return False
    low = error.lower().strip()
    for seg in low.split(": "):
        if seg in GATEWAY_ANSWERED_TYPES:
            return True
        if not _TYPE_SEGMENT_RE.match(seg):
            break
    return bool(_HTTP_STATUS_RE.match(low)) and bool(_GATEWAY_ANSWERED_RE.search(low))


#: The gateway's own wording when the model's answer hit the output ceiling.
GATEWAY_TRUNCATION_MARKER = "truncated (finish_reason=length"


def is_gateway_truncation(error: object) -> bool:
    """An answered gateway 503 whose answer was CUT OFF at an output ceiling.

    The record carries no `response_meta.finish_reason` (the adapter raised), so the
    ceiling checks (C6, `retry-failed --include-truncated`, run_health) would miss it
    unless they read the error text too (d-c378de, 2026-11-17).
    """
    if not is_gateway_model_answered(error):
        return False
    low = str(error).lower()
    # the adapter's own class survives held-out redaction; the text does not
    return GATEWAY_TRUNCATION_MARKER in low or any(
        seg == "gatewaytruncatederror" for seg in low.split(": ")[:3])


def _is_transport_status(code: int) -> bool:
    # 429 = rate/quota; 5xx = the provider failing. Every other 4xx is a request
    # problem or (422 NO_VALID_RESPONSE_GENERATED) the model's: not transient.
    return code == 429 or 500 <= code <= 599


def is_transport_error(error: object) -> bool:
    """True when a record's error says the PROVIDER or NETWORK failed (429/5xx/connection).

    Disjoint from `is_transport_timeout`: a timeout keeps its own, stricter rule.
    """
    if not isinstance(error, str) or not error:
        return False
    low = _unwrap_container(error.lower().strip())
    if low.startswith(_MODEL_OUTPUT_PREFIX) or is_transport_timeout(error):
        return False
    if is_gateway_model_answered(error):
        return False
    if low.split(": ", 1)[0] in TRANSPORT_ERROR_TYPES:
        return True
    m = _HTTP_STATUS_RE.match(low)
    return bool(m) and _is_transport_status(int(m.group(1) or m.group(2)))


def is_transport_failure(error: object) -> bool:
    """Our clock or the provider's failure — either way, not the model's answer."""
    return is_transport_timeout(error) or is_transport_error(error)


def record_is_transport_error(rec: dict) -> bool:
    return is_transport_error(_record_error(rec))


def record_is_transport_failure(rec: dict) -> bool:
    return is_transport_failure(_record_error(rec))


def timeout_for_cap(max_tokens: int) -> int:
    """Seconds a run must allow if it declares `max_tokens`.

    A timeout smaller than this cannot express the output ceiling the registry
    configures, so the run silently measures the clock instead of the model.
    """
    return int(max_tokens / DECODE_FLOOR_TOK_S) + TIMEOUT_OVERHEAD_S


def declared_max_tokens(entry: dict) -> int | None:
    """The output ceiling a registry entry declares, or None if it declares none.

    Measured 2026-10-07: 74 of 313 entries declare one, all under
    `openai_extra_body.max_tokens`. Since 2026-10-08 a `claude` CLI player can
    declare `cli_max_output_tokens` (d-60b28c); without it here the clock stayed
    at the 120 s default and every long v2 answer timed out.
    """
    for cap in ((entry.get("openai_extra_body") or {}).get("max_tokens"),
                entry.get("cli_max_output_tokens"),
                entry.get("anthropic_max_tokens"),
                entry.get("gemini_max_output_tokens")):
        if isinstance(cap, int) and not isinstance(cap, bool) and cap > 0:
            return cap
    return None


def timeout_for_entry(entry: dict, fallback: int) -> int:
    """The clock for one player when the operator gave no `--timeout`.

    Sized from the declared ceiling when there is one; `fallback` (the command's
    historical default) when the player declares none. Never below `fallback`.
    An entry may also declare `task_timeout_s` directly: an agentic player runs many
    tool turns per task, so no output ceiling expresses its wall clock (measured
    2026-10-17: every agentic table task hit the 120 s default). The largest wins.
    """
    cap = declared_max_tokens(entry)
    need = max(fallback, timeout_for_cap(cap)) if cap else fallback
    declared = entry.get("task_timeout_s")
    if isinstance(declared, int) and not isinstance(declared, bool) and declared > 0:
        need = max(need, declared)
    return need


def undeclared_clock_players(entries: list[dict], timeout_s: int | None) -> list[str]:
    """Model players that would run on the silent fallback clock (d-1f1414).

    A model player that declares neither an output ceiling (``declared_max_tokens``) nor
    ``task_timeout_s`` used to get the command's 120 s fallback without a word: Board R's
    Sol player timed out on all 3 trials. The runner refuses these unless the operator
    passed an explicit ``--timeout`` (then the clock is their stated choice). A tool or a
    local parser is not a model call and keeps the fallback.
    """
    if timeout_s is not None:
        return []
    from framework.preflight import spends  # class-tree membership, not exact name (d-1a39e4)
    return [e["player_id"] for e in entries
            if spends(e)
            and not declared_max_tokens(e)
            and not (isinstance(e.get("task_timeout_s"), int) and not isinstance(e.get("task_timeout_s"), bool)
                     and e["task_timeout_s"] > 0)]
