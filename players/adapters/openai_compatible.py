"""Generic OpenAI-compatible chat-completions model adapter.

This is the reusable path for named free-tier model endpoints such as NVIDIA
NIM, OpenRouter, Groq, Mistral, Hugging Face provider proxies, and local
gateways when the backend model is explicit. It deliberately refuses "auto" /
router model ids by default: a rotating backend is useful for scouting, but it
must not publish a score under a model name it did not actually run.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

#: Total attempts (1 initial + retries) for a transiently-failing request.
_MAX_ATTEMPTS = 4
#: Statuses worth retrying: a burst limit or a server-side blip. Every other 4xx
#: is the caller's fault and will fail identically forever, so retrying it only
#: burns quota that a later task needs.
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
#: Ceiling on cumulative backoff per task, so one throttled provider cannot stall
#: a tournament. Deliberately small: `framework retry-failed` handles the case
#: where the quota is exhausted for minutes rather than milliseconds.
_MAX_TOTAL_BACKOFF_S = 30.0
#: Output ceiling sent on EVERY request. Omitting it does not mean "unlimited" -
#: it means each provider silently applies its own, and they differ (2026-08-13:
#: OpenRouter applied the pinned endpoint's 40960 and reserved credit for all of
#: it, so once the balance fell below the reservation every call died HTTP 402 and
#: 45 of 46 prereg-deviation tasks scored 0.0 for a non-model reason). Two
#: providers scoring one player under different ceilings are not running the same
#: benchmark, so the ceiling belongs to US and is recorded as such.
#: Sized against the MEASURED distribution over all 553 recorded completions, not
#: against a guess: p50=278, p90=5108, p99=14926, max=21531 (nemotron-lightning on
#: code-translation-r-v1, which emits whole R scripts). A first pass picked 12000
#: from "3x the longest I had looked at" and would have truncated 11 real records
#: - the eyeballed maximum was 6x too low. 32000 truncates none of them and still
#: sits under the smallest pinned endpoint ceiling (Cerebras, 40960).
#: Any task that does hit it is visible as `response_meta.finish_reason == "length"`
#: rather than silently scored as incapability. Override per player with
#: `openai_extra_body: {max_tokens: N}`.
_DEFAULT_MAX_TOKENS = 32000
#: Request fields `openai_extra_body` must never set, because they determine what
#: the resulting record is evidence ABOUT rather than how it was obtained. `model`
#: has a dedicated field guarded by `openai_available_models_env`; `messages` is
#: the arena task itself.
_RESERVED_BODY_KEYS = frozenset({"model", "messages"})


def _retry_delay(attempt: int, response: requests.Response | None) -> float:
    """Seconds to wait before `attempt` (1-based). Honours Retry-After when sent."""
    if response is not None:
        raw = response.headers.get("Retry-After") if hasattr(response, "headers") else None
        if raw:
            try:
                return max(0.0, min(float(raw), _MAX_TOTAL_BACKOFF_S))
            except (TypeError, ValueError):
                pass  # Retry-After may be an HTTP-date; fall through to backoff
    return float(2 ** (attempt - 1))  # 1s, 2s, 4s

from framework.player_adapter import (
    PlayerAdapter,
    _extract_json_value,
    register_adapter_class,
)


ROTATING_MODEL_IDS = {
    "auto",
    "autocoding",
    "auto-coding",
    "auto_fast",
    "autofast",
    "openrouter/free",
    "openrouter/auto",
}


def _is_rotating_model_id(model: str) -> bool:
    lowered = model.strip().lower()
    return lowered in ROTATING_MODEL_IDS or lowered.startswith("auto/")


def _parse_model_list(raw: str) -> list[str]:
    """Parse JSON or comma/newline-separated model allowlists."""
    text = raw.strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            return [str(m).strip() for m in json.loads(text) if str(m).strip()]
        except (TypeError, ValueError):
            pass
    return [m.strip() for m in text.replace("\n", ",").split(",") if m.strip()]


def env_models(env_name: str | None) -> list[str]:
    """Model ids from an optional environment allowlist."""
    if not env_name:
        return []
    return _parse_model_list(os.environ.get(env_name, ""))


def _parse_sse_chat_content(text: str) -> str:
    """Extract streamed chat content from OpenAI-style SSE lines."""
    chunks: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue
        data = line.removeprefix("data:").strip()
        if not data or data == "[DONE]":
            continue
        try:
            event = json.loads(data)
        except ValueError:
            continue
        for choice in event.get("choices", []) or []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                chunks.append(delta["content"])
            message = choice.get("message")
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                chunks.append(message["content"])
    return "".join(chunks)


class GatewayModelAnsweredError(RuntimeError):
    """The free gateway's 503 says the model ANSWERED and the answer was unusable
    (invalid JSON, cut off). The model's output, not transport (d-c378de): the type
    name is what `framework.timeouts.is_gateway_model_answered` reads, so the class
    survives held-out redaction, which keeps only the exception type."""


class GatewayTruncatedError(GatewayModelAnsweredError):
    """An answered gateway 503 whose answer was cut off at an output ceiling."""


def _gateway_answer_was_truncated(response) -> bool:
    try:
        attempts = ((response.json() or {}).get("error") or {}).get("attempts") or []
    except Exception:
        return False
    return any(isinstance(a, dict) and "truncated (finish_reason=length" in str(a.get("reason", "")).lower()
               for a in attempts)


def _gateway_failure_is_deterministic(response) -> bool:
    """True when a gateway 503 reports that every pooled model ANSWERED (e.g. its
    output was truncated at the token ceiling). At temperature 0 a retry repeats the same
    answer and spends the free quota again, so it is not retried; `framework retry-failed`
    can still re-ask deliberately. Any other body (or none) keeps the ordinary retry."""
    if getattr(response, "status_code", None) != 503:
        return False
    try:
        err = (response.json() or {}).get("error") or {}
    except Exception:
        return False
    attempts = err.get("attempts") if isinstance(err, dict) else None
    return (isinstance(err, dict) and err.get("type") == "pool_exhausted"
            and bool(attempts) and all(isinstance(a, dict) and a.get("outcome") == "answered"
                                       for a in attempts))


def _response_meta(response: requests.Response, attempts: int) -> dict:
    """Provider metadata that says whether a score is TRUSTWORTHY.

    Measured on a real Groq response 2026-08-13, the adapter was discarding all
    of this. The one that matters most is `finish_reason`: a completion cut off
    at the token limit fails JSON parsing, scores 0.0, and is then indistinguishable
    from a model that simply cannot do the task — the benchmark would be
    publishing OUR max_tokens as THEIR incapability. `served_model` matters for the
    same reason `resolved_tool_version` does: this project has published a version
    it was not actually running, and the provider is the only authority on what it
    actually served.

    None of these fields leak document length or content, so unlike token counts
    they survive held-out redaction — which is exactly where they are most needed,
    since a held-out record has no output to inspect.
    """
    meta: dict = {"attempts": attempts}
    try:
        body = response.json()
    except Exception:
        return meta
    if not isinstance(body, dict):
        return meta
    choices = body.get("choices") or []
    if choices and isinstance(choices[0], dict):
        fr = choices[0].get("finish_reason")
        if isinstance(fr, str):
            meta["finish_reason"] = fr
    # `provider` is OpenRouter's: on a ROUTER the model id does NOT identify what
    # ran. The same `openai/gpt-oss-120b` is fanned out over CoreWeave, DeepInfra,
    # Novita, Amazon Bedrock and Google, which differ in quantization and serving
    # stack. Without this the backend behind a published score is unrecoverable.
    for src, dst in (("model", "served_model"),
                     ("provider", "served_by"),
                     ("system_fingerprint", "system_fingerprint"),
                     ("service_tier", "service_tier")):
        v = body.get(src)
        if isinstance(v, str) and v:
            meta[dst] = v
    # A free-model gateway is a router too: `vibe.entry` names the pool entry
    # (provider:model) that answered, so it is this record's `served_by`. The entries it
    # rotated past stay in the raw response (the record schema has no field for them).
    vibe = body.get("vibe")
    if isinstance(vibe, dict) and isinstance(vibe.get("entry"), str) and vibe["entry"]:
        meta["served_by"] = vibe["entry"]
    # Request id: providers put it in different places.
    rid = body.get("id")
    xg = body.get("x_groq")
    if isinstance(xg, dict):
        rid = xg.get("id") or rid
        if isinstance(xg.get("seed"), int):
            meta["provider_seed"] = xg["seed"]
    if isinstance(rid, str) and rid:
        meta["provider_request_id"] = rid

    # SPECULATIVE DECODING, MEASURED RATHER THAN DECLARED (2026-08-20).
    # llama.cpp returns a `timings` block no hosted provider sends. Two of its
    # fields are the only trustworthy evidence of whether speculative decoding was
    # in play, and we need them because the DECLARED field lies: llama-server's
    # /props reports `default_generation_settings.params["speculative.types"]` from
    # the SLOT DEFAULTS, which read "none" for a run whose own server log carried 77
    # MTP draft-acceptance lines. That value is copied verbatim into
    # response_meta.server_defaults, so without this a published record states that
    # speculation was off while it was demonstrably on.
    #
    # The ACCEPT RATE is recorded, never the raw draft counts: draft_n scales with
    # completion length, so publishing it would leak an output-length proxy into a
    # field that survives held-out redaction — the same reason token counts live in
    # `usage` and not here. A rate and a boolean leak nothing.
    tm = body.get("timings")
    if isinstance(tm, dict):
        dn = tm.get("draft_n")
        if isinstance(dn, (int, float)):
            meta["speculative_active"] = bool(dn)
            da = tm.get("draft_n_accepted")
            if dn and isinstance(da, (int, float)):
                meta["speculative_accept_rate"] = round(float(da) / float(dn), 4)
    return meta


def _served_entry(body) -> str | None:
    """The model that answered: the gateway's `vibe.entry` (provider:model), else `model`."""
    if not isinstance(body, dict):
        return None
    vibe = body.get("vibe")
    if isinstance(vibe, dict) and isinstance(vibe.get("entry"), str):
        return vibe["entry"]
    m = body.get("model")
    return m if isinstance(m, str) else None


def _usage_from_response(response: requests.Response) -> dict | None:
    """Pull the token counts out of an OpenAI-compatible response.

    Every provider tested on 2026-08-13 (Groq, NVIDIA NIM, Mistral) returns this
    block on every call; the framework simply never read it. Returns only the
    three canonical integer fields — providers bolt on extras (queue_time,
    prompt_tokens_details, ...) that are provider-specific and not comparable
    across the leaderboard.

    Best-effort by contract: a missing or malformed usage block must never fail a
    task, because telemetry is not the measurement.
    """
    try:
        usage = response.json().get("usage") or {}
    except Exception:
        return None
    out = {
        k: usage[k]
        for k in ("prompt_tokens", "completion_tokens", "total_tokens")
        if isinstance(usage.get(k), int)
    }
    return out or None


def _chat_content_from_response(response: requests.Response, player_id: str) -> str:
    try:
        body = response.json()
    except ValueError:
        content = _parse_sse_chat_content(response.text)
        if content:
            return content
        raise RuntimeError(
            f"{player_id}: OpenAI-compatible endpoint returned non-JSON, "
            "non-SSE response"
        )

    try:
        return body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        if isinstance(body, dict) and "error" in body:
            raise RuntimeError(
                f"{player_id}: OpenAI-compatible endpoint returned an error: "
                f"{str(body['error'])[:500]}"
            ) from exc
        raise RuntimeError(
            f"{player_id}: OpenAI-compatible endpoint returned an unexpected "
            f"body shape ({exc}); keys={sorted(body) if isinstance(body, dict) else type(body).__name__}"
        ) from exc


def _pdf_to_text(document_bytes_b64: str, timeout_s: int) -> str:
    """poppler `pdftotext -layout` over a base64 PDF, run on THIS machine.

    `-layout` keeps multi-column pages in reading columns and keeps a hanging
    reference entry together, which is what a reader of the page sees. Raises
    on failure: an empty string would be scored as "the model found nothing".
    """
    import base64
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory(prefix="sa-pdftext-") as td:
        pdf = Path(td) / "doc.pdf"
        pdf.write_bytes(base64.b64decode(document_bytes_b64))
        proc = subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", str(pdf), "-"],
                              capture_output=True, timeout=timeout_s, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"pdftotext exited {proc.returncode}: "
                           f"{proc.stderr.decode('utf-8', 'replace')[:300]}")
    text = proc.stdout.decode("utf-8", "replace")
    if not text.strip():
        raise RuntimeError("pdftotext extracted no text from the document")
    return text


class OpenAIChatCompletionsAdapter(PlayerAdapter):
    """Play a task through a named OpenAI-compatible chat-completions model."""

    def __init__(
        self,
        *args,
        openai_model: str,
        prompt_template_path: str | Path,
        openai_base_url_env: str,
        openai_api_key_env: str,
        openai_available_models_env: str | None = None,
        openai_chat_path: str = "/chat/completions",
        openai_temperature: float = 0.0,
        openai_extra_body: dict | None = None,
        allow_rotating_model: bool = False,
        openai_extra_headers: dict | None = None,
        openai_require_served_model: bool = False,
        document_to_text: str | None = None,
        prompt_format: str = "replace",
        image_input: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        #: Image arenas (image-duplication-v1, 2026-11-15): when True the task's figure
        #: (envelope input.image_b64, players/adapters/_image_input.py) is sent as an
        #: OpenAI `image_url` content part (a base64 data URL) after the prompt text. A task
        #: without a figure RAISES rather than going out text-only.
        self.image_input = bool(image_input)
        #: How the template is filled. "replace" (default, every legacy arena):
        #: the literal `{{INPUT_TEXT}}` is replaced by the task text. "str.format":
        #: an ARENA-OWNED prompt (arenas/<id>/prompts/vN.md) with named fields,
        #: filled from the envelope's `input.prompt_fields` -- the same rendering
        #: the citeclaim library uses, so both send byte-identical prompts.
        if prompt_format not in ("replace", "str.format"):
            raise ValueError(f"unknown prompt_format {prompt_format!r}")
        self.prompt_format = prompt_format
        #: How a PDF task reaches a model that cannot read a PDF. A chat API takes
        #: text; without this, a document arena's envelope was JSON-dumped into the
        #: prompt -- a megabyte of base64 the model cannot read. "pdftotext" runs
        #: poppler's pdftotext LOCALLY and sends the text. The player is then the
        #: model PLUS that front end, which is why every entry that sets this says
        #: so in its player_id ("-via-pdftotext") and its strategy notes: a score
        #: earned through someone else's text extraction is not the model reading
        #: the PDF, and must not be published as if it were.
        if document_to_text not in (None, "pdftotext"):
            raise ValueError(f"unknown document_to_text {document_to_text!r}")
        self.document_to_text = document_to_text
        self.openai_model = openai_model.strip()
        self.prompt_template_path = Path(prompt_template_path)
        self.openai_base_url_env = openai_base_url_env
        self.openai_api_key_env = openai_api_key_env
        self.openai_available_models_env = openai_available_models_env
        self.openai_chat_path = openai_chat_path
        self.openai_temperature = openai_temperature
        #: Extra top-level keys merged into the request body. Exists for
        #: REASONING MODELS: NVIDIA's Nemotron 3.x ship with chain-of-thought ON by
        #: default, and the thinking tokens come out of the same budget as the
        #: answer. Measured 2026-08-13 on a real p-curve prompt:
        #:
        #:   nemotron-3.5-lightning  thinking on -> HTTP 504 (gateway gave up)
        #:                           thinking off -> 3.7s, 37 completion tokens
        #:   nemotron-3-super-120b   thinking on -> 172.2s, 2510 tokens
        #:                           thinking off ->  32.1s,   39 tokens
        #:
        #: So `{"chat_template_kwargs": {"enable_thinking": false}}` is the
        #: difference between unusable and fast. This was originally misread as
        #: "NVIDIA models are too slow for this benchmark" — the models were fine;
        #: the call was wrong. Older models (nemotron-nano-9b-v2) ignore the flag,
        #: which is harmless.
        self.openai_extra_body = dict(openai_extra_body) if openai_extra_body else None
        self.allow_rotating_model = allow_rotating_model
        #: Static, NON-SECRET request headers, e.g. a gateway's model-policy header
        #: (added 2026-11-06). Recorded with the call settings (request_headers in the call
        #: config) because a policy header changes WHICH models may answer. A header
        #: that carries a credential or overrides the body type is refused in prepare().
        self.openai_extra_headers = {str(k): str(v) for k, v in (openai_extra_headers or {}).items()}
        #: For a gateway or router that can answer with another model than the one
        #: asked for: refuse any response whose served model (the gateway's
        #: `vibe.entry`, else the body's `model`) is not `openai_model`. The task is
        #: then an errored record (excluded, counted against coverage), never a score
        #: published under a model that did not produce it.
        self.openai_require_served_model = bool(openai_require_served_model)
        self._template: str | None = None
        self._url: str | None = None
        self._key: str | None = None
        self._last_usage: dict | None = None
        self._last_meta: dict | None = None
        self._last_request_max_tokens: int | None = None
        self._last_request_body: dict | None = None
        self._last_raw_response: object | None = None

    def prepare(self) -> None:
        if not self.openai_model:
            raise RuntimeError(f"{self.player_id}: openai_model must be set")
        # `openai_extra_body` is merged with `body.update()`, so without this it can
        # overwrite ANY top-level request field. Two of them decide what the record
        # is evidence ABOUT, and neither is covered by the allowlist below, which
        # only ever inspects `self.openai_model`: a registry entry carrying
        # `{"model": "llama-3.1-8b-instant"}` sent llama on the wire while
        # `resolved_tool_version()` reported gpt-oss-120b, and nothing failed.
        # (Codex review of the max_tokens change, 2026-08-13; reproduced before
        # fixing.) These belong to dedicated, gated fields - extra_body is for
        # provider options like max_tokens, provider pins and reasoning switches.
        reserved = _RESERVED_BODY_KEYS.intersection(self.openai_extra_body or {})
        if reserved:
            raise RuntimeError(
                f"{self.player_id}: openai_extra_body may not set "
                f"{sorted(reserved)} — those decide which artifact the score is "
                f"about and bypass the openai_model allowlist. Use `openai_model` "
                f"and `prompt_template_path` instead."
            )
        if not self.allow_rotating_model and _is_rotating_model_id(self.openai_model):
            raise RuntimeError(
                f"{self.player_id}: openai_model={self.openai_model!r} is a rotating "
                "router id. Use a named stable model for publishable ScienceArena runs."
            )

        base = os.environ.get(self.openai_base_url_env, "").strip().rstrip("/")
        key = os.environ.get(self.openai_api_key_env, "").strip()
        if not base or not key:
            raise RuntimeError(
                f"{self.player_id}: {self.openai_base_url_env} and "
                f"{self.openai_api_key_env} must both be set in the live environment. "
                "Do not commit provider keys."
            )

        models = env_models(self.openai_available_models_env)
        if models and self.openai_model not in models:
            raise RuntimeError(
                f"{self.player_id}: openai_model={self.openai_model!r} is not in "
                f"{self.openai_available_models_env} ({', '.join(sorted(models))}). "
                "Refusing to run rather than publish a score under the wrong model."
            )

        bad = sorted(h for h in self.openai_extra_headers
                     if h.lower() in ("authorization", "content-type", "cookie", "x-api-key", "api-key"))
        if bad:
            raise RuntimeError(f"{self.player_id}: openai_extra_headers may not set {bad}: credentials "
                               f"come only from {self.openai_api_key_env}, never from the registry")
        path = self.openai_chat_path if self.openai_chat_path.startswith("/") else f"/{self.openai_chat_path}"
        self._url = f"{base}{path}"
        self._key = key
        self._template = self.prompt_template_path.read_text(encoding="utf-8")

    def play_task(self, envelope: dict, *, timeout_s: int) -> dict:
        if self._template is None or self._url is None or self._key is None:
            self.prepare()

        # Clear FIRST. `_last_usage` is only assigned on a successful response, so
        # without this a task whose call fails (throttle, schema violation, bad
        # body) would inherit the PREVIOUS task's token counts — the runner reads
        # the attribute either way. Wrong tokens attributed to the wrong task is
        # exactly the silently-wrong-value class: nothing throws, and the cost
        # column just quietly lies.
        self._last_usage = None
        self._last_meta = None
        # Cleared with the rest of the per-task state, and for the same reason:
        # the runner reads it whether or not the call succeeded, so a task that
        # failed before any request was built must not inherit the PREVIOUS task's
        # ceiling. None here is the honest answer — nothing went on the wire.
        self._last_request_max_tokens = None
        self._last_request_body = None
        self._last_raw_response = None

        payload = envelope["input"]
        if self.prompt_format == "str.format":
            if not isinstance(payload, dict) or not isinstance(payload.get("prompt_fields"), dict):
                raise RuntimeError(f"{self.player_id}: prompt_format str.format needs input.prompt_fields")
            input_str = None
        elif (self.document_to_text and isinstance(payload, dict)
                and payload.get("document_bytes_b64")):
            input_str = _pdf_to_text(payload["document_bytes_b64"], timeout_s)
        elif isinstance(payload, dict) and "text" in payload:
            input_str = payload["text"]
        else:
            input_str = json.dumps(payload, ensure_ascii=False)
        if self.prompt_format == "str.format":
            # CRLF -> LF first: a Windows checkout must render the same bytes as
            # the committed (LF) prompt, or the prompt hash names another prompt.
            prompt = self._template.replace(chr(13) + chr(10), chr(10)).format(**payload["prompt_fields"])
        else:
            prompt = self._template.replace("{{INPUT_TEXT}}", input_str)
        if self.image_input:
            from players.adapters._image_input import data_url, envelope_image
            img, mime = envelope_image(envelope)
            content: object = [{"type": "text", "text": prompt},
                               {"type": "image_url", "image_url": {"url": data_url(img, mime)}}]
        else:
            content = prompt

        # Bounded retry on transient failures. Without it a single burst-limit 429
        # became a permanently errored record, which `aggregate()` excludes from
        # the mean — so a throttled provider looked like a provider with no
        # coverage, and three arenas' worth of mistral-large records read as a
        # model that could not do the task (2026-08-12).
        spent = 0.0
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            body = {
                "model": self.openai_model,
                "temperature": self.openai_temperature,
                "stream": False,
                "max_tokens": _DEFAULT_MAX_TOKENS,
                "messages": [{"role": "user", "content": content}],
            }
            if self.openai_extra_body:
                body.update(self.openai_extra_body)
            # THE CEILING WE ACTUALLY SENT, read off the finished body rather than
            # re-derived from the registry. Those two diverge exactly when it
            # matters: `body.update()` above lets `openai_extra_body.max_tokens`
            # replace the default, and a re-read of the registry would report the
            # default for every overriding player. Recorded because
            # `finish_reason == "length"` is otherwise unattributable — the
            # benchmark cannot tell OUR configuration from the model's own limit,
            # which is the "publishing OUR max_tokens as THEIR incapability"
            # failure this adapter already names in `_response_meta`.
            # (LocalGgufAdapter reaches this line too: it installs its own lower
            # ceiling into `openai_extra_body` before delegating up, so reading the
            # body captures that rather than the hosted default it never sends.)
            cap = body.get("max_tokens")
            # `bool` is a subclass of `int`, and `openai_extra_body` is free-form
            # YAML: `max_tokens: true` would otherwise be recorded as the ceiling 1.
            self._last_request_max_tokens = (
                cap if isinstance(cap, int) and not isinstance(cap, bool) else None)
            self._last_request_body = {k: v for k, v in body.items() if k != "messages"}
            if self.image_input:
                # Constant per player (the image itself is covered by messages_sha256), so the
                # call_config stays one per player rather than one per figure.
                self._last_request_body["image_input"] = "image_url-base64-data-url"
            self._last_request_body["messages_sha256"] = hashlib.sha256(json.dumps(
                body["messages"], ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")).hexdigest()
            if self.openai_extra_headers:
                self._last_request_body["request_headers"] = dict(sorted(self.openai_extra_headers.items()))
            response = requests.post(
                self._url,
                headers={
                    **self.openai_extra_headers,
                    "Authorization": f"Bearer {self._key}",
                    "Content-Type": "application/json",
                },
                json=body,
                timeout=timeout_s,
            )
            # getattr, not attribute access: a response object without a status
            # must fall through to the original non-retrying path rather than
            # raising here. Retry logic must never break a request that used to work.
            status = getattr(response, "status_code", None)
            retryable = (status in _RETRY_STATUSES and attempt < _MAX_ATTEMPTS
                         and not _gateway_failure_is_deterministic(response))
            if not retryable:
                break

            delay = _retry_delay(attempt, response)
            if spent + delay > _MAX_TOTAL_BACKOFF_S:
                logger.warning(
                    "%s: HTTP %s and the %.0fs backoff budget is spent after %d "
                    "attempt(s); giving up so the tournament can continue. Use "
                    "`framework retry-failed` to fill the gap.",
                    self.player_id, status, _MAX_TOTAL_BACKOFF_S, attempt,
                )
                break
            logger.warning(
                "%s: HTTP %s from %s (attempt %d/%d); retrying in %.1fs",
                self.player_id, status, self.openai_model,
                attempt, _MAX_ATTEMPTS, delay,
            )
            time.sleep(delay)
            spent += delay

        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            detail = ""
            try:
                detail = response.text.strip()
            except Exception:
                detail = ""
            # Keep the failure body as this call's raw response. The runner stores raw
            # responses for held-out tasks in article custody, where the diagnosis
            # (413 too large, 429 quota, truncated reasoning) survives even though the
            # held-out record itself keeps only the error TYPE.
            self._last_raw_response = {"http_status": response.status_code,
                                       "error_body": detail[:20000], "attempts": attempt}
            if _gateway_failure_is_deterministic(response):
                cls = (GatewayTruncatedError if _gateway_answer_was_truncated(response)
                       else GatewayModelAnsweredError)
                raise cls(
                    f"{self.player_id}: OpenAI-compatible endpoint returned HTTP "
                    f"{response.status_code}: {detail[:2000]}"
                ) from exc
            if detail:
                raise RuntimeError(
                    f"{self.player_id}: OpenAI-compatible endpoint returned HTTP "
                    f"{response.status_code}: {detail[:500]}"
                ) from exc
            raise
        # NOTE ON SEMANTICS: this records the usage of the SUCCEEDING attempt only.
        # Tokens burned by earlier attempts that failed or timed out are not
        # captured anywhere, so on a retry-heavy run the published cost UNDERSTATES
        # what the provider actually billed. That is deliberate — the recorded cost
        # is "the cost of the answer we published", which is what makes a
        # cost-per-catch figure comparable across players — but it is a claim worth
        # stating rather than leaving for someone to discover from a bill.
        # (Fable 5 cross-review, 2026-08-15.)
        self._last_usage = _usage_from_response(response)
        self._last_meta = _response_meta(response, attempt)
        try:
            self._last_raw_response = response.json()
        except Exception:
            self._last_raw_response = {"non_json_text": (getattr(response, "text", "") or "")[:200000]}
        if self.openai_require_served_model:
            served = _served_entry(self._last_raw_response)
            if served != self.openai_model:
                raise RuntimeError(
                    f"{self.player_id}: asked for {self.openai_model!r} but the response names "
                    f"{served!r}; refusing to score another model's answer under this player")
        content = _chat_content_from_response(response, self.player_id)
        return _extract_json_value(content)

    def last_usage(self) -> dict | None:
        return self._last_usage

    def last_request_max_tokens(self) -> int | None:
        """The output ceiling put on the wire for the most recent ``play_task``."""
        return self._last_request_max_tokens

    def last_response_meta(self) -> dict | None:
        return self._last_meta

    def last_request_body(self) -> dict | None:
        return self._last_request_body

    def last_raw_response(self) -> object | None:
        return self._last_raw_response

    def resolved_tool_version(self) -> str | None:
        return self.openai_model


register_adapter_class("OpenAIChatCompletionsAdapter", OpenAIChatCompletionsAdapter)
