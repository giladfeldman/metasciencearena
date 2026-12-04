"""CodexCliAdapter -- one `codex exec` call per task, at a STATED model and reasoning effort.

WHY A CLASS OF ITS OWN. `SubprocessCliAdapter` runs `codex exec` too, but it records no
call_config (it sends no request body the runner can read), so the effort a Codex player ran
at was nowhere on its records, and it only fills `{{INPUT_TEXT}}` prompts. A different effort
is a different instrument (players/registry.yaml), so this adapter:

  * requires `codex_model` and `codex_effort` on the registry entry and passes the effort as
    `-c model_reasoning_effort=<effort>` (Codex CLI 0.166 `-c key=value`; the values a model
    accepts are listed in ~/.codex/models_cache.json, `supported_reasoning_levels`);
  * reports them through `last_request_body()`, so the runner stores a call_config with
    `reasoning_effort` set (framework/run_env.py, api_type `codex-cli-exec`);
  * READS BACK what the CLI says it ran: `codex exec` prints a header on stderr
    (`model: ...`, `reasoning effort: ...`, `sandbox: ...`) and `tokens used N` at the end.
    A header whose model or effort differs from the request RAISES, so a setting the CLI
    dropped can never be published under the requested label (LESSONS: verify a setting from
    the response, never from the config). A header that is absent is recorded as absent
    (`effort_confirmed: false`), not assumed.
  * fills arena-owned `str.format` prompts from `input.prompt_fields` exactly as the
    OpenAI-compatible and Anthropic adapters do (CRLF -> LF first).

Containment is framework/hermetic.py's, unchanged: `--ignore-user-config --skip-git-repo-check
--sandbox read-only --cd <scratch dir>`, sanitized environment, prompt on stdin. Billing is the
ChatGPT plan; no per-token price is recorded (last_usage reports the CLI's own token count only).

NOT VERIFIED HERE: no Codex call was made while writing this adapter (2026-11-07). The header
format is taken from a saved pilot log (codex-cli 0.166.0, ground_truth/i4r-pilot-2026-11/rung5/
luna_error.log). The first real run must confirm `effort_confirmed: true` on its records.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

from framework import model_call
from framework.prompt_fill import fill_template
from framework.player_adapter import (
    SubprocessCliAdapter,
    _extract_json_value,
    register_adapter_class,
)

#: Effort values Codex CLI 0.166 accepts for the models this project registers (models_cache.json).
CODEX_EFFORTS = ("low", "medium", "high", "xhigh", "max", "ultra")

_HEADER_RE = {
    "model": re.compile(r"^model:\s*(\S+)\s*$", re.M),
    "reasoning_effort": re.compile(r"^reasoning effort:\s*(\S+)\s*$", re.M),
    "sandbox": re.compile(r"^sandbox:\s*(.+?)\s*$", re.M),
    "provider": re.compile(r"^provider:\s*(\S+)\s*$", re.M),
    "cli_version": re.compile(r"^OpenAI Codex v(\S+)\s*$", re.M),
}
_TOKENS_RE = re.compile(r"tokens used\s*\n\s*([\d,]+)", re.I)


def parse_codex_stderr(stderr: str) -> dict:
    """The settings `codex exec` reports having used, and its token count (None when absent)."""
    out: dict = {}
    for key, rx in _HEADER_RE.items():
        m = rx.search(stderr or "")
        out[key] = m.group(1) if m else None
    m = _TOKENS_RE.search(stderr or "")
    out["tokens_used"] = int(m.group(1).replace(",", "")) if m else None
    return out


class CodexCliAdapter(SubprocessCliAdapter):
    """One hermetic `codex exec` call per task at a pinned model and reasoning effort."""

    def __init__(self, *args, codex_model: str, codex_effort: str, prompt_template_path: str | Path,
                 prompt_format: str = "replace", codex_image_input: bool = False, **kwargs):
        model = (codex_model or "").strip()
        if not model:
            raise ValueError("codex_model must be set")
        if codex_effort not in CODEX_EFFORTS:
            raise ValueError(f"codex_effort={codex_effort!r}; it must be one of {CODEX_EFFORTS}. It is "
                             "required: Codex models do not share a default effort.")
        if prompt_format not in ("replace", "str.format"):
            raise ValueError(f"unknown prompt_format {prompt_format!r}")
        cli = ["codex", "exec", "--model", model, "-c", f"model_reasoning_effort={codex_effort}"]
        super().__init__(*args, cli_command=cli, prompt_template_path=prompt_template_path, **kwargs)
        self.codex_model = model
        self.codex_effort = codex_effort
        self.prompt_format = prompt_format
        #: Image arenas (2026-11-15): write the envelope's figure (players/adapters/_image_input.py)
        #: into a FRESH per-task scratch cwd and attach it with `--image=<file>`. Codex reads the
        #: file client-side and sends it with the prompt; the read-only sandbox still refuses the
        #: model every shell command (framework/hermetic.py), so the attachment is its only input.
        self.codex_image_input = bool(codex_image_input)
        self._last_request_body: dict | None = None
        self._last_raw: dict | None = None

    def render_prompt(self, envelope: dict) -> str:
        payload = envelope["input"]
        if self.prompt_format == "str.format":
            if not isinstance(payload, dict) or not isinstance(payload.get("prompt_fields"), dict):
                raise RuntimeError(f"{self.player_id}: prompt_format str.format needs input.prompt_fields")
            return self._template.replace("\r\n", "\n").format(**payload["prompt_fields"])
        import json
        text = payload["text"] if isinstance(payload, dict) and "text" in payload else json.dumps(payload, ensure_ascii=False)
        return fill_template(self._template, text)

    def play_task(self, envelope: dict, *, timeout_s: int) -> dict:
        if self._template is None or self._resolved_command is None:
            self.prepare()
        self._last_usage = None
        self._last_meta = None
        self._last_request_body = None
        self._last_raw = None
        prompt = self.render_prompt(envelope)
        # Every Codex launch goes through the recorder (framework/model_call.py, schema v13): it
        # validates the effort against the model's catalogue, hardens the argv (framework/hermetic.py)
        # and returns the per-call block the runner stores as `model_call`.
        argv0, cwd, img_dir = list(self._resolved_command), None, None
        if self.codex_image_input:
            import shutil
            import uuid
            from framework import hermetic
            from players.adapters._image_input import SUFFIX, envelope_image
            img, mime = envelope_image(envelope)
            img_dir = hermetic.hermetic_cwd(tag=f"codex-image-{uuid.uuid4().hex[:12]}")
            img_path = img_dir / f"figure{SUFFIX[mime]}"
            img_path.write_bytes(img)
            argv0 += [f"--image={img_path}"]
            cwd = img_dir
        try:
            return self._play_prepared(argv0, cwd, prompt, timeout_s)
        finally:
            if img_dir is not None:
                shutil.rmtree(img_dir, ignore_errors=True)

    def _play_prepared(self, argv0: list[str], cwd, prompt: str, timeout_s: int) -> dict:
        plan = model_call.prepare(argv0, effort=self.codex_effort, cwd=cwd,
                                  purpose=f"player-{self.player_id}")
        argv, spawn = list(plan.argv), dict(plan.spawn)
        self._last_model_call = None
        # Recorded BEFORE the call so a failed call still names the settings it was made with.
        self._last_request_body = {
            "api": "codex-cli-exec", "model": self.codex_model, "reasoning_effort": self.codex_effort,
            "sandbox": "read-only", "ignore_user_config": True, "prompt_via": "stdin",
            "prompt_format": self.prompt_format,
        }
        if self.codex_image_input:
            self._last_request_body["image_input"] = "codex-exec --image (file in a fresh scratch cwd)"
        proc = None
        try:
            proc = subprocess.run(argv, input=prompt, capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", timeout=timeout_s, check=False, **spawn)
        finally:
            # On every exit path, a timeout included: a failed call is evidence too.
            self._last_model_call = model_call.finish(
                plan, returncode=proc.returncode if proc else None,
                stdout=proc.stdout if proc else None, stderr=proc.stderr if proc else None)
        seen = parse_codex_stderr(proc.stderr)
        self._last_raw = {"stdout": proc.stdout, "stderr_header": seen, "returncode": proc.returncode}
        if proc.returncode != 0:
            raise RuntimeError(f"codex exited {proc.returncode}: {proc.stderr.strip()[-300:]}")
        for key, asked in (("model", self.codex_model), ("reasoning_effort", self.codex_effort)):
            if seen[key] is not None and seen[key] != asked:
                raise RuntimeError(f"codex reports {key} {seen[key]!r} but {asked!r} was requested; "
                                   "the record would carry a setting that did not run")
        # Only run-record schema v12 response_meta fields. What we sent goes in `sampling`, with what the
        # CLI's own header reported back beside it (effort_confirmed: the header named the effort we asked
        # for; a header that names another effort already raised above). The CLI version goes to
        # provenance.resolved_tool_version via resolved_tool_version().
        self._cli_version = seen["cli_version"]
        self._last_meta = {"served_model": seen["model"],
                           "sampling": {"reasoning_effort": self.codex_effort, "sandbox": "read-only",
                                        "cli_header_reported": {"reasoning_effort": seen["reasoning_effort"],
                                                                "sandbox": seen["sandbox"]},
                                        "effort_confirmed": seen["reasoning_effort"] == self.codex_effort}}
        if seen["tokens_used"] is not None:
            self._last_usage = {"total_tokens": seen["tokens_used"]}
        return _extract_json_value(proc.stdout)

    def resolved_tool_version(self) -> str | None:
        """The codex-cli version its own stderr header printed on the last call (None before a call)."""
        return getattr(self, "_cli_version", None)

    def last_request_body(self) -> dict | None:
        return dict(self._last_request_body) if self._last_request_body else None

    def last_response_meta(self) -> dict | None:
        return dict(self._last_meta) if self._last_meta else None

    def last_raw_response(self) -> object | None:
        return self._last_raw

    def last_usage(self) -> dict | None:
        return dict(self._last_usage) if self._last_usage else None


register_adapter_class("CodexCliAdapter", CodexCliAdapter)
