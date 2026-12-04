"""ClaudeCliImageAdapter -- one `claude --print` call per image task, on the Claude Max plan.

The Claude CLI has no image-attachment flag. It reads an image only through its Read tool, on a
file it can reach (measured 2026-11-15 by the coordinating session; the llm_pdf.py pattern). So
each task gets:

* a FRESH scratch working directory outside the repo (framework.hermetic.hermetic_cwd), holding
  exactly one file: the figure, named ``figure.png`` / ``figure.jpg``;
* ``--tools Read`` and nothing else (framework.hermetic), with user settings, CLAUDE.md memory
  and MCP servers stripped, so Read can open the figure and is BLOCKED outside the cwd (verified
  for Read on claude-code 2.1.224, 2026-08-19; re-probed for images by
  players/tools/image_nonce_probe.py);
* the arena prompt (``prompt_format: str.format`` from ``input.prompt_fields``) followed by ONE
  line naming the file. That line is part of the instrument and is recorded as
  ``image_instruction`` in the call settings.

The directory is deleted after the call. Telemetry (usage, served model, provider-reported cost)
comes from the CLI's ``--output-format json`` envelope, as for every Claude CLI player.
"""
from __future__ import annotations

import shutil
import subprocess
import uuid

from framework.prompt_fill import fill_template
from framework import hermetic, model_call
from framework.player_adapter import SubprocessCliAdapter, _extract_json_value, register_adapter_class
from players.adapters._image_input import SUFFIX, envelope_image

ALLOW_TOOLS = ("Read",)

#: Appended verbatim after the arena prompt. Changing it is a new instrument.
IMAGE_INSTRUCTION = ("\n\nThe figure image for this task is the file `{name}` in your current working "
                     "directory. Open it with the Read tool before answering. It is the only file there.\n")


class ClaudeCliImageAdapter(SubprocessCliAdapter):
    """Hermetic `claude --print` with one figure file and the Read tool only."""

    def __init__(self, *args, prompt_format: str = "str.format", **kwargs):
        kwargs.setdefault("cli_json_envelope", "claude")
        super().__init__(*args, **kwargs)
        if hermetic.effective_binary(self.cli_command) != "claude":
            raise ValueError("ClaudeCliImageAdapter drives the claude CLI only")
        if prompt_format not in ("replace", "str.format"):
            raise ValueError(f"unknown prompt_format {prompt_format!r}")
        self.prompt_format = prompt_format
        self._last_request_body: dict | None = None
        self._last_raw: dict | None = None

    def render_prompt(self, envelope: dict, name: str) -> str:
        payload = envelope["input"]
        tpl = self._template.replace("\r\n", "\n")
        if self.prompt_format == "str.format":
            if not isinstance(payload.get("prompt_fields"), dict):
                raise RuntimeError(f"{self.player_id}: prompt_format str.format needs input.prompt_fields")
            body = tpl.format(**payload["prompt_fields"])
        else:
            body = fill_template(tpl, str(payload.get("text", "")))
        return body + IMAGE_INSTRUCTION.format(name=name)

    def containment_block(self) -> dict | None:
        return hermetic.record_containment(self.cli_command, allow_tools=ALLOW_TOOLS)

    def play_task(self, envelope: dict, *, timeout_s: int) -> dict:
        if self._template is None or self._resolved_command is None:
            self.prepare()
        self._last_usage = None
        self._last_meta = None
        self._last_model_call = None
        self._last_request_body = None
        self._last_raw = None
        img, mime = envelope_image(envelope)  # raises before any call when the figure is missing
        name = f"figure{SUFFIX[mime]}"
        workspace = hermetic.hermetic_cwd(tag=f"claude-image-{uuid.uuid4().hex[:12]}")
        try:
            (workspace / name).write_bytes(img)
            prompt = self.render_prompt(envelope, name)
            extra_env = ({"CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(self.cli_max_output_tokens)}
                         if self.cli_max_output_tokens is not None else None)
            plan = model_call.prepare(self._resolved_command, effort=self.cli_effort,
                                      effort_reason=self.cli_effort_reason, cwd=workspace,
                                      allow_tools=ALLOW_TOOLS, purpose=f"player-{self.player_id}",
                                      extra_env=extra_env)
            self._last_request_body = {
                "api": "claude-cli-print", "model": hermetic_model(self.cli_command),
                "reasoning_effort": self.cli_effort, "tools": list(ALLOW_TOOLS),
                "image_input": "file in a fresh scratch cwd, opened with the Read tool",
                "image_instruction": IMAGE_INSTRUCTION, "prompt_format": self.prompt_format,
                "max_output_tokens": self.cli_max_output_tokens,
            }
            proc = None
            try:
                proc = subprocess.run(plan.argv, input=prompt, capture_output=True, text=True,
                                      encoding="utf-8", errors="replace", timeout=timeout_s,
                                      check=False, **plan.spawn)
            finally:
                self._last_model_call = model_call.finish(
                    plan, returncode=proc.returncode if proc else None,
                    stdout=proc.stdout if proc else None, stderr=proc.stderr if proc else None)
            self._last_stdout = proc.stdout
            self._last_raw = {"stdout": proc.stdout, "returncode": proc.returncode}
            if proc.returncode != 0:
                from framework.player_adapter import _cli_envelope_error
                reason = proc.stderr.strip()[:300] or _cli_envelope_error(proc.stdout)
                raise RuntimeError(f"claude exited {proc.returncode}: {reason}")
            return _extract_json_value(self._unwrap_claude_envelope(proc.stdout))
        finally:
            shutil.rmtree(workspace, ignore_errors=True)

    def last_request_body(self) -> dict | None:
        """None, like every Claude CLI player: the runner then builds the call_config from the
        model_call launch block (framework.run_env.build_cli_call_config), which holds the real
        argv, effort, tools and session-log facts. framework.run_env.build_call_config has no
        branch for a Claude CLI body and would label it openai-chat-completions."""
        return None

    def image_call_settings(self) -> dict | None:
        """What this adapter added for the image (kept in the raw response for audit)."""
        return dict(self._last_request_body) if self._last_request_body else None

    def last_raw_response(self) -> object | None:
        if self._last_raw is None:
            return None
        return {**self._last_raw, "image_call_settings": self.image_call_settings()}

    def last_request_max_tokens(self) -> int | None:
        return self.cli_max_output_tokens


def hermetic_model(argv) -> str | None:
    argv = list(argv)
    return argv[argv.index("--model") + 1] if "--model" in argv[:-1] else None


register_adapter_class("ClaudeCliImageAdapter", ClaudeCliImageAdapter)
