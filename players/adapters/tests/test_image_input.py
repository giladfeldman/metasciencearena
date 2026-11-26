"""Image-input adapters (image-duplication-v1, 2026-11-15): the figure reaches every route, and a
task without a figure never goes out text-only. No network and no real CLI: requests.post and
subprocess.run are replaced, and each test checks what WOULD have been sent."""
from __future__ import annotations

import base64
import io
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from framework import model_call
from framework.player_adapter import build_adapter
from players.adapters import _image_input
from players.adapters._image_input import MissingImage, envelope_image
import players.adapters.codex_cli  # noqa: F401
import players.adapters.gemini_native  # noqa: F401
import players.adapters.llm_image as llm_image
import players.adapters.openai_compatible  # noqa: F401


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (40, 20), "white").save(buf, format="PNG")
    return buf.getvalue()


PNG = _png()


def _env(img: bytes | None = PNG, **inp) -> dict:
    payload = {"prompt_fields": {"caption": "Panels A-D"}}
    if img is not None:
        payload.update(image_b64=base64.b64encode(img).decode(), image_mime="image/png")
    payload.update(inp)
    return {"task_id": "t1", "arena_id": "image-duplication-v1", "task_set_version": "v1", "input": payload}


@pytest.fixture
def prompt(tmp_path):
    p = tmp_path / "v1.md"
    p.write_text("Inspect the figure. Caption: {caption}\nReply JSON.", encoding="utf-8")
    return str(p)


BASE = dict(player_type="ai-model", confidence_strategy="implicit-1.0", deterministic=False,
            prompt_format="str.format")


# ------------------------------------------------------------------ envelope
def test_envelope_image_roundtrip():
    data, mime = envelope_image(_env())
    assert data == PNG and mime == "image/png"


@pytest.mark.parametrize("env, msg", [
    (_env(None), "no input.image_b64"),
    (_env(PNG, image_mime="image/gif"), "image_mime"),
    (_env(b"\xff\xd8\xff not a png"), "signature"),
    ({"input": {"image_b64": "@@notbase64@@"}}, "base64"),
])
def test_envelope_image_refuses_bad_figures(env, msg):
    with pytest.raises(MissingImage, match=msg):
        envelope_image(env)


def test_envelope_image_size_cap(monkeypatch):
    monkeypatch.setattr(_image_input, "MAX_IMAGE_BYTES", 10)
    with pytest.raises(MissingImage, match="cap"):
        envelope_image(_env())


# ------------------------------------------------------------------ OpenAI-compatible
class _Resp:
    status_code = 200
    headers: dict = {}
    text = ""

    def json(self):
        return {"model": "m", "choices": [{"message": {"content": '{"has_issue": false, "findings": []}'},
                                           "finish_reason": "stop"}]}

    def raise_for_status(self):
        pass


def _oai(prompt, **kw):
    return build_adapter({**BASE, "player_id": "p", "player_version": "m", "adapter_class": "OpenAIChatCompletionsAdapter",
                          "openai_model": "m", "openai_base_url_env": "IMG_T_BASE", "openai_api_key_env": "IMG_T_KEY",
                          "prompt_template_path": prompt, **kw})


def test_openai_sends_image_url_part(prompt, monkeypatch):
    monkeypatch.setenv("IMG_T_BASE", "https://example.invalid/v1")
    monkeypatch.setenv("IMG_T_KEY", "k")
    sent = {}
    monkeypatch.setattr("requests.post", lambda url, **kw: sent.update(kw["json"]) or _Resp())
    ad = _oai(prompt, image_input=True)
    out = ad.play_task(_env(), timeout_s=5)
    assert out == {"has_issue": False, "findings": []}
    content = sent["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "Inspect the figure. Caption: Panels A-D\nReply JSON."}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"] == "data:image/png;base64," + base64.b64encode(PNG).decode()
    assert ad.last_request_body()["image_input"] == "image_url-base64-data-url"


def test_openai_missing_image_raises_before_any_request(prompt, monkeypatch):
    monkeypatch.setenv("IMG_T_BASE", "https://example.invalid/v1")
    monkeypatch.setenv("IMG_T_KEY", "k")
    monkeypatch.setattr("requests.post", lambda *a, **k: pytest.fail("a request went out without the figure"))
    with pytest.raises(MissingImage):
        _oai(prompt, image_input=True).play_task(_env(None), timeout_s=5)


def test_openai_without_image_input_is_text_only(prompt, monkeypatch):
    monkeypatch.setenv("IMG_T_BASE", "https://example.invalid/v1")
    monkeypatch.setenv("IMG_T_KEY", "k")
    sent = {}
    monkeypatch.setattr("requests.post", lambda url, **kw: sent.update(kw["json"]) or _Resp())
    _oai(prompt).play_task(_env(), timeout_s=5)
    assert isinstance(sent["messages"][0]["content"], str)


# ------------------------------------------------------------------ Gemini
class _GResp:
    status_code = 200
    text = ""

    def json(self):
        return {"candidates": [{"content": {"parts": [{"text": '{"has_issue": true, "findings": []}'}]},
                                "finishReason": "STOP"}], "modelVersion": "gemini-x"}


def test_gemini_sends_inline_data(prompt, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    sent = {}
    monkeypatch.setattr("requests.post", lambda url, **kw: sent.update(kw["json"]) or _GResp())
    ad = build_adapter({**BASE, "player_id": "g", "player_version": "gemini-x", "adapter_class": "GeminiGenerateContentAdapter",
                        "gemini_model": "gemini-x", "prompt_template_path": prompt, "gemini_image_input": True})
    assert ad.play_task(_env(), timeout_s=5) == {"has_issue": True, "findings": []}
    parts = sent["contents"][0]["parts"]
    assert parts[1] == {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(PNG).decode()}}
    with pytest.raises(MissingImage):
        ad.play_task(_env(None), timeout_s=5)


# ------------------------------------------------------------------ CLI fakes
def _fake_prepare(captured):
    def prepare(argv, *, effort, purpose, cwd=None, allow_tools=(), **kw):
        captured.setdefault("plans", []).append({"argv": list(argv), "cwd": cwd, "allow_tools": tuple(allow_tools),
                                                 "purpose": purpose})
        return SimpleNamespace(argv=list(argv), spawn={"cwd": str(cwd) if cwd else None})
    return prepare


def test_codex_attaches_image_from_fresh_cwd(prompt, monkeypatch):
    cap: dict = {}
    monkeypatch.setattr(model_call, "prepare", _fake_prepare(cap))
    monkeypatch.setattr(model_call, "finish", lambda plan, **kw: {"launch": {}})
    monkeypatch.setattr("shutil.which", lambda b: f"/bin/{b}")

    def run(argv, input, **kw):
        img = [a for a in argv if a.startswith("--image=")]
        assert len(img) == 1
        path = Path(img[0].split("=", 1)[1])
        assert path.read_bytes() == PNG and path.parent == Path(kw["cwd"])
        assert sorted(p.name for p in path.parent.iterdir()) == ["figure.png"]
        cap["path"] = path
        cap["prompt"] = input
        return subprocess.CompletedProcess(argv, 0, '{"has_issue": false, "findings": []}',
                                           "model: gpt-6-luna\nreasoning effort: medium\n")
    monkeypatch.setattr(subprocess, "run", run)
    ad = build_adapter({**BASE, "player_id": "c", "player_version": "codex-cli/gpt-6-luna", "adapter_class": "CodexCliAdapter",
                        "codex_model": "gpt-6-luna", "codex_effort": "medium", "prompt_template_path": prompt,
                        "codex_image_input": True})
    assert ad.play_task(_env(), timeout_s=5) == {"has_issue": False, "findings": []}
    assert not cap["path"].parent.exists(), "the per-task scratch dir must be removed"
    assert "Caption: Panels A-D" in cap["prompt"]
    assert ad.last_request_body()["image_input"].startswith("codex-exec --image")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("codex ran without the figure"))
    with pytest.raises(MissingImage):
        ad.play_task(_env(None), timeout_s=5)


def test_claude_image_read_tool_only_and_fresh_cwd(prompt, monkeypatch):
    cap: dict = {}
    monkeypatch.setattr(model_call, "prepare", _fake_prepare(cap))
    monkeypatch.setattr(model_call, "finish", lambda plan, **kw: {"launch": {}})
    monkeypatch.setattr("shutil.which", lambda b: f"/bin/{b}")

    def run(argv, input, **kw):
        cwd = Path(kw["cwd"])
        assert sorted(p.name for p in cwd.iterdir()) == ["figure.png"]
        assert (cwd / "figure.png").read_bytes() == PNG
        cap["cwd"], cap["prompt"] = cwd, input
        env = {"result": '{"has_issue": true, "findings": [{"panels": ["A", "C"]}]}', "usage": {
            "input_tokens": 10, "output_tokens": 5}, "modelUsage": {"claude-haiku-5-5": {}}, "stop_reason": "end_turn"}
        return subprocess.CompletedProcess(argv, 0, json.dumps(env), "")
    monkeypatch.setattr(subprocess, "run", run)
    ad = build_adapter({**BASE, "player_id": "h", "player_version": "claude-haiku-5-5", "adapter_class": "ClaudeCliImageAdapter",
                        "cli_command": ["claude", "--print", "--model", "claude-haiku-5-5"], "cli_effort": "medium",
                        "cli_json_envelope": "claude", "prompt_template_path": prompt})
    out = ad.play_task(_env(), timeout_s=5)
    assert out == {"has_issue": True, "findings": [{"panels": ["A", "C"]}]}
    task_plan = cap["plans"][-1]
    assert task_plan["allow_tools"] == ("Read",)
    assert Path(task_plan["cwd"]) == cap["cwd"] and not cap["cwd"].exists()
    assert cap["prompt"].startswith("Inspect the figure. Caption: Panels A-D")
    assert "`figure.png`" in cap["prompt"]
    assert ad.last_usage()["completion_tokens"] == 5
    assert ad.last_request_body() is None  # call_config comes from the model_call launch block
    assert ad.containment_block()["allow_tools"] == ["Read"]
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("claude ran without the figure"))
    with pytest.raises(MissingImage):
        ad.play_task(_env(None), timeout_s=5)


def test_claude_image_refuses_other_clis(prompt):
    with pytest.raises(ValueError, match="claude CLI only"):
        llm_image.ClaudeCliImageAdapter(player_id="x", player_version="x", player_type="ai-model",
                                        confidence_strategy="implicit-1.0", deterministic=False,
                                        cli_command=["codex", "exec"], prompt_template_path=prompt)


# ------------------------------------------------------------------ classification
def test_new_class_is_classified_and_cloud():
    from framework.container import placement
    from framework.runner import is_cloud_player
    entry = {"player_id": "h", "adapter_class": "ClaudeCliImageAdapter"}
    assert placement(entry) == "host-exempt"
    assert is_cloud_player(entry) is True
    for cls in ("OpenAIChatCompletionsAdapter", "GeminiGenerateContentAdapter"):
        assert placement({"player_id": "x", "adapter_class": cls, "image_input": True}) == "container"


# ------------------------------------------------------------------ metadata never reaches the model
LEAKY = {"task_id": "real-retracted-0042", "difficulty": 4,
         "source": {"doi": "10.9999/leak.doi", "notice": "RETRACTION-NOTICE-LEAK"}}
LEAK_MARKERS = ("real-retracted-0042", "10.9999/leak.doi", "RETRACTION-NOTICE-LEAK", "difficulty")


def _leaky_env() -> dict:
    env = _env()
    env.update(task_id=LEAKY["task_id"], difficulty=LEAKY["difficulty"])
    env["input"]["source"] = LEAKY["source"]
    return env


def _assert_clean(text: str):
    for m in LEAK_MARKERS:
        assert m not in text, f"envelope metadata {m!r} reached the model"


def test_no_adapter_puts_envelope_metadata_in_the_prompt(prompt, monkeypatch):
    """S1 trap 1: difficulty says control vs retracted, task_id says real vs synthetic, source
    names the paper. The prompt is built from input.prompt_fields only, on every route."""
    monkeypatch.setenv("IMG_T_BASE", "https://example.invalid/v1")
    monkeypatch.setenv("IMG_T_KEY", "k")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    sent = []
    monkeypatch.setattr("requests.post", lambda url, **kw: sent.append(json.dumps(kw["json"])) or (
        _GResp() if "contents" in kw["json"] else _Resp()))
    _oai(prompt, image_input=True).play_task(_leaky_env(), timeout_s=5)
    build_adapter({**BASE, "player_id": "g", "player_version": "gemini-x", "adapter_class": "GeminiGenerateContentAdapter",
                   "gemini_model": "gemini-x", "prompt_template_path": prompt, "gemini_image_input": True}
                  ).play_task(_leaky_env(), timeout_s=5)
    assert len(sent) == 2
    for body in sent:
        _assert_clean(body.split('"image_url"')[0].split('"inline_data"')[0])

    cap: dict = {}
    monkeypatch.setattr(model_call, "prepare", _fake_prepare(cap))
    monkeypatch.setattr(model_call, "finish", lambda plan, **kw: {"launch": {}})
    monkeypatch.setattr("shutil.which", lambda b: f"/bin/{b}")

    def run(argv, input, **kw):
        cap.setdefault("prompts", []).append(input)
        cap.setdefault("argv", []).append(" ".join(argv))
        cap.setdefault("files", []).append(sorted(p.name for p in Path(kw["cwd"]).iterdir()))
        if argv[0].endswith("claude"):
            return subprocess.CompletedProcess(argv, 0, json.dumps({"result": '{"has_issue": false, "findings": []}',
                                                                    "usage": {}}), "")
        return subprocess.CompletedProcess(argv, 0, '{"has_issue": false, "findings": []}', "")
    monkeypatch.setattr(subprocess, "run", run)
    build_adapter({**BASE, "player_id": "c", "player_version": "codex-cli/gpt-6-luna", "adapter_class": "CodexCliAdapter",
                   "codex_model": "gpt-6-luna", "codex_effort": "medium", "prompt_template_path": prompt,
                   "codex_image_input": True}).play_task(_leaky_env(), timeout_s=5)
    build_adapter({**BASE, "player_id": "h", "player_version": "claude-haiku-5-5", "adapter_class": "ClaudeCliImageAdapter",
                   "cli_command": ["claude", "--print", "--model", "claude-haiku-5-5"], "cli_effort": "medium",
                   "cli_json_envelope": "claude", "prompt_template_path": prompt}).play_task(_leaky_env(), timeout_s=5)
    assert len(cap["prompts"]) == 2
    for text in cap["prompts"] + cap["argv"]:
        _assert_clean(text)
    # S1 trap 2: the image file carries a neutral name, never the task id
    assert cap["files"] == [["figure.png"], ["figure.png"]]
