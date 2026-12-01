"""Tests for the local OpenAI-compatible codex shim.

The shim translates OpenAI chat-completions / embeddings requests into local
calls (codex CLI for chat; sentence-transformers or a hashing fallback for
embeddings) so regcheck can run with NO OpenAI API key.

These tests monkeypatch the network-bound primitives (`codex_complete`) so they
run fast and offline.
"""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import pytest

from players.regcheck_shim import openai_shim


def _post(base_url: str, path: str, body: dict) -> dict:
    req = urllib.request.Request(
        base_url + path,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer dummy"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


@pytest.fixture()
def running_shim(monkeypatch):
    """Start make_server(0) on an ephemeral port in a thread; yield its base URL.

    Embeddings are forced onto the deterministic hashing fallback via the shim's
    own `REGCHECK_SHIM_NO_ST` switch. Without it these tests were NOT offline as
    the module docstring claims: `/v1/embeddings` lazily constructs
    `SentenceTransformer("all-MiniLM-L6-v2")`, which fetches and loads the model
    on first use and blew past `_post`'s 10s timeout. The symptom was an
    order-dependent flake — whichever embeddings test ran first paid the load and
    failed, the second passed off the in-process cache — so the file reported
    "1 failed, 3 passed" no matter which test was actually at fault.

    `_ST_TRIED` must be reset too: `_get_st_model` short-circuits on it, so the
    env var alone is ignored once any earlier test in the session has already
    loaded the model.

    These tests pin the shim's HTTP contract (shape, determinism, distinctness),
    all of which the hashing fallback satisfies — embedding *quality* is not what
    they measure.
    """
    monkeypatch.setenv("REGCHECK_SHIM_NO_ST", "1")
    monkeypatch.setattr(openai_shim, "_ST_TRIED", False)
    monkeypatch.setattr(openai_shim, "_ST_MODEL", None)
    monkeypatch.setattr(openai_shim, "EMBED_FORWARD", None, raising=False)
    monkeypatch.setattr(openai_shim, "EMBED_FAILURES", 0, raising=False)
    monkeypatch.setattr(openai_shim, "_FORWARD_BACKOFF_S", (0, 0), raising=False)
    monkeypatch.setattr(openai_shim, "codex_complete", lambda prompt, **kw: "STUBBED")
    server = openai_shim.make_server(port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_chat_completions_returns_codex_answer(running_shim):
    body = {
        "model": "gpt-5",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Say hi."},
        ],
    }
    data = _post(running_shim, "/v1/chat/completions", body)
    assert data["object"] == "chat.completion"
    assert data["choices"][0]["message"]["role"] == "assistant"
    assert data["choices"][0]["message"]["content"] == "STUBBED"
    assert data["choices"][0]["finish_reason"] == "stop"
    assert "usage" in data


def test_chat_completions_concatenates_messages(monkeypatch, running_shim):
    captured = {}

    def fake(prompt, **kw):
        captured["prompt"] = prompt
        return "OK"

    monkeypatch.setattr(openai_shim, "codex_complete", fake)
    body = {
        "model": "gpt-5",
        "messages": [
            {"role": "system", "content": "SYS_MARKER"},
            {"role": "user", "content": "USER_MARKER"},
        ],
    }
    _post(running_shim, "/v1/chat/completions", body)
    assert "SYS_MARKER" in captured["prompt"]
    assert "USER_MARKER" in captured["prompt"]


def test_embeddings_shape_and_determinism(running_shim):
    body = {"model": "text-embedding-3-large", "input": ["alpha", "beta"]}
    data = _post(running_shim, "/v1/embeddings", body)
    assert data["object"] == "list"
    assert len(data["data"]) == 2
    assert data["data"][0]["object"] == "embedding"
    vec0 = data["data"][0]["embedding"]
    assert isinstance(vec0, list) and len(vec0) > 0
    # Determinism: same input -> same vector.
    data2 = _post(running_shim, "/v1/embeddings", body)
    assert data2["data"][0]["embedding"] == vec0
    # Distinct inputs -> distinct vectors.
    assert data["data"][1]["embedding"] != vec0


def test_embeddings_accepts_single_string(running_shim):
    body = {"model": "text-embedding-3-large", "input": "just one"}
    data = _post(running_shim, "/v1/embeddings", body)
    assert len(data["data"]) == 1


def test_codex_runs_contained_with_the_prompt_on_stdin(monkeypatch):
    # Failing-first 2026-10-30: codex_complete ran `codex exec` with the runner's cwd
    # (the repo, which holds arena answer keys), the user's config, no sandbox, and the
    # whole prompt as argv (full papers exceed Windows' 32,767-char command line).
    import subprocess
    from pathlib import Path
    seen = {}

    def fake_run(argv, input=None, **kw):
        seen.update(argv=list(argv), input=input, cwd=kw.get("cwd"))
        out = argv[argv.index("-o") + 1]
        Path(out).write_text('{"ok": true}', encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(openai_shim.subprocess, "run", fake_run)
    monkeypatch.setattr(openai_shim, "CODEX_EFFORT", "low")
    # Its own model: it passed only after another test file left one in the module global
    # (exposed 2026-11-26 when the public-mirror suite first ran in shards).
    monkeypatch.setattr(openai_shim, "CODEX_MODEL", "gpt-6-luna")
    prompt = "Compare the preregistration and the paper. " * 2000
    assert openai_shim.codex_complete(prompt, want_json=True) == '{"ok": true}'
    argv = seen["argv"]
    assert "--sandbox" in argv and argv[argv.index("--sandbox") + 1] == "read-only"
    assert "--ignore-user-config" in argv
    assert prompt not in argv and seen["input"] == prompt
    repo = Path(__file__).resolve().parents[3]
    cwd = Path(seen["cwd"]).resolve()
    assert cwd != repo and repo not in cwd.parents
    # Found by the 2026-10-30 smoke run: codex exits 2 on a flag given twice
    # ("--skip-git-repo-check cannot be used multiple times"), which the fake hid.
    flags = [a for a in argv if a.startswith("--")]
    assert len(flags) == len(set(flags)), flags


# d-c4f975: NIM retired nemotron-3-embed-1b (410 Gone, 2026-11-23). Its successor
# nemotron-3.5-embed-1b refuses a request without input_type, which RegCheck never sends,
# so the shim forwards RegCheck's embeddings requests and adds it.
_FWD = {"url": "https://integrate.api.nvidia.com/v1", "api_key": "nvapi-test",
        "model": "nvidia/nemotron-3.5-embed-1b", "input_type": "query"}


def test_embeddings_forward_to_the_pinned_model_with_input_type(monkeypatch, running_shim):
    seen = {}

    def fake_post(url, payload, api_key):
        seen.update(url=url, payload=payload, api_key=api_key)
        # upstream may answer out of order; the shim must restore input order
        return {"data": [{"index": 1, "embedding": [0.0, 1.0]},
                         {"index": 0, "embedding": [1.0, 0.0]}],
                "usage": {"prompt_tokens": 7, "total_tokens": 7}}

    monkeypatch.setattr(openai_shim, "EMBED_FORWARD", dict(_FWD))
    monkeypatch.setattr(openai_shim, "_nim_post", fake_post)
    out = _post(running_shim, "/v1/embeddings",
                {"input": ["passage one", "query two"], "model": "whatever-regcheck-sent"})
    assert seen["url"] == "https://integrate.api.nvidia.com/v1/embeddings"
    assert seen["api_key"] == "nvapi-test"
    assert seen["payload"] == {"input": ["passage one", "query two"],
                               "model": "nvidia/nemotron-3.5-embed-1b",
                               "input_type": "query", "encoding_format": "float"}
    assert [d["embedding"] for d in out["data"]] == [[1.0, 0.0], [0.0, 1.0]]
    assert out["model"] == "nvidia/nemotron-3.5-embed-1b"


@pytest.mark.parametrize("failure", ["raise", "short"])
def test_a_failed_forward_is_an_error_never_the_hashing_stand_in(monkeypatch, running_shim,
                                                                failure):
    def fake_post(url, payload, api_key):
        if failure == "raise":
            raise RuntimeError("HTTP 410 Gone")
        return {"data": [{"index": 0, "embedding": [1.0]}]}  # 1 vector for 2 inputs

    monkeypatch.setattr(openai_shim, "EMBED_FORWARD", dict(_FWD))
    monkeypatch.setattr(openai_shim, "_nim_post", fake_post)
    with pytest.raises(urllib.error.HTTPError) as err:
        _post(running_shim, "/v1/embeddings", {"input": ["a", "b"], "model": "m"})
    assert err.value.code == 500
    assert openai_shim.EMBED_FAILURES == 1  # counted, so the adapter errors the task


# Consult 2026-11-27 round 2 (Sonnet), finding 1: a permanent error (410 retired, 401, 400)
# is not retried; a 429 / 5xx / timeout is.
def _http_error(code):
    return urllib.error.HTTPError("u", code, "x", {}, None)


@pytest.mark.parametrize("code,calls", [(410, 1), (401, 1), (400, 1), (429, 3), (503, 3)])
def test_only_transient_forward_errors_are_retried(monkeypatch, code, calls):
    seen = []

    def failing(url, payload, api_key):
        seen.append(1)
        raise _http_error(code)

    monkeypatch.setattr(openai_shim, "_nim_post", failing)
    monkeypatch.setattr(openai_shim, "_FORWARD_BACKOFF_S", (0, 0))
    monkeypatch.setattr(openai_shim, "EMBED_FAILURES", 0)
    with pytest.raises(urllib.error.HTTPError):
        openai_shim.forward_embeddings(["x"], dict(_FWD))
    assert len(seen) == calls and openai_shim.EMBED_FAILURES == 1


# Finding 2: a forward still in flight when the next task starts must not error that task.
def test_a_failure_from_an_earlier_task_generation_is_not_counted(monkeypatch):
    def late(url, payload, api_key):
        openai_shim.new_task()  # the adapter moved on to the next task meanwhile
        raise _http_error(410)

    monkeypatch.setattr(openai_shim, "_nim_post", late)
    openai_shim.new_task()
    with pytest.raises(urllib.error.HTTPError):
        openai_shim.forward_embeddings(["x"], dict(_FWD))
    assert openai_shim.EMBED_FAILURES == 0


# Finding 3: a failed judge (codex) call makes RegCheck write a degraded dimension; count it
# so the adapter errors the task instead of scoring the dimension as missed.
def test_a_failed_chat_call_is_counted(monkeypatch, running_shim):
    def boom(prompt, **kw):
        raise RuntimeError("codex exited 1")

    monkeypatch.setattr(openai_shim, "codex_complete", boom)
    openai_shim.new_task()
    with pytest.raises(urllib.error.HTTPError) as err:
        _post(running_shim, "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}]})
    assert err.value.code == 500 and openai_shim.CHAT_FAILURES == 1
