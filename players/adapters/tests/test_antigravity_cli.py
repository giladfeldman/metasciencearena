"""AntigravityCliAdapter is retired and can no longer launch `agy` (d-72e459, 2026-12-02).

Google's terms forbid a third-party tool driving the Antigravity CLI login (owner account
suspended 2026-11-12). The adapter class stays importable so the 41 records it produced in
August 2026 can still be read and described; its play path now stops at
`framework.hermetic.spawn_kwargs`, before any subprocess starts. The earlier tests here
exercised the reply parser through `play_task` with a fake `agy`; they were removed with the
route, since no reply can reach that parser any more.
"""
import subprocess
from pathlib import Path

import pytest

from framework.hermetic import ForbiddenCliError
from players.adapters.antigravity_cli import AntigravityCliAdapter


def _adapter(tmp_path: Path, **kwargs) -> AntigravityCliAdapter:
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Return JSON for: {{INPUT_TEXT}}", encoding="utf-8")
    return AntigravityCliAdapter(
        player_id="agy-test",
        player_version="gemini-3.6-flash-low",
        player_type="ai-model",
        confidence_strategy="native",
        deterministic=False,
        prompt_template_path=prompt,
        agy_model="gemini-3.6-flash-low",
        **kwargs,
    )


@pytest.mark.parametrize("binary", ["agy", "agy.exe", "C:/Users/x/AppData/Local/agy/bin/agy.exe"])
def test_antigravity_play_is_refused_before_any_subprocess(monkeypatch, tmp_path, binary):
    launched = []
    monkeypatch.setattr("players.adapters.antigravity_cli.shutil.which", lambda _: binary)
    monkeypatch.setattr("players.adapters.antigravity_cli.subprocess.run",
                        lambda cmd, **kw: launched.append(cmd) or subprocess.CompletedProcess(cmd, 0, "{}", ""))
    with pytest.raises(ForbiddenCliError, match="d-72e459"):
        _adapter(tmp_path).play_task({"input": {"text": "hello"}}, timeout_s=12)
    assert launched == []


def test_antigravity_cli_resolved_tool_version(tmp_path):
    assert _adapter(tmp_path).resolved_tool_version() == "gemini-3.6-flash-low"
