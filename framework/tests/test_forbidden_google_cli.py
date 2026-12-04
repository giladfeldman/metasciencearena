"""No code path may launch Google's consumer CLIs (`agy`, `gemini`) — d-72e459, 2026-12-02.

MECHANISM. Retiring a player is a registry flag (`retired:`, refused by `framework run`), but a
retired flag only stops the one entry point that reads it. Any other launcher (a standalone
pilot script, a revived adapter, a new registry entry, the recorder used directly) could still
drive the forbidden login. The class is "every way a subprocess reaches agy/gemini"; members:

1. the contained-launch seam `hermetic.spawn_kwargs` (all adapters' launches);
2. the recorder `framework.model_call.prepare` (calls the seam);
3. a wrapped launch (`timeout 60 agy ...`) and a Windows path / `.exe` shim;
4. the standalone `scripts/antigravity_pilot.py` (a bare `subprocess.run`, no seam): deleted;
5. any other script that launches either binary with a bare subprocess (static scan below).

Two-sided: a permitted CLI (codex through the recorder) still passes the seam.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from framework import hermetic, model_call

ROOT = Path(__file__).resolve().parents[2]

FORBIDDEN_ARGVS = [
    ["agy", "-p", "x"],
    ["gemini", "-p", "x"],
    ["C:/Users/x/AppData/Local/agy/bin/agy.exe", "-p", "x"],
    ["gemini.cmd", "-p", "x"],
    ["timeout", "60", "agy", "-p", "x"],
]


@pytest.mark.parametrize("argv", FORBIDDEN_ARGVS)
def test_the_launch_seam_refuses_google_clis(argv):
    with pytest.raises(hermetic.ForbiddenCliError, match="d-72e459"):
        hermetic.spawn_kwargs(argv)
    with pytest.raises(hermetic.ForbiddenCliError, match="d-72e459"):
        hermetic.spawn_kwargs(argv, via_recorder=True)


@pytest.mark.parametrize("argv", FORBIDDEN_ARGVS)
def test_the_recorder_refuses_google_clis(argv):
    with pytest.raises(hermetic.ForbiddenCliError):
        model_call.prepare(argv, effort=None, effort_reason="test", purpose="d-72e459 probe")


def test_a_permitted_cli_still_passes_the_seam():
    hardened, kwargs = hermetic.spawn_kwargs(["codex", "exec", "-m", "gpt-x"], via_recorder=True)
    assert hermetic.effective_binary(hardened) == "codex"
    assert "env" in kwargs


def test_the_standalone_pilot_script_is_gone():
    assert not (ROOT / "scripts" / "antigravity_pilot.py").exists()


_LAUNCH = re.compile(r"""(?:subprocess\.\w+|Popen|run)\(\s*\[\s*["'](?:agy|gemini)(?:\.exe|\.cmd)?["']""")


def test_no_script_launches_a_google_cli_around_the_seam():
    """Member 5: a bare `subprocess.run(["agy", ...])` anywhere outside the seam."""
    hits = []
    for base in ("scripts", "framework", "players", "arenas"):
        for path in (ROOT / base).rglob("*.py"):
            if "_archive" in path.parts or path.name.startswith("test_"):
                continue
            if _LAUNCH.search(path.read_text(encoding="utf-8", errors="replace")):
                hits.append(str(path.relative_to(ROOT)))
    assert hits == []


def test_the_scan_pattern_catches_a_bare_launch():
    # Control for the scan above: a zero must be a real zero.
    assert _LAUNCH.search('subprocess.run(["agy", "-p", prompt])')
    assert _LAUNCH.search("subprocess.Popen(['gemini.exe', '-p'])")
