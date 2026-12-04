"""A multi-line argument through a Windows .cmd/.bat launcher is cut at the first line break
(d-727394 part (a), 2026-12-02).

MECHANISM. cmd.exe ends a batch command line at a line break, so a prompt passed as an
argument to a ``.cmd`` shim (npm installs every Node CLI as one) arrives as its first line, and
the CLI exits 0 having answered a different question. Members:

1. the mechanism itself, reproduced with a fake shim (control: the same argv to a real
   executable arrives whole);
2. the launch seam ``hermetic.spawn_kwargs`` (registry command lines);
3. the generic CLI adapter's prompt-on-argv fallback (``SubprocessCliAdapter``);
4. every hermetic profile whose CLI takes no stdin prompt must route the prompt through a file;
5. no registry ``cli_command`` carries a multi-line argument.
Part (b) of d-727394, conversation carry-over between invocations, needs a live nonce probe per
CLI and stays open.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from framework import hermetic

ROOT = Path(__file__).resolve().parents[2]
WIN = os.name == "nt"


def _shim(tmp_path: Path) -> Path:
    echo = tmp_path / "echo.py"
    echo.write_text("import sys; print(repr(sys.argv[1:]))", encoding="utf-8")
    shim = tmp_path / "fakecli.cmd"
    shim.write_text(f'@echo off\r\n"{sys.executable}" "%~dp0echo.py" %*\r\n', encoding="utf-8")
    return shim


@pytest.mark.skipif(not WIN, reason="batch launchers are a Windows mechanism")
def test_the_mechanism_a_batch_shim_cuts_the_argument(tmp_path):
    shim = _shim(tmp_path)
    cut = subprocess.run([str(shim), "-p", "line one\nline two"], capture_output=True, text=True)
    assert cut.returncode == 0 and "line two" not in cut.stdout and "line one" in cut.stdout
    whole = subprocess.run([sys.executable, str(tmp_path / "echo.py"), "-p", "line one\nline two"],
                           capture_output=True, text=True)
    assert "line two" in whole.stdout


@pytest.mark.parametrize("argv, refused", [
    (["C:/x/fakecli.cmd", "-p", "a\nb"], True),
    (["C:/x/fakecli.BAT", "-p", "a\r\nb"], True),
    (["C:/x/fakecli.cmd", "-p", "one line"], False),
    (["C:/x/fakecli.exe", "-p", "a\nb"], False),
])
def test_the_guard(argv, refused):
    if refused:
        with pytest.raises(hermetic.UnhardenedCliError, match="d-727394"):
            hermetic.refuse_multiline_argv_through_shim(argv)
    else:
        hermetic.refuse_multiline_argv_through_shim(argv)


def test_the_launch_seam_applies_the_guard():
    with pytest.raises(hermetic.UnhardenedCliError, match="d-727394"):
        hermetic.spawn_kwargs(["C:/x/opencode.cmd", "run", "a\nb"])


def test_the_generic_cli_adapter_applies_the_guard():
    src = (ROOT / "framework" / "player_adapter.py").read_text(encoding="utf-8")
    i = src.index("argv.append(prompt)")
    j = src.index("subprocess.run(", i)
    assert "refuse_multiline_argv_through_shim(argv)" in src[i:j]


def test_every_cli_without_a_stdin_prompt_reads_it_from_a_file():
    bad = sorted(name for name, prof in hermetic.HERMETIC_PROFILES.items()
                 if not prof.stdin_prompt and not prof.prompt_via_file
                 and name not in hermetic.FORBIDDEN_CLI_BINARIES)
    assert bad == []


def test_no_registry_command_line_has_a_multi_line_argument():
    hits = []
    for p in sorted((ROOT / "players").glob("*registry*.yaml")):
        d = yaml.safe_load(p.read_text(encoding="utf-8"))
        for e in (d["players"] if isinstance(d, dict) else d) or []:
            cmd = e.get("cli_command") if isinstance(e, dict) else None
            if isinstance(cmd, list) and any("\n" in str(a) or "\r" in str(a) for a in cmd):
                hits.append(e["player_id"])
    assert hits == []
