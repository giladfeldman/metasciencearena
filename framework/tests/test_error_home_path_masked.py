"""A stored error never carries the home directory (d-fdd3cc).

WHY. `subprocess.TimeoutExpired` quotes the command, and `shutil.which` resolves
`claude` to `C:/Users/<account>/.local/bin/claude.EXE`; the runner stored
`f"{type(exc).__name__}: {exc}"` verbatim in score.breakdown.error, which is published.
`portable_argv` (d-ff8edb) masked the recorded argv only.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from framework import model_call
from framework.player_adapter import StubFailAdapter
from framework.runner import run_tournament
from framework.storage import read_records


def test_mask_home_paths_every_separator_form(monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: Path("C:/Users/someone")))
    exc = subprocess.TimeoutExpired([r"C:\Users\someone\.local\bin\claude.EXE", "-p"], 120)
    masked = model_call.mask_home_paths(f"{type(exc).__name__}: {exc}")
    assert "someone" not in masked and "~" in masked
    assert model_call.mask_home_paths("x C:/Users/someone/bin/c.exe exited 1:") == "x ~/bin/c.exe exited 1:"
    assert model_call.mask_home_paths("C:/Users/someoneelse/x") == "C:/Users/someoneelse/x"


def test_runner_stores_a_timeout_without_the_home_path(tmp_path, monkeypatch,
                                                       fake_split_arena_dir, fake_registry_path):
    # The revealed split is public: its errors are stored in full, not reduced to the type.
    home = str(Path.home())

    def play(self, envelope, *, timeout_s):
        raise subprocess.TimeoutExpired([str(Path(home) / ".local" / "bin" / "claude.EXE"), "-p"], 120)

    monkeypatch.setattr(StubFailAdapter, "play_task", play)
    out = tmp_path / "runs.jsonl"
    run_tournament(arena_dir=fake_split_arena_dir, task_set_version="v1",
                   registry_path=fake_registry_path, player_ids=["stub-fail"],
                   output_path=out, trials=1, split="revealed")
    errors = [r["score"]["breakdown"]["error"] for r in read_records(out)]
    assert errors and all(e.startswith("TimeoutExpired: Command") for e in errors)
    leaked = [e for e in errors
              if home.lower() in e.lower() or home.replace("\\", "\\\\").lower() in e.lower()]
    assert not leaked, leaked
