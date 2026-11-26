"""`framework run` with many players names a file Windows can open (d-bd5012).

The run file name joined every player id with "_"; seven players exceeded MAX_PATH and the
run died with OSError 22 before any call (2026-11-07, tmp/msa_api.log).
"""
from __future__ import annotations

import pytest

from framework import cli


class _Stop(Exception):
    pass


def test_seven_long_player_ids_give_a_short_deterministic_run_file(monkeypatch):
    players = [f"some-long-player-id-number-{i}-with-effort-and-provider-suffix" for i in range(7)]
    seen = []

    def fake_run(**kw):
        seen.append(kw["output_path"])
        raise _Stop

    monkeypatch.setattr(cli, "run_tournament", fake_run)
    args = cli.build_parser().parse_args(
        ["run", "--arena", "grim-consistency-v1", "--task-set", "v1", "--split", "revealed",
         "--tag", "t", "--players", *players])
    with pytest.raises(_Stop):
        args.func(args)
    out = seen[0]
    assert len(out.name) <= cli.RUN_FILE_STEM_MAX + len("__revealed__t.jsonl")
    assert out.name.endswith("__revealed__t.jsonl")
    assert out.name.startswith(players[0])
    # deterministic: the same players land in the same file
    assert cli.run_file_stem(players) == cli.run_file_stem(list(players))
    assert cli.run_file_stem(players) != cli.run_file_stem(players[:6])


def test_one_player_keeps_its_plain_file_name():
    assert cli.run_file_stem(["claude-opus-5-5-cli"]) == "claude-opus-5-5-cli"
    assert cli.run_file_stem(["a", "b"]) == "a_b"
