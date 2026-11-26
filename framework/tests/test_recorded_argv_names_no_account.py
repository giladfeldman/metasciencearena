"""The recorded CLI argv names the binary, never the operator's home path (d-ff8edb).

``shutil.which("claude")`` returns ``C:/Users/<account>/.local/bin/claude.EXE``; the launch
block and the call_config built from it are published, so the OS account name reached the
public site (run_env/call_configs/ea0e159d*.json carried it).
"""
from __future__ import annotations

from pathlib import Path

from framework.model_call import portable_argv
from framework.run_env import build_cli_call_config

SEP = chr(92)  # a backslash, spelled so no editor or heredoc can collapse it


def test_the_binary_is_recorded_by_name_and_home_paths_by_tilde():
    home = str(Path.home())
    argv = [SEP.join([home, ".local", "bin", "claude.EXE"]), "--print", "--model", "claude-haiku-5-5",
            "--add-dir", SEP.join([home, "projects", "x"]), SEP.join(["C:", "Program Files", "tool", "y"])]
    out = portable_argv(argv)
    assert out[0] == "claude.EXE"
    assert out[5] == "~/projects/x"
    assert out[6] == argv[6], "a path outside home names nobody and is kept"
    assert Path.home().name not in " ".join(map(str, out))


def test_CONTROL_a_bare_argv_is_unchanged():
    argv = ["claude", "--print", "--model", "m", 3]
    assert portable_argv(argv) == argv


def test_the_published_call_config_carries_no_home_path():
    home = str(Path.home()).replace(SEP, "/")
    launch = {"argv": [home + "/.local/bin/claude.EXE", "--print", "--model", "m"],
              "binary": "claude", "model_requested": "m"}
    cfg = build_cli_call_config(entry={"adapter_class": "SubprocessCliAdapter"}, launch=launch,
                                prompt_template_sha256=None, timeout_s=60)
    assert cfg["other_body_keys"]["cli_argv"][0] == "claude.EXE"
    assert home.lower() not in str(cfg).replace(SEP * 2, "/").replace(SEP, "/").lower()


def test_a_home_path_inside_a_flag_or_json_argument_is_also_tilded():
    """sciencearena-review 2026-11-08, finding 1: only a whole-argument path was rewritten, so
    ``--settings=<home>/x.json`` and a JSON ``--mcp-config`` kept the account name."""
    home = str(Path.home())
    fwd = home.replace(SEP, "/")
    json_home = home.replace(SEP, SEP * 2)  # how json.dumps spells a Windows path
    argv = ["claude", "--settings=" + fwd + "/x.json", "--mcp-config",
            '{"a": "' + json_home + SEP * 2 + 'y"}', "--add-dir=" + home.upper() + SEP + "z"]
    out = portable_argv(argv)
    assert out[1] == "--settings=~/x.json"
    assert out[3] == '{"a": "~' + SEP * 2 + 'y"}'
    assert out[4] == "--add-dir=~" + SEP + "z"
    assert Path.home().name.lower() not in " ".join(out).lower()


def test_CONTROL_a_home_name_that_is_only_a_prefix_of_another_folder_is_kept():
    home = str(Path.home()).replace(SEP, "/")
    arg = "--x=" + home + "extra/y"  # "<home>extra" is another folder, not the home
    assert portable_argv(["claude", arg])[1] == arg
