"""Every published record's served model is the model its player asked for (d-2ee7b7).

MECHANISM. The runner stored ``response_meta.model_mismatch`` on every record, but (a) it
compared the served name with ``player_version`` verbatim, so all Claude CLI records were
flagged (false alarms), and (b) no publishing step read it, so a real discrepancy (NVIDIA NIM
serving Nemotron without "-vl" for a "-vl" player) reached the board unnoticed. Members of the
class, each tested here:

1. the comparison rule itself (path prefix, CLI --model, -latest alias, a real swap);
2. the runner's stored flag (uses the shared rule; integration via ``_response_meta``);
3. the code-paper-consistency evaluator (delegates to the shared rule; its own tests);
4. the published records the site build reads (top-level ``arenas/*/runs/<v>/*.jsonl``):
   this test is the gate, recomputing with the shared rule rather than trusting the stored
   flag. Known discrepancies are named with a debt id and expiry, never silent.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest
import yaml

from framework.publish import IN_PUBLIC_MIRROR
from framework.served_model import requested_model, served_model_problem

ROOT = Path(__file__).resolve().parents[2]

#: player_id -> (debt id, expiry). A named, expiring exemption; an unused one is reported.
KNOWN_SERVED_MISMATCHES: dict[str, tuple[str, str]] = {
    "ccf-nim-nemotron-3-5-super-120b": ("d-ae07e0", "2027-01-31"),
    "idv1-nim-nemotron-3-5-super-vl": ("d-ae07e0", "2027-01-31"),
}


@pytest.mark.parametrize("entry, served, ok", [
    ({"player_version": "claude-cli/claude-haiku-5-5"}, "claude-haiku-5-5", True),
    ({"player_version": "x", "cli_command": ["claude", "--print", "--model", "claude-opus-5-5"]},
     "claude-opus-5-5", True),
    ({"openai_model": "nvidia/nemotron-3.5-super-vl-120b-a12b"},
     "private/nvidia/nemotron-3.5-super-120b-a12b", False),
    ({"gemini_model": "gemini-flash-lite-latest"}, "gemini-3.5-flash-lite", True),
    ({"gemini_model": "gemini-flash-latest"}, "gemini-3-flash-lite", False),
    ({"player_version": "claude-cli/claude-haiku-5-5"}, "claude-sonnet-5-5", False),
    ({"anthropic_model": "claude-opus-5-5"}, None, True),
])
def test_the_rule(entry, served, ok):
    assert (served_model_problem(entry, served) is None) is ok


def test_cli_model_wins_over_player_version():
    e = {"player_version": "claude-cli/claude-haiku-5-5", "cli_command": "claude -m claude-x-1"}
    assert requested_model(e) == "claude-x-1"


def test_the_runner_flag_uses_the_shared_rule():
    from framework import runner

    class A:
        def last_response_meta(self):
            return {"served_model": "claude-haiku-5-5"}

    entry = {"player_version": "claude-cli/claude-haiku-5-5"}
    assert runner._build_response_meta(A(), entry, "public")["model_mismatch"] is False
    entry = {"player_version": "claude-cli/claude-opus-5-5"}
    assert runner._build_response_meta(A(), entry, "public")["model_mismatch"] is True


def _registry() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in sorted((ROOT / "players").glob("*registry*.yaml")):
        d = yaml.safe_load(p.read_text(encoding="utf-8"))
        for e in (d["players"] if isinstance(d, dict) else d) or []:
            if isinstance(e, dict) and "player_id" in e:
                out.setdefault(e["player_id"], e)
    return out


@pytest.mark.skipif(IN_PUBLIC_MIRROR and not any(ROOT.glob("arenas/*/runs/*/*.jsonl")),
                    reason="arenas/*/runs/ (stored run records) is not in the public mirror -- NOT verified here")
def test_published_records_were_served_the_requested_model():
    reg = _registry()
    today = dt.date.today()
    problems: dict[str, tuple[int, str]] = {}
    seen = 0
    for f in sorted(ROOT.glob("arenas/*/runs/*/*.jsonl")):
        with f.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if '"served_model"' not in line:
                    continue
                r = json.loads(line)
                served = (r.get("response_meta") or {}).get("served_model")
                if not served:
                    continue
                seen += 1
                pid = r.get("player_id")
                entry = reg.get(pid)
                why = "player not in the registry" if entry is None else served_model_problem(entry, served)
                if why:
                    n, _ = problems.get(pid, (0, why))
                    problems[pid] = (n + 1, why)
    assert seen > 1000, f"only {seen} records name a served model: the scan is broken, not clean"
    live = {pid for pid, (debt, until) in KNOWN_SERVED_MISMATCHES.items() if today <= dt.date.fromisoformat(until)}
    unexplained = {pid: v for pid, v in problems.items() if pid not in live}
    unused = sorted(live - set(problems))
    assert not unexplained, f"published records served a different model: {unexplained}"
    assert not unused, f"KNOWN_SERVED_MISMATCHES entries no longer needed, remove them: {unused}"
