"""Check the v6 pass bars in arena.yaml#pass_bars against runs/v6/ (written 2026-11-07).

Exit 0: every bar met or N/A (printed as N/A, never as met). Exit 1: a bar missed (stop and ask the owner). Exit 2: nothing to check
(no run files) -- never a pass.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ARENA = Path(__file__).resolve().parents[1]
N_TASKS = 36


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _mean(recs: list[dict]) -> float | None:
    vals = [(r.get("score") or {}).get("primary") for r in recs]
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def check(arena: Path = ARENA, v5_successors: dict[str, str] | None = None) -> tuple[list[str], list[str], list[str]]:
    bars = yaml.safe_load((arena / "arena.yaml").read_text(encoding="utf-8"))["pass_bars"]
    max_diff = bars["deterministic_stability"]["max_abs_difference"]
    registry = {e["player_id"]: e for e in yaml.safe_load(
        (arena.parents[1] / "players" / "registry.yaml").read_text(encoding="utf-8"))}
    # Pretests (at most framework.preflight.PRETEST_N tasks, tag "pretest") are not full runs; listed, never judged.
    all_files = sorted((arena / "runs" / "v6").glob("*.jsonl"))
    files = [f for f in all_files if "__pretest" not in f.name]
    pretests = [f.name for f in all_files if "__pretest" in f.name]
    ok, missed, na = [], [], []
    if not files:
        return ok, ["no run files under runs/v6/ - nothing was checked"], na
    for f in files:
        recs = _records(f)
        pid = recs[0]["player_id"] if recs else f.name
        split = recs[0].get("split") if recs else "?"
        tag = f"{f.name}"
        ids = [r["task_id"] for r in recs]
        problems = []
        if len(recs) != N_TASKS or len(set(ids)) != N_TASKS:
            problems.append(f"{len(recs)} records / {len(set(ids))} distinct tasks, expected {N_TASKS}")
        if any(r.get("error") is not None or "error" in (r.get("score") or {}).get("breakdown", {}) for r in recs):
            problems.append("errored record(s)")
        if any((r.get("score") or {}).get("primary") is None for r in recs):
            problems.append("unscored record(s)")
        if any(not r.get("env_sha") for r in recs):
            problems.append("record(s) without env_sha")
        if any(r.get("task_set_version") != "v6" for r in recs):
            problems.append("record(s) not on v6")
        entry = registry.get(pid, {})
        if entry.get("deterministic") and entry.get("player_type") in ("tool", "platform"):
            prev_id = (v5_successors or {}).get(pid) or entry.get("supersedes") or pid
            prev = [p for p in (arena / "runs" / "v5").glob(f"{prev_id}__{split}__*.jsonl")]
            m6 = _mean(recs)
            if not prev:
                na.append(f"{tag}  stability N/A: no v5 {split} run for {prev_id} (pass_bars.deterministic_stability.no_baseline)")
            else:
                m5 = _mean(_records(prev[0]))
                d = m6 - m5
                tag += f"  v6 {m6:.4f} vs v5 {m5:.4f} ({prev_id}) diff {d:+.4f}"
                if abs(d) > max_diff:
                    problems.append(f"deterministic tool moved {d:+.4f} (> {max_diff})")
        if problems:
            missed.append(tag + "  -- " + "; ".join(problems))
        elif not any(x.startswith(tag) for x in na):
            ok.append(tag)
    return ok, missed, na


if __name__ == "__main__":
    ok, missed, na = check()
    for f in sorted((ARENA / "runs" / "v6").glob("*__pretest*.jsonl")):
        print("PRETEST", f.name, "(not a full run; not judged)")
    for line in ok:
        print("MET   ", line)
    for line in na:
        print("N/A   ", line)
    for line in missed:
        print("MISSED", line)
    sys.exit(2 if missed and missed[0].startswith("no run files") else (1 if missed else 0))
