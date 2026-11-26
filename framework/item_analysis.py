"""Item analysis of stored answers: which answer-key items do most players dispute?

The psychometric check for a miskeyed item, run over answers we already have (no
model calls). For every scored unit (a statistic, a reference, a dimension...) it
counts how many players' stored answers agree with the key. An item most players
dispute is either genuinely hard or wrongly keyed, and only a person can tell which,
so each one needs a recorded disposition in `arenas/<id>/item_review.yaml`:

    task_set: v1
    items:
      "<task_id>::<unit_id>": {verdict: key_correct | miskeyed, by: <who>, date: <iso>, note: <why>}
      "<task_id>::<unit_id>": {verdict: under_review, debt: d-xxxxxx, by: <who>, date: <iso>, note: <why>}

`under_review` (2026-11-08) is a declared state, not a check: the item is disputed, nobody has
ruled on the key yet, and the open debt item that will rule is named. It is printed as UNDER
REVIEW, never as checked, and framework/tests/test_item_analysis.py requires its debt to be open.

Before 2026-11-07 nothing looked at answers this way. Per-run checks asked whether a
model ran properly, never whether the key was right, so a key that most strong
models disputed read as "a hard item" across hundreds of runs (d-666590).

A probe opts in by declaring, in `arenas/<id>/validity_probe.py`:
    units(output) -> {unit_id: label}       labels from a player's answer
    gold_units(gold) -> {unit_id: label}    labels from the key
Labels are compared with ==, so make them the judgement the prompt asks for
(e.g. the flagged boolean), not free text.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import yaml

from framework import validity
from framework.paths import arenas_root

MIN_ANSWERS = 5
DISPUTE_BELOW = 0.5   # agreement with the key below this = disputed


def stored_outputs(arena_id: str, task_set: str) -> dict[str, dict[str, dict]]:
    """{task_id: {player_id: output}} from current revealed run files (archives excluded)."""
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for f in sorted((arenas_root() / arena_id / "runs" / task_set).glob("*__revealed__*.jsonl")):
        if "__pretest" in f.name or ".retry-r" in f.name or f.name.endswith("__rescored.jsonl"):
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("split") != "revealed" or not isinstance(rec.get("output"), dict):
                continue
            out[rec["task_id"]][rec["player_id"]] = rec["output"]
    return out


def analyse(arena_id: str) -> dict:
    fx = validity.load(arena_id)
    probe = fx.probe
    answers = stored_outputs(arena_id, fx.task_set)
    items = []
    unreadable = 0
    for env in fx.envs:
        tid = env["task_id"]
        key = probe.gold_units(fx.gold[tid])
        votes: dict[str, list[bool]] = defaultdict(list)
        missing: dict[str, int] = defaultdict(int)
        for output in answers.get(tid, {}).values():
            try:
                got = probe.units(output)
            except Exception:  # unreadable: counted, never silently dropped (consult 2026-11-08, Sol)
                unreadable += 1
                continue
            for uid, label in key.items():
                if uid in got:
                    votes[uid].append(got[uid] == label)
                else:
                    missing[uid] += 1
        for uid in key:
            v = votes.get(uid, [])
            n_all = len(v) + missing.get(uid, 0)
            items.append({"item": f"{tid}::{uid}", "n": len(v), "missing": missing.get(uid, 0),
                          "agree": (sum(v) / len(v)) if v else float("nan"), "key": key[uid],
                          "coverage": (len(v) / n_all) if n_all else float("nan")})
    disputed = [i for i in items if i["n"] >= MIN_ANSWERS and i["agree"] < DISPUTE_BELOW]
    # An item most answering players skipped is as suspect as one they dispute.
    low_coverage = [i for i in items if (i["n"] + i["missing"]) >= MIN_ANSWERS and i["coverage"] < DISPUTE_BELOW]
    review_path = _review_path(arena_id)
    reviewed: dict = {}
    invalid: list[str] = []
    if review_path.exists():
        doc = yaml.safe_load(review_path.read_text(encoding="utf-8")) or {}
        if doc.get("task_set") == fx.task_set:
            for k, v in (doc.get("items") or {}).items():
                if valid_disposition(v):
                    reviewed[k] = v
                else:
                    invalid.append(k)
    flagged = disputed + [i for i in low_coverage if i not in disputed]
    return {"arena": arena_id, "task_set": fx.task_set, "players": len({p for t in answers.values() for p in t}),
            "items_with_answers": sum(1 for i in items if i["n"]), "unreadable_outputs": unreadable,
            "disputed": sorted(disputed, key=lambda i: i["agree"]),
            "low_coverage": low_coverage,
            "unreviewed": [i for i in flagged if i["item"] not in reviewed],
            "invalid_dispositions": sorted(invalid),
            "miskeyed": sorted(k for k, v in reviewed.items()
                               if v["verdict"] == "miskeyed" and not _fixed_in_later_set(arena_id, fx.task_set, v)),
            "miskeyed_fixed": {k: v["fixed_in"] for k, v in sorted(reviewed.items())
                               if v["verdict"] == "miskeyed" and _fixed_in_later_set(arena_id, fx.task_set, v)},
            "under_review": {k: v["debt"] for k, v in sorted(reviewed.items()) if v["verdict"] == "under_review"}}


def _fixed_in_later_set(arena_id: str, task_set: str, v: dict) -> bool:
    """A miskeyed item stops failing the gate once its key is fixed in a NEW task set: the
    disposition names it (`fixed_in: vN`) and arena.yaml lists vN as a later version. The
    published task set keeps the wrong key (never edited), so the item is still reported."""
    target = str(v.get("fixed_in", ""))
    if not re.fullmatch(r"v\d+", target) or not re.fullmatch(r"v\d+", str(task_set)):
        return False
    if int(target[1:]) <= int(str(task_set)[1:]):
        return False
    manifest = yaml.safe_load((arenas_root() / arena_id / "arena.yaml").read_text(encoding="utf-8")) or {}
    # A minted set, not a name: listed WITH its recorded generator fingerprint (consult
    # 2026-11-12 #8). The published task set still carries the wrong key; the gate reports it.
    return any(str(x.get("version")) == target and str(x.get("generator_fingerprint", "")).startswith("sha256:")
               for x in manifest.get("task_set_versions") or [])


def _review_path(arena_id: str) -> Path:
    return arenas_root() / arena_id / "item_review.yaml"


VERDICTS = ("key_correct", "miskeyed", "under_review")
_DEBT_ID = re.compile(r"^d-[0-9a-f]{6}$")


def valid_disposition(v) -> bool:
    """A disposition counts only with a verdict, a reviewer, a date and the evidence for it;
    `under_review` also names the open debt item that will rule on the key."""
    if not (isinstance(v, dict) and v.get("verdict") in VERDICTS
            and all(isinstance(v.get(f), str) and v.get(f).strip() for f in ("by", "date", "note"))):
        return False
    return v["verdict"] != "under_review" or bool(_DEBT_ID.match(str(v.get("debt", ""))))


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("arenas", nargs="*")
    args = ap.parse_args(argv)
    targets = args.arenas or [a for a in validity.probe_arenas()
                              if hasattr(validity._load_probe(arenas_root() / a), "units")]
    worst = 0
    for a in targets:
        r = analyse(a)
        print(f"{a} {r['task_set']}: {r['players']} players, {r['items_with_answers']} items with answers, "
              f"{len(r['disputed'])} disputed (<{DISPUTE_BELOW:.0%} agree, n>={MIN_ANSWERS}), "
              f"{len(r['unreviewed'])} without a disposition, {len(r['under_review'])} under review, "
              f"{len(r['miskeyed'])} recorded miskeyed"
              + (f" (+{len(r['miskeyed_fixed'])} miskeyed, fixed in a later task set)" if r["miskeyed_fixed"] else ""))
        for i in r["disputed"][:40]:
            mark = "! " if i in r["unreviewed"] else "  "
            state = f"  UNDER REVIEW {r['under_review'][i['item']]}" if i["item"] in r["under_review"] else ""
            print(f"  {mark}{i['item']}  agree {i['agree']:.0%} of {i['n']}  key={i['key']}{state}")
        if r["low_coverage"]:
            print(f"  {len(r['low_coverage'])} item(s) most answering players skipped")
        if r["invalid_dispositions"] or r["unreadable_outputs"]:
            print(f"  invalid dispositions: {r['invalid_dispositions'][:10]}  unreadable outputs: {r['unreadable_outputs']}")
        if r["unreviewed"] or r["miskeyed"] or r["invalid_dispositions"]:
            worst = 1
    return worst


if __name__ == "__main__":
    raise SystemExit(main())
