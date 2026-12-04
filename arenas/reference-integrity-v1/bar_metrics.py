"""Player metrics for the v2 pass bars (framework/pass_bars.py, d-76daed, 2026-11-12).

Each function takes (record, env, gold) for one attempt and returns (k, n) - successes and
opportunities - or None when the attempt has no opportunity for this metric. An errored
attempt earns no success and stays in the denominator. The framework pools k and n over
the run file.

Controls are identified by DOI against the arena's own catalogs, never by the reference id
(v2 ids are opaque): a clean look-alike from catalogs/clean_controls_v2.yaml or _v3.yaml, or the known
replication listed beside its original (catalogs/references_v2.yaml / _v3.yaml#known_replication).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

_HERE = Path(__file__).resolve().parent
#: Task sets whose catalogs define the controls. v3 (2026-11-28) adds four clean look-alike
#: venues to v2's; a v2 task never lists them, so the union leaves v2's counts unchanged.
_CONTROL_CATALOG_VERSIONS = ("v2", "v3")


def _errored(record: dict) -> bool:
    score = record.get("score")
    return score is None or bool((score.get("breakdown") or {}).get("error"))


@lru_cache(maxsize=1)
def _control_dois() -> frozenset[str]:
    dois: set[str] = set()
    for v in _CONTROL_CATALOG_VERSIONS:
        looks = yaml.safe_load((_HERE / "catalogs" / f"clean_controls_{v}.yaml").read_text(encoding="utf-8"))
        refs = yaml.safe_load((_HERE / "catalogs" / f"references_{v}.yaml").read_text(encoding="utf-8"))
        dois |= {e["doi"].lower() for pool in looks.values() for e in pool if e.get("doi")}
        dois |= {e["known_replication"]["doi"].lower() for e in refs
                 if isinstance(e.get("known_replication"), dict) and e["known_replication"].get("doi")}
    return frozenset(dois)


def _flags(record: dict) -> dict[str, dict]:
    if _errored(record):
        return {}
    return {r.get("reference_id"): r for r in (record.get("output") or {}).get("records") or []
            if isinstance(r, dict) and r.get("flagged")}


def control_left_unflagged(record, env, gold):
    """Clean controls (look-alikes and listed replications) the player did NOT flag."""
    if env is None or gold is None:
        return None
    clean = {g["reference_id"] for g in gold["references"] if not g["flagged"]}
    ids = [r["reference_id"] for r in env["input"]["references"]
           if r["reference_id"] in clean and str(r.get("doi") or "").lower() in _control_dois()]
    if not ids:
        return None
    flagged = _flags(record)
    ok = 0 if _errored(record) else sum(1 for i in ids if i not in flagged)
    return ok, len(ids)


def _uncited(gold) -> list[str]:
    return [g["reference_id"] for g in (gold or {}).get("references", []) if g.get("missing_replication")]


def replication_uncited_detected(record, env, gold):
    """Originals listed without their known replication that the player flagged (any kind)."""
    ids = _uncited(gold)
    if not ids:
        return None
    flagged = _flags(record)
    return sum(1 for i in ids if i in flagged), len(ids)


def replication_uncited_typed(record, env, gold):
    """...and flagged with the right kind, replication_uncited."""
    ids = _uncited(gold)
    if not ids:
        return None
    flagged = _flags(record)
    return sum(1 for i in ids if flagged.get(i, {}).get("issue_kind") == "replication_uncited"), len(ids)


def issue_task_detection_f1(record, env, gold):
    """Detection F1 on a task that holds at least one injected issue (T3-T6)."""
    if not gold or not any(g["flagged"] for g in gold["references"]):
        return None
    if _errored(record):
        return 0.0, 1
    f1 = ((record.get("score") or {}).get("breakdown") or {}).get("detection_f1")
    return (float(f1) if f1 is not None else 0.0), 1
