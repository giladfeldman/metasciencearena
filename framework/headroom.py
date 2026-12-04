"""Headroom report: one row per arena x task-set version, computed from stored run records.

    python -m framework.headroom [--arena ID ...] [--json] [--markdown] [--probes]
                                 [--published DIR] [--snapshot FILE] [--current-only] [--arenas-dir DIR]

WHY (PLAN 2026-11 section 1, gates G1 / G4 / G7; stream 0-2). The owner decides at the end of the
evidence sprint which arenas are separators to repair and scale, which are labelled basic-competence
checks, and which wait. That decision needs one table whose every number the code computed from the
stored run records, never typed. This module is that table. It is read-only: it writes nothing but
what the caller asks for on stdout or to --write.

WHAT COUNTS AS A BOARD. The ranked cohort and the common task set are the site's own rule
(`leaderboard-app/scripts/lib/fairness-gates.mjs::computeBuckets`, mirrored here), applied to the
records in `arenas/<id>/runs/<version>/*.jsonl` (top level only: `_archive/` and `*__rescored.jsonl`
are what the site skips) after the unscoreable-answer policy (`framework.report`). A player is ranked
if it co-ran the common task set and scored on it. Headline means are over the PAIRED tasks: the
common tasks every ranked player actually scored, which is what the published ranking uses.

WHAT THE COLUMNS ARE NOT.
  * "families" counts independent sources. Where the task set declares a source map
    (`task_sets/<v>/source_map.json`, `framework.source_map`; debt d-d500e8) it is read, the row says
    `families_basis: "source-map"`, and a map that does not fit the task set stops the report. Where
    none is declared it is an INFERENCE from task ids (`families_basis: "id-heuristic"`): the only
    structure the ids reveal is the PDF twin (`pu1-iso-B01` / `pu1-twin-B01` share one paper); every
    other task id counts as its own family. Either way "families" is an upper bound on the independent
    sources: a generator that draws many tasks from one template still counts each draw, and a map's
    `caveat` names the dependence its sources do not capture.
  * "power" is the power of a paired two-sided t test over source families to separate the top two
    AI models IF their true gap were `--delta` (default .05), using the observed spread of the
    per-family differences. It is not "observed power", which is a function of the p value and says
    nothing new. "MDD80" is the gap that test would detect 80% of the time. The top two are picked
    on the same data the interval and power use, so the interval, the power and MDD80 are at
    alpha / m over the m pairs of AI models (Bonferroni over every pair, so valid for the pair
    selected; consult S1). The plug-in spread is still the selected pair's own.
  * the label is a mechanical rule (`propose_label`) over AI models only, a PROVISIONAL proposal for
    the owner, not a verdict: "separator" means headroom under the ceiling on enough sources AND the
    top two AI models separated or the power to separate a `--delta` gap (consult S3); without
    either it reads "no separation shown". A field that is uniformly weak with a tight spread can
    still read "separator" (debt d-17d4c4: no floor rule).

Held-out records contribute only counts and stored aggregate scores; nothing per held-out task is
printed or put in the JSON.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import yaml

from framework.leaderboard import _derive_common
from framework.report import apply_unscoreable_policy
from framework import source_map as source_maps
from framework.source_map import SourceMap

REPO = Path(__file__).resolve().parents[1]

#: A player scoring at or above this is at the ceiling (the snapshot's ">= .95").
CEILING = 0.95
#: A field is saturated when its median player is at the ceiling, or this many players are: a long tail of
#: weak local models drags the median down while the frontier models still sit at 1.00 (chosen after seeing
#: the data: it separates PLAN section 2's ten saturated arenas, 5 or more at the ceiling, from the rest, 3 or fewer).
SATURATED_AT_CEILING = 5
#: Families below this cannot carry a separator claim (PLAN gate G4: pilot with 25-40 families).
MIN_FAMILIES = 25
#: The gap `power_to_separate` is evaluated at, unless the caller says otherwise.
DEFAULT_DELTA = 0.05
#: A "separator" needs the top two AI models separated, or this power at DEFAULT_DELTA (consult S3).
SEPARATOR_POWER = 0.8
FLOOR_CARD_DIR = REPO / "docs" / "design" / "2026-11-strategic-plan"

LABELS = ("separator", "no separation shown", "basic-competence check", "too few sources", "unscored")

# recipe ids may end in a letter (R05a): `[A-Za-z]\d+` alone counted those twin pairs twice
_TWIN = re.compile(r"^(?P<stem>.+?)-(?:iso|twin)-(?P<key>[A-Za-z]\d+[a-z]?)$")


# --------------------------------------------------------------------------- source families

def source_family(task_id: str, source_map: SourceMap | None = None, *, public: bool = True) -> str:
    """The independent source a task belongs to.

    With a declared `source_map`, its source (a public task it does not declare raises; a held-out
    task follows the map's held-out rule). Without one, as far as the id reveals it: a PDF twin pair
    (`pu1-iso-B01`, `pu1-twin-B01`) is one paper in two renderings, so both ids map to `pu1-B01`; any
    other id is its own family. See the module docstring: an upper bound either way.
    """
    if source_map is not None:
        return source_map.source_of(task_id, public=public)
    m = _TWIN.match(task_id)
    return f"{m.group('stem')}-{m.group('key')}" if m else task_id


def family_count(task_ids, *, source_map: SourceMap | None = None, public=None) -> int:
    """Independent source families among these tasks (rows are not sources).

    `public`: the ids that are public tasks (default: all of them). Only used with a source map,
    where an undeclared public task is refused and an unlisted held-out task is its own source.
    """
    ids = list(task_ids)
    pub = set(ids) if public is None else set(public)
    return len({source_family(t, source_map, public=t in pub) for t in ids})


# --------------------------------------------------------------------------- paired gap and power

def _t_crit(df: int, level: float = 0.975) -> float:
    from scipy import stats
    return float(stats.t.ppf(level, df))


def paired_gap(a: dict[str, float], b: dict[str, float], *, by_family: bool = True,
               source_map: SourceMap | None = None, public=None, alpha: float = 0.05) -> dict:
    """Mean paired difference a - b with a (1 - alpha) t interval, over source families (or tasks).

    Tasks both players have; tasks of one family are averaged first, so a twin pair is ONE
    observation, not two. With fewer than two units there is no interval (lo = hi = None); with no
    variation the interval is the point and `degenerate` is True: the players are identical on every
    unit, and a zero-width interval would otherwise read as certainty.
    """
    shared = sorted(set(a) & set(b))
    groups: dict[str, list[float]] = defaultdict(list)
    for t in shared:
        unit = source_family(t, source_map, public=public is None or t in public) if by_family else t
        groups[unit].append(a[t] - b[t])
    units = [sum(v) / len(v) for v in groups.values()]
    n = len(units)
    out = {"n_units": n, "n_tasks": len(shared), "mean_diff": None, "lo": None, "hi": None,
           "sd": None, "degenerate": False}
    if n == 0:
        return out
    mean = sum(units) / n
    out["mean_diff"] = mean
    if n < 2:
        return out
    sd = statistics.stdev(units)
    out["sd"] = sd
    out["alpha"] = alpha
    if sd == 0:
        out["lo"] = out["hi"] = mean
        out["degenerate"] = True
        if mean != 0:
            # every unit differs by the same nonzero amount: the exact two-sided sign test
            # (consult 2026-11-28 S7: a constant gap read as "not separated")
            out["sign_p"] = min(1.0, 2 * 0.5 ** n)
        return out
    half = _t_crit(n - 1, 1 - alpha / 2) * sd / math.sqrt(n)
    out["lo"], out["hi"] = mean - half, mean + half
    return out


def power_to_separate(*, sd: float | None, n: int, delta: float, alpha: float = 0.05) -> float | None:
    """Power of a two-sided paired t test (n units, spread sd of the differences) at true gap delta."""
    if sd is None or sd <= 0 or n < 2:
        return None
    from scipy import integrate, stats
    df = n - 1
    nc = abs(delta) * math.sqrt(n) / sd
    crit = float(stats.t.ppf(1 - alpha / 2, df))
    # P(|T| > crit) for T = (Z + nc) / s, s = sqrt(chi2_df / df), integrated over s directly:
    # scipy's noncentral-t routines return NaN for large noncentrality (nc > ~20, i.e. a gap that
    # is many standard errors wide), which is exactly the case of a clearly separated pair.
    def integrand(v: float) -> float:
        s = math.sqrt(v / df)
        return float(stats.chi2.pdf(v, df) * (stats.norm.cdf(nc - crit * s) + stats.norm.cdf(-nc - crit * s)))
    lo, hi = float(stats.chi2.ppf(1e-12, df)), float(stats.chi2.ppf(1 - 1e-12, df))
    val, _ = integrate.quad(integrand, lo, hi, limit=200, epsabs=1e-12, epsrel=1e-10)
    return float(min(1.0, max(0.0, val)))


def minimum_detectable_difference(*, sd: float | None, n: int, power: float = 0.8,
                                  alpha: float = 0.05) -> float | None:
    """The true gap a paired t test over n units detects with the stated power."""
    if sd is None or sd <= 0 or n < 2:
        return None
    from scipy.optimize import brentq
    f = lambda d: power_to_separate(sd=sd, n=n, delta=d, alpha=alpha) - power  # noqa: E731
    hi = sd * 20.0
    if f(hi) < 0:
        return None
    return float(brentq(f, 1e-9 * sd, hi, xtol=1e-9 * sd))


# --------------------------------------------------------------------------- the board

def _scored(rec: dict) -> bool:
    sc = rec.get("score") or {}
    bd = sc.get("breakdown")
    return sc.get("primary") is not None and not (isinstance(bd, dict) and bd.get("error"))


def compute_board(records: list[dict], best_effort=frozenset()) -> dict:
    """Ranked cohort, common task set and per-player means, by the site's rule.

    Mirrors `computeBuckets` + `playerMeans` + the pairing in `computeRanking`. Returns
    {ranked, partial, common, universe_n, means, paired, paired_means, per_task, orphans, attempted}.
    `means` is each ranked player's mean over the common tasks it scored; `paired_means` is over the
    paired tasks (common tasks EVERY ranked player scored), the basis of the published ranking.
    """
    best_effort = set(best_effort)
    recs, orphans = apply_unscoreable_policy(records)
    attempted: dict[str, set[str]] = defaultdict(set)
    for r in recs:
        attempted[r["player_id"]].add(r["task_id"])
    non_be = {p: s for p, s in attempted.items() if p not in best_effort}
    common, co_ranked, universe = _derive_common(non_be if non_be else dict(attempted))

    scored_common = {r["player_id"] for r in recs if _scored(r) and r["task_id"] in common}
    ranked, partial = [], []
    for pid in sorted(attempted):
        covers = bool(common) and common <= attempted[pid]
        is_ranked = (covers if pid in best_effort else pid in co_ranked) and pid in scored_common
        (ranked if is_ranked else partial).append(pid)

    cells: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in recs:
        if _scored(r) and r["player_id"] in ranked and (not common or r["task_id"] in common):
            cells[r["player_id"]][r["task_id"]].append(float(r["score"]["primary"]))
    per_task = {p: {t: sum(v) / len(v) for t, v in cells[p].items()} for p in ranked if p in cells}
    means = {p: sum(d.values()) / len(d) for p, d in per_task.items() if d}

    paired = sorted(t for t in common if ranked and all(t in per_task.get(p, {}) for p in ranked))
    paired_means = {p: sum(per_task[p][t] for t in paired) / len(paired) for p in ranked} if paired else {}
    return {"ranked": ranked, "partial": partial, "common": sorted(common), "universe_n": len(universe),
            "means": means, "paired": paired, "paired_means": paired_means, "per_task": per_task,
            "orphans": sorted(orphans), "attempted": {p: len(s) for p, s in attempted.items()}}


# --------------------------------------------------------------------------- drift

def drift_of(records: list[dict]) -> dict:
    """What on one board could make its numbers incomparable: mixed formulas, scorers, player versions."""
    formulas, scorers = set(), set()
    versions: dict[str, set[str]] = defaultdict(set)
    for r in records:
        ins = r.get("instrument") or {}
        if ins.get("formula_id"):
            formulas.add(ins["formula_id"])
        if ins.get("scorer_sha256"):
            scorers.add(ins["scorer_sha256"])
        versions[r["player_id"]].add(str(r.get("player_version", "")))
    return {"formulas": sorted(formulas), "n_scorers": len(scorers),
            "multi_version_players": sorted(p for p, v in versions.items() if len(v) > 1)}


def shift_between(old: dict[str, float], new: dict[str, float]) -> dict | None:
    """Largest change in mean among players scored on both versions (None if nobody is shared)."""
    shared = sorted(set(old) & set(new))
    if not shared:
        return None
    d = [new[p] - old[p] for p in shared]
    return {"n_shared": len(shared), "max_abs_shift": max(abs(x) for x in d), "mean_shift": sum(d) / len(d)}


# --------------------------------------------------------------------------- label

def propose_label(row: dict) -> tuple[str, str]:
    """(label, reason): a mechanical proposal for the owner. First rule that applies wins.

    1 unscored        fewer than two ranked AI models on a shared task set, or no run records.
    2 basic-competence check   the median ranked AI model scores >= CEILING, or SATURATED_AT_CEILING or more
                      ranked AI models do: the field sits at the ceiling.

    Only AI models count (release review 2026-11-27, consult S2): reference tools, baselines and humans
    are on the board, but the question is whether models separate. The site-matching columns
    (best/median/min, n_at_ceiling) still cover every ranked player.
    3 too few sources fewer than MIN_FAMILIES independent source families (G4), so no separation claim.
    4 no separation shown   headroom on enough sources, but the top two AI models are neither
                      separated (their selection-adjusted interval includes 0) nor would a gap of
                      `delta` be detected with power .8 (consult S3: ceiling counts alone said
                      "separator" for a board whose top four were indistinguishable).
    5 separator       headroom (median under the ceiling) on enough sources, and the top two AI
                      models are separated or the board has the power to separate a `delta` gap.
    """
    if not row.get("n_records"):
        return "unscored", "no run records"
    if row.get("tiered") and not row.get("n_ranked"):
        return "unscored", "tiered: no pooled board (see the tier rows)"
    n_ai = row.get("n_ai_models") or 0
    if n_ai < 2 or not row.get("n_common"):
        return "unscored", (f"{n_ai} ranked AI model(s) ({row.get('n_ranked') or 0} ranked player(s)) on "
                            f"{row.get('n_common') or 0} shared task(s)")
    med = row["ai_median_score"]
    top = row.get("n_ai_at_ceiling") or 0
    # three decimals, or four when three would round a value below the ceiling up to it
    # (.94965 printed as "0.950 < 0.95" read as a contradiction; release 2026-11-27)
    m = f"{med:.4f}" if med < CEILING <= round(med, 3) else f"{med:.3f}"
    if med >= CEILING:
        return "basic-competence check", f"median AI model {m} >= {CEILING} ({n_ai} AI models)"
    if top >= SATURATED_AT_CEILING:
        return "basic-competence check", f"{top} of {n_ai} AI models >= {CEILING} (median {m})"
    fam = row.get("families") or 0
    if fam < MIN_FAMILIES:
        return "too few sources", f"{fam} source families < {MIN_FAMILIES}"
    pw = row.get("power")
    if not row.get("separated") and not (isinstance(pw, (int, float)) and pw >= SEPARATOR_POWER):
        g = row.get("gap") or {}
        iv = (f"[{g['lo']:+.3f}, {g['hi']:+.3f}]" if g.get("lo") is not None else "no interval")
        pws = f"{pw:.2f}" if isinstance(pw, (int, float)) else "n/a"
        return "no separation shown", (f"median AI model {m} < {CEILING} on {fam} source families, but the top "
                                       f"two AI models are not separated (adjusted interval {iv}) and power "
                                       f"{pws} < {SEPARATOR_POWER} at a {row.get('delta')} gap")
    return "separator", f"median AI model {m} < {CEILING} ({n_ai} AI models) on {fam} source families"


# --------------------------------------------------------------------------- floor cards (stream 0-1)

def attack_floor_for(arena_id: str, search_dir: Path | None = None) -> str:
    """Stream 0-1's floor-card result for an arena, or 'pending 0-1'.

    Machine form read: `floor-cards.json` = {arena_id: {"floor": number, "attack": str, ...}} beside
    the strategic plan. The format is proposed here and must be agreed with 0-1 through the
    integrator; until a card exists for the arena the answer is "pending 0-1", never a number.
    """
    d = Path(search_dir) if search_dir else FLOOR_CARD_DIR
    js = d / "floor-cards.json"
    if js.is_file():
        try:
            card = (json.loads(js.read_text(encoding="utf-8")) or {}).get(arena_id)
        except (OSError, ValueError):
            card = None
        if isinstance(card, dict) and isinstance(card.get("floor"), (int, float)):
            att = card.get("attack")
            return f"{card['floor']:.3f}" + (f" ({att})" if att else "")
        if card:
            return json.dumps(card, sort_keys=True)
    elif (d / "floor-cards.md").is_file():
        return "pending 0-1 (floor-cards.md exists, no machine form)"
    return "pending 0-1"


# --------------------------------------------------------------------------- one row

def row_for(records: list[dict], *, arena_id: str, version: str, status: str | None,
            best_effort=frozenset(), tier: str | None = None, delta: float = DEFAULT_DELTA,
            source_map: SourceMap | None = None) -> dict:
    """The headroom row of one board (one arena x version, or one data tier of it).

    `source_map`: the task set's declared sources (`framework.source_map.load`); None = id heuristic.
    """
    bd = compute_board(records, best_effort)
    ptype = {r["player_id"]: r.get("player_type") for r in records}
    ranked, pm = bd["ranked"], bd["paired_means"] or bd["means"]
    order = sorted((p for p in ranked if p in pm), key=lambda p: (-pm[p], p))
    vals = [pm[p] for p in order]
    vis = {r["task_id"]: (r.get("task_visibility") or "held_out") for r in records}
    ai = [p for p in order if ptype.get(p) == "ai-model"]
    ai_vals = [pm[p] for p in ai]
    basis = bd["paired"] if bd["paired"] else bd["common"]
    public = {t for t in basis if vis.get(t) == "public"}
    row = {
        "arena_id": arena_id, "version": version, "status": status, "tier": tier,
        "n_records": len(records), "n_players_ran": len(bd["attempted"]),
        "n_ranked": len(ranked), "n_partial": len(bd["partial"]),
        "n_common": len(bd["common"]), "n_paired": len(bd["paired"]), "n_universe": bd["universe_n"],
        "n_common_public": sum(1 for t in basis if vis.get(t) == "public"),
        "n_common_held_out": sum(1 for t in basis if vis.get(t) != "public"),
        "families": family_count(basis, source_map=source_map, public=public),
        "families_basis": "source-map" if source_map is not None else "id-heuristic",
        "families_source_map": source_map.path if source_map is not None else None,
        "n_orphan_tasks": len(bd["orphans"]),
        "best_player": order[0] if order else None, "best_score": vals[0] if vals else None,
        "second_player": order[1] if len(order) > 1 else None, "second_score": vals[1] if len(vals) > 1 else None,
        "median_score": statistics.median(vals) if vals else None, "min_score": vals[-1] if vals else None,
        "n_at_ceiling": sum(1 for v in vals if v >= CEILING),
        "n_ai_models": len(ai), "best_ai_player": ai[0] if ai else None,
        "best_ai_score": pm[ai[0]] if ai else None,
        "second_ai_player": ai[1] if len(ai) > 1 else None,
        "ai_median_score": statistics.median(ai_vals) if ai_vals else None,
        "n_ai_at_ceiling": sum(1 for v in ai_vals if v >= CEILING),
        "player_means": {p: pm[p] for p in order},
        "drift": drift_of(records), "gap": None, "power": None, "mdd80": None, "delta": delta,
    }
    if len(ai) >= 2 and basis:
        # the gap between the top two AI models (a reference tool at 1.0 is not a contender).
        # The pair is chosen on the same data (consult S1), so the interval, the power and MDD80
        # are at alpha / m over the m = k(k-1)/2 pairs of the k AI models: a Bonferroni family that
        # covers every pair, hence also the one selected. The unadjusted interval is kept beside it.
        pt = bd["per_task"]
        a_ = {t: pt[ai[0]][t] for t in basis if t in pt[ai[0]]}
        b_ = {t: pt[ai[1]][t] for t in basis if t in pt[ai[1]]}
        n_pairs = len(ai) * (len(ai) - 1) // 2
        alpha = 0.05 / n_pairs
        gap = paired_gap(a_, b_, alpha=alpha, source_map=source_map, public=public)
        gap["n_pairs"] = n_pairs
        row["gap"] = gap
        row["gap_unadjusted"] = paired_gap(a_, b_, source_map=source_map, public=public)
        row["power"] = power_to_separate(sd=gap["sd"], n=gap["n_units"], delta=delta, alpha=alpha)
        row["mdd80"] = minimum_detectable_difference(sd=gap["sd"], n=gap["n_units"], alpha=alpha)
        row["separated"] = ((gap["lo"] is not None and (gap["lo"] > 0 or gap["hi"] < 0) and not gap["degenerate"])
                            or (gap["degenerate"] and gap.get("sign_p") is not None and gap["sign_p"] < alpha))
    else:
        row["separated"] = None
    row["label"], row["label_reason"] = propose_label(row)
    return row


# --------------------------------------------------------------------------- reading the repository

_KEEP_TOP = ("player_id", "player_version", "player_type", "task_id", "task_visibility", "split")


def load_run_records(arena_dir: Path, version: str) -> list[dict]:
    """The slim run records of one version: top-level `*.jsonl` only, never `_archive/` or rescored copies.

    Only the fields this module reads are kept, so a 20 MB run file does not stay in memory.
    """
    runs = Path(arena_dir) / "runs" / version
    out: list[dict] = []
    if not runs.is_dir():
        return out
    for f in sorted(runs.glob("*.jsonl")):
        if f.name.endswith("__rescored.jsonl"):
            continue
        with f.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                sc = r.get("score") or {}
                bd = sc.get("breakdown")
                ins = r.get("instrument") or {}
                out.append({
                    **{k: r.get(k) for k in _KEEP_TOP},
                    "score": {"primary": sc.get("primary"),
                              "breakdown": ({"error": bd["error"]} if isinstance(bd, dict) and bd.get("error") else {})},
                    "instrument": {k: ins[k] for k in ("formula_id", "scorer_sha256") if k in ins},
                })
    return out


def best_effort_players(registry: Path | None = None) -> set[str]:
    path = Path(registry) if registry else (REPO / "players" / "registry.yaml")
    entries = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    return {e["player_id"] for e in entries if isinstance(e, dict) and e.get("best_effort")}


def pass_bars_status(manifest: dict, version: str) -> str:
    """'yes' only for a pre-registered block that covers this version; the rest say what exists instead."""
    blk = manifest.get("pass_bars")
    if isinstance(blk, dict):
        listed = blk.get("task_set_versions")
        if listed is None:
            return "yes (arena-wide block)"
        if version in listed:
            return "yes"
        return f"no: block covers {','.join(listed)} only"
    if manifest.get("pass_bars_pretest"):
        return "no: pretest only"
    if manifest.get("pass_bars_exploratory"):
        return "no: post-hoc exploratory only"
    return "no"


def _ladder(manifest: dict) -> list[dict]:
    from framework.discovery import ArenaDiscoveryError, version_ladder
    try:
        return version_ladder(manifest)
    except ArenaDiscoveryError:
        return [dict(v, status=v.get("status") or "?") for v in manifest.get("task_set_versions") or []]


def arena_ids(arenas_dir: Path) -> list[str]:
    return sorted(p.parent.name for p in Path(arenas_dir).glob("*/arena.yaml"))


def rows_for_arena(arena_id: str, *, arenas_dir: Path | None = None, best_effort=frozenset(),
                   delta: float = DEFAULT_DELTA, current_only: bool = False,
                   only_players: set[str] | None = None) -> list[dict]:
    from framework import data_tiers
    adir = (Path(arenas_dir) if arenas_dir else REPO / "arenas") / arena_id
    manifest = yaml.safe_load((adir / "arena.yaml").read_text(encoding="utf-8")) or {}
    ladder = _ladder(manifest)
    rows: list[dict] = []
    prev_means: dict[str, float] | None = None
    for entry in ladder:
        v, status = entry["version"], entry.get("status")
        if current_only and status != "current":
            continue
        recs = load_run_records(adir, v)
        smap = source_maps.load(adir, v)
        if smap is not None and recs:
            # the records are the task set as this report sees it: a map naming a task none of them
            # carries is for another task set (or stale), never silently used
            smap.check_names_only({r["task_id"] for r in recs})
        if only_players is not None and status == "current":
            recs = [r for r in recs if r["player_id"] in only_players]
        tiers = manifest.get("data_tiers")
        tier_index = data_tiers.read_tier_index(adir, v) if tiers else None
        if tiers and tier_index:
            pooled = row_for(recs, arena_id=arena_id, version=v, status=status, best_effort=best_effort, delta=delta,
                             source_map=smap)
            pooled.update(tiered=True, n_ranked=0, n_common=0, n_paired=0)
            pooled["label"], pooled["label_reason"] = propose_label(pooled)
            pooled.update(_static_columns(manifest, v))
            rows.append(pooled)
            by_tier: dict[str, list[dict]] = defaultdict(list)
            for r in recs:
                hit = tier_index.get(r["task_id"])
                if hit:
                    by_tier[hit["tier"]].append(r)
            for tier_id, decl in tiers.items():
                if (decl or {}).get("score_label") is None or tier_id not in by_tier:
                    continue
                tr = row_for(by_tier[tier_id], arena_id=arena_id, version=v, status=status,
                             best_effort=best_effort, tier=tier_id, delta=delta, source_map=smap)
                tr.update(_static_columns(manifest, v))
                rows.append(tr)
            continue
        row = row_for(recs, arena_id=arena_id, version=v, status=status, best_effort=best_effort, delta=delta,
                      source_map=smap)
        row.update(_static_columns(manifest, v))
        if prev_means is not None:
            row["shift_vs_previous"] = shift_between(prev_means, row["player_means"])
        if row["player_means"]:
            prev_means = row["player_means"]
        rows.append(row)
    for r in rows:
        r.setdefault("shift_vs_previous", None)
        r["arena_status"] = manifest.get("status")
        r["listed"] = not manifest.get("unlisted")
        r["attack_floor"] = attack_floor_for(arena_id)
    return rows


def _static_columns(manifest: dict, version: str) -> dict:
    ladder = {e["version"]: e for e in _ladder(manifest)}
    return {"pass_bars": pass_bars_status(manifest, version),
            "n_tasks_declared": (ladder.get(version) or {}).get("n_tasks")}


# --------------------------------------------------------------------------- probes (opt-in, slow)

def probe_columns(arena_id: str) -> dict:
    """Existing scoring-validity results on the CURRENT task set's revealed split.

    `floor`: best schema-synthesised trivial strategy (framework/validity_floor.py).
    `trivial` / `cue`: best of the arena's own `validity_probe.py` TRIVIAL / CUES (framework/validity.py).
    A probe that cannot run says why; it never reads as a zero. Slow: it generates and scores tasks.
    """
    out: dict = {}
    try:
        from framework import validity_floor
        res = validity_floor.probe_arena(arena_id)
        if "no_public_tasks" in res:
            out["floor"] = f"no public tasks ({res['no_public_tasks']})"
        else:
            strat = {k: v for k, v in (res.get("strategies") or {}).items()
                     if v.get("valid") and v.get("mean") is not None}
            if strat:
                name = max(strat, key=lambda k: strat[k]["mean"])
                out["floor"] = f"{strat[name]['mean']:.3f} ({name})"
            else:
                out["floor"] = "no schema-valid trivial strategy"
    except Exception as exc:  # noqa: BLE001 - reported, never silent
        out["floor"] = f"probe error: {type(exc).__name__}: {str(exc)[:120]}"
    try:
        from framework import validity
        if arena_id in validity.probe_arenas():
            fx = validity.load(arena_id)
            triv = getattr(fx.probe, "TRIVIAL", None) or {}
            if triv:
                means = {n: validity.mean(fx.run(lambda e, g, n=n: fx.probe.TRIVIAL[n](e))) for n in triv}
                n = max(means, key=means.get)
                out["trivial"] = f"{means[n]:.3f} ({n})"
            cues = list(getattr(fx.probe, "CUES", None) or {})
            if cues:
                cm = validity.cue_means(arena_id, cues)
                n = max(cm, key=cm.get)
                out["cue"] = f"{cm[n]:.3f} ({n})"
        else:
            out["trivial"] = out["cue"] = "no validity_probe.py"
    except Exception as exc:  # noqa: BLE001
        out["trivial"] = out["cue"] = f"probe error: {type(exc).__name__}: {str(exc)[:120]}"
    return out


# --------------------------------------------------------------------------- site cross-check

def published_check(rows: list[dict], published_dir: Path) -> None:
    """Compare each current board with the site's built manifest (`<dir>/<arena>/manifest.json` ranking).

    Sets `published_check` on the row: 'match', 'differs: ...', or why nothing was compared. The
    site's ranking is over the paired tasks of the ranked cohort, as this module's headline is.
    """
    for r in rows:
        if r["status"] != "current" or r.get("tier"):
            continue
        f = Path(published_dir) / r["arena_id"] / "manifest.json"
        if not f.is_file():
            r["published_check"] = "no published manifest"
            continue
        rk = (json.loads(f.read_text(encoding="utf-8")) or {}).get("ranking")
        if not rk:
            r["published_check"] = "published manifest has no ranking" + (
                "" if r["n_ranked"] < 2 else f"; records give {r['n_ranked']} ranked players")
            continue
        theirs = {p["player_id"]: p["primary_mean"] for p in rk["players"]}
        mine = r["player_means"]
        diffs = []
        if set(theirs) != set(mine):
            diffs.append(f"players {len(mine)} vs site {len(theirs)}")
        elif any(abs(theirs[p] - mine[p]) > 1e-9 for p in mine):
            worst = max(mine, key=lambda p: abs(theirs[p] - mine[p]))
            diffs.append(f"mean of {worst}: {mine[worst]:.4f} vs site {theirs[worst]:.4f}")
        if rk.get("n_common") != r["n_paired"]:
            diffs.append(f"paired tasks {r['n_paired']} vs site {rk.get('n_common')}")
        r["published_check"] = "match" if not diffs else "differs: " + "; ".join(diffs)


# --------------------------------------------------------------------------- snapshot comparison

_SNAP_RANKED = re.compile(
    r"^(?P<arena>\S+)\s+(?P<status>\S+)\s+(?P<ver>v\d+)\s+(?P<nply>\d+)\s+(?P<ntask>\d+)\s+"
    r"(?P<max>[\d.]+)\s+(?P<median>[\d.]+)\s+(?P<min>[\d.]+)\s+(?P<n95>\d+)\s+(?P<top>\S+)\s*$")
_SNAP_TIERED = re.compile(r"^(?P<arena>\S+)\s+(?P<status>\S+)\s+(?P<ver>v\d+)\s+no ranked players \(tiered=True\)\s*$")
_SNAP_NOMANIFEST = re.compile(r"^(?P<arena>\S+)\s+(?P<status>\S+)\s+no manifest\s*$")


def parse_snapshot(text: str) -> dict[str, dict]:
    """The 2026-11-26 score snapshot (`context-arena-scores-2026-11-26.txt`) by arena id; planned rows skipped."""
    out: dict[str, dict] = {}
    for line in text.splitlines():
        if line.startswith("arena ") or line.startswith("planned:") or not line.strip():
            continue
        if m := _SNAP_RANKED.match(line):
            out[m["arena"]] = dict(ver=m["ver"], nply=int(m["nply"]), ntask=int(m["ntask"]), max=float(m["max"]),
                                   median=float(m["median"]), min=float(m["min"]), n95=int(m["n95"]), top=m["top"])
        elif m := _SNAP_TIERED.match(line):
            out[m["arena"]] = dict(ver=m["ver"], nply=0, tiered=True)
        elif m := _SNAP_NOMANIFEST.match(line):
            out[m["arena"]] = dict(no_manifest=True)
        else:
            raise ValueError(f"unreadable snapshot line: {line!r}")
    return out


def snapshot_view(rows: list[dict]) -> dict[str, dict]:
    """My rows of each arena's CURRENT version, in the snapshot's shape."""
    out: dict[str, dict] = {}
    for r in rows:
        if r["status"] != "current" or r.get("tier"):
            continue
        a = r["arena_id"]
        if not r["n_records"]:
            out[a] = dict(no_manifest=True)
        elif r.get("tiered"):
            out[a] = dict(ver=r["version"], nply=0, tiered=True)
        else:
            out[a] = dict(ver=r["version"], nply=r["n_ranked"], ntask=r["n_paired"], max=r["best_score"],
                          median=r["median_score"], min=r["min_score"], n95=r["n_at_ceiling"], top=r["best_player"])
    return out


def compare_snapshot(snap: dict[str, dict], mine: dict[str, dict], *, tol: float = 6e-4) -> list[dict]:
    """Every field where the snapshot and this module disagree. The snapshot prints three decimals."""
    bad: list[dict] = []
    for arena, want in snap.items():
        got = mine.get(arena)
        if got is None:
            bad.append(dict(arena=arena, field="present", snapshot="listed", mine="absent"))
            continue
        for k, w in want.items():
            g = got.get(k)
            if isinstance(w, float):
                ok = g is not None and abs(g - w) <= tol
            elif k == "top":      # the snapshot truncates player ids at 40 characters
                ok = isinstance(g, str) and g[:len(w)] == w
            else:
                ok = g == w
            if not ok:
                bad.append(dict(arena=arena, field=k, snapshot=w, mine=g))
    return bad


# --------------------------------------------------------------------------- output

def _f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def _gap_text(r: dict) -> str:
    g = r.get("gap")
    if not g or g["mean_diff"] is None:
        return "-"
    if g["lo"] is None:
        return f"{g['mean_diff']:+.3f} [n/a: {g['n_units']} unit]"
    # consult 2026-11-28 round 2 F7: a constant NONZERO gap is not "identical" players
    tag = (" (identical)" if g["mean_diff"] == 0 else f" (constant gap, sign p={g['sign_p']:.2g})") if g["degenerate"] else ""
    return f"{g['mean_diff']:+.3f} [{g['lo']:+.3f}, {g['hi']:+.3f}]{tag}"


def _fam_text(r: dict) -> str:
    """The family count with its basis: `(map)` declared, `(ids)` inferred from task ids."""
    tag = {"source-map": "map", "id-heuristic": "ids"}.get(r.get("families_basis"))
    return f"{r['families']} ({tag})" if tag else str(r["families"])


def render_text(rows: list[dict]) -> str:
    head = ("arena", "ver", "status", "label", "best", "median", "ply", "tasks", "fam", "gap top-2 [95% CI]",
            "power", "mdd80", "bars", "floor", "drift")
    lines = ["  ".join(head)]
    for r in rows:
        d = r["drift"]
        drift = []
        if len(d["formulas"]) > 1:
            drift.append(f"{len(d['formulas'])} formulas")
        if d["n_scorers"] > 1:
            drift.append(f"{d['n_scorers']} scorers")
        if d["multi_version_players"]:
            drift.append(f"{len(d['multi_version_players'])} multi-version players")
        s = r.get("shift_vs_previous")
        if s:
            drift.append(f"shift {s['max_abs_shift']:.2f} on {s['n_shared']} shared")
        name = r["arena_id"] + (f" [{r['tier']}]" if r.get("tier") else "")
        lines.append("  ".join([name, r["version"], str(r["status"]), r["label"], _f(r["best_score"]),
                                _f(r["median_score"]), str(r["n_ranked"]), str(r["n_paired"]), _fam_text(r),
                                _gap_text(r), _f(r["power"], 2), _f(r["mdd80"]), r["pass_bars"],
                                r["attack_floor"], "; ".join(drift) or "-"]))
    return "\n".join(lines) + "\n"


def _drift_text(r: dict) -> str:
    d = r["drift"]
    out = []
    if len(d["formulas"]) > 1:
        out.append(f"{len(d['formulas'])} formulas")
    if d["n_scorers"] > 1:
        out.append(f"{d['n_scorers']} scorers")
    if d["multi_version_players"]:
        out.append(f"{len(d['multi_version_players'])} multi-version players")
    s = r.get("shift_vs_previous")
    if s:
        out.append(f"max shift {s['max_abs_shift']:.2f} vs prev. ({s['n_shared']} shared)")
    return "; ".join(out) or "-"


def _name(r: dict) -> str:
    return f"`{r['arena_id']}`" + (f" [{r['tier']}]" if r.get("tier") else "") + ("" if r.get("listed", True) else " (unlisted)")


def _probe_text(r: dict) -> str:
    p = r.get("probes")
    if not p:
        return "not run"
    return "<br>".join(f"{k}: {v}" for k, v in p.items())


def render_markdown(rows: list[dict], *, meta: dict) -> str:
    """Two tables, same row order: the board (who scores what) and the evidence behind it (interval, power,
    bars, probes, drift). The `%` in column titles is safe: nothing here is %-formatted."""
    out = [f"# Headroom report — {meta['generated']}", "",
           f"Generated by `python -m framework.headroom {meta['argv']}` at commit `{meta['commit']}`. "
           "Every number is computed from the stored run records; nothing is typed. "
           "Held-out tasks contribute counts and stored aggregate scores only.", ""]
    out += meta.get("preamble", [])
    out += ["", "## Table A — the board", "",
            "| Arena | Ver | Status | Proposed label | Best player (score) | Best AI model (score) | Median | Ranked | ≥ .95 | Paired tasks (public/held-out) | Source families |",
            "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        best = f"{r['best_player']} ({_f(r['best_score'])})" if r["best_player"] else "-"
        ai = f"{r['best_ai_player']} ({_f(r['best_ai_score'])})" if r.get("best_ai_player") else "-"
        out.append("| " + " | ".join([_name(r), r["version"], str(r["status"]), f"**{r['label']}**<br>{r['label_reason']}",
                                      best, ai, _f(r["median_score"]), str(r["n_ranked"]), str(r["n_at_ceiling"]),
                                      f"{r['n_paired']} ({r['n_common_public']}/{r['n_common_held_out']})",
                                      _fam_text(r)]) + " |")
    out += ["", "## Table B — evidence behind the label", "",
            f"| Arena | Ver | Gap top-2 [95% CI over families] | Power at a gap of {DEFAULT_DELTA:.2f} | MDD80 | Pre-reg bars | Probes (floor / trivial / cue) | Attack floor (0-1) | Drift |",
            "|---|---|---|---:|---:|---|---|---|---|"]
    for r in rows:
        out.append("| " + " | ".join([_name(r), r["version"], _gap_text(r), _f(r["power"], 2), _f(r["mdd80"]),
                                      r["pass_bars"], _probe_text(r), r["attack_floor"], _drift_text(r)]) + " |")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- command line

#: the code and inputs a report is computed from; a change here (not in docs/) makes "at commit X" untrue
_CODE_PATHS = ("framework", "scripts", "arenas", "players")


def _git_head(repo: Path = REPO) -> str:
    """The short commit, plus " + uncommitted code changes" when tracked code or inputs differ from
    it (release 2026-11-27: a report stamped with a commit its numbers did not come from)."""
    import subprocess
    kw = dict(cwd=repo, capture_output=True, text=True, timeout=20,
              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], **kw).stdout.strip()
        if not head:
            return "unknown"
        # untracked files count too: a new run record under arenas/ is an input (gitignored ones are
        # not listed); a status that failed is not evidence of a clean tree (release review 2026-11-27)
        st = subprocess.run(["git", "status", "--porcelain", "--", *_CODE_PATHS], **kw)
        if st.returncode != 0:
            return f"{head} + uncommitted state unknown"
        return f"{head} + uncommitted code changes" if st.stdout.strip() else head
    except Exception:  # noqa: BLE001
        return "unknown"


def run_commit(start: str, repo: Path = REPO) -> str:
    """The commit a run's numbers come from: ``start`` (read before any work, since Python and the
    arena code are loaded then), with a warning when HEAD or the tree moved before the run ended
    (2026-11-29: a floor card started on cc28c246 was stamped 89520bb2, a commit with a feature
    change the run never loaded, because the stamp was read when the card was written)."""
    end = _git_head(repo)
    return start if end == start else f"{start} (HEAD moved to {end} during the run; the numbers come from {start})"


def published_players(published_dir: Path, arena_id: str) -> set[str] | None:
    """Player ids the site's built manifest lists for the arena.

    None means "no filter": there is no manifest, or it lists no players (tiered arenas publish their
    ranking per tier, so an empty list there is not "nobody was published")."""
    f = Path(published_dir) / arena_id / "manifest.json"
    if not f.is_file():
        return None
    ids = {p["player_id"] for p in (json.loads(f.read_text(encoding="utf-8")) or {}).get("players", [])}
    return ids or None


def collect(arena_filter: list[str] | None, *, arenas_dir: Path | None = None, probes: bool = False,
            published: Path | None = None, delta: float = DEFAULT_DELTA, current_only: bool = False,
            restrict_to_published: bool = False) -> list[dict]:
    base = Path(arenas_dir) if arenas_dir else REPO / "arenas"
    ids = arena_ids(base)
    if arena_filter:
        unknown = sorted(set(arena_filter) - set(ids))
        if unknown:
            raise SystemExit(f"unknown arena(s): {', '.join(unknown)}")
        ids = [a for a in ids if a in arena_filter]
    sibling = base.parent / "players" / "registry.yaml"     # the registry of the checkout being read
    be = best_effort_players(sibling if sibling.is_file() else None)
    rows: list[dict] = []
    for a in ids:
        only = published_players(published, a) if (restrict_to_published and published) else None
        arows = rows_for_arena(a, arenas_dir=base, best_effort=be, delta=delta, current_only=current_only,
                               only_players=only)
        if probes:
            pc = probe_columns(a)
            for r in arows:
                if r["status"] == "current" and not r.get("tier"):
                    r["probes"] = pc
        rows += arows
    if published:
        published_check(rows, Path(published))
    return rows


def main(argv: list[str] | None = None) -> int:
    start = _git_head()      # before any data is read: the stamp names the code this run started on
    ap = argparse.ArgumentParser(prog="python -m framework.headroom", description=__doc__.split("\n\n")[0])
    ap.add_argument("--arena", action="append", help="restrict to this arena id (repeatable)")
    ap.add_argument("--json", action="store_true", help="machine-readable rows")
    ap.add_argument("--markdown", action="store_true", help="the report as markdown")
    ap.add_argument("--probes", action="store_true", help="also run the existing validity probes (slow)")
    ap.add_argument("--published", help="the site's built data dir (leaderboard-app/public/data) to cross-check")
    ap.add_argument("--snapshot", help="a score snapshot file to reproduce; mismatches are listed and exit code is 1")
    ap.add_argument("--current-only", action="store_true", help="only each arena's current version")
    ap.add_argument("--restrict-to-published", action="store_true",
                    help="with --published: keep only the players the site's manifest lists (to reproduce a site-built snapshot)")
    ap.add_argument("--arenas-dir", help="read another checkout's arenas/ (default: this one); its players/registry.yaml is used")
    ap.add_argument("--delta", type=float, default=DEFAULT_DELTA, help="gap the power column is evaluated at")
    ap.add_argument("--write", help="write the output to this file instead of stdout")
    ap.add_argument("--preamble", help="markdown file whose text is placed above the tables (with --markdown)")
    a = ap.parse_args(argv)
    rows = collect(a.arena, arenas_dir=Path(a.arenas_dir) if a.arenas_dir else None, probes=a.probes,
                   published=Path(a.published) if a.published else None, delta=a.delta, current_only=a.current_only,
                   restrict_to_published=a.restrict_to_published)
    code = 0
    extra = ""
    if a.snapshot:
        snap = parse_snapshot(Path(a.snapshot).read_text(encoding="utf-8"))
        if a.arena:
            snap = {k: v for k, v in snap.items() if k in a.arena}
        bad = compare_snapshot(snap, snapshot_view(rows))
        code = 1 if bad else 0
        extra = f"\nsnapshot: {len(snap)} arena rows compared, {len(bad)} mismatch(es)\n" + "".join(
            f"  {m['arena']}: {m['field']} snapshot={m['snapshot']} mine={m['mine']}\n" for m in bad)
    if a.json:
        text = json.dumps(rows, indent=1, default=str) + "\n"
    elif a.markdown:
        import datetime
        text = render_markdown(rows, meta={"generated": datetime.date.today().isoformat(), "commit": run_commit(start),
                                           "preamble": (Path(a.preamble).read_text(encoding="utf-8").splitlines() if a.preamble else []),
                                           "argv": " ".join(argv if argv is not None else sys.argv[1:])})
    else:
        text = render_text(rows)
    if a.write:
        Path(a.write).parent.mkdir(parents=True, exist_ok=True)
        Path(a.write).write_text(text, encoding="utf-8")
        text = f"wrote {a.write}\n"
    out = text + extra
    try:
        sys.stdout.write(out)
    except UnicodeEncodeError:   # a Windows console or pipe in cp1252: the report itself is UTF-8
        sys.stdout.flush()
        sys.stdout.buffer.write(out.encode("utf-8"))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
