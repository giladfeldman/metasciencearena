"""Map a regcheck `result.json` (general prereg-vs-paper comparison) onto the
prereg-deviation-v1 player output schema, and assemble a valid run record.

regcheck emits, per dimension, a `deviation_judgement` of "yes" / "no" /
"missing" plus free-text summaries. The arena's output schema wants, per
dimension: a boolean `deviation`, an optional `deviation_kind`, and a
`confidence` in [0,1].

Mapping rules
-------------
  deviation_judgement == "yes"      -> deviation=True,  confidence=0.9
  deviation_judgement == "no"       -> deviation=False, confidence=0.9
  deviation_judgement == "missing"  -> deviation=False, confidence=0.3  (low — unsure)
  (anything else / blank)           -> deviation=False, confidence=0.3

`deviation_kind` is NOT produced by regcheck in our label vocabulary, so when a
deviation is flagged we look up the dimension's canonical kind from the arena's
dimensions catalog (a deterministic 1:1 map). This is the honest best we can do:
regcheck tells us *whether* a dimension deviates; the arena's closed dimension
set tells us *what kind* that dimension's deviation is.

Full-paper track (prereg-deviation-fullpaper-v1) -- `regcheck_items_to_threeway_output`
------------------------------------------------------------------------------------
That arena scores RegCheck's own three-way judgement, so nothing is collapsed:
  "yes" -> judgement="deviation", "no" -> "no_deviation",
  "missing" -> "insufficient_evidence" (RegCheck's "lack enough evidence"),
  anything else -> the dimension is left out (scored as missed, never guessed).
Confidence is a constant 0.9 on all three: RegCheck states none, and "missing" is a
judgement in this arena, not uncertainty about a yes/no. `paper_content_quotes` is
one string with quotes joined by blank lines (RegCheck backend/services/
comparisons.py). RegCheck >= 50c8017 lists them in DOCUMENT order
(`_sort_by_numeric_id`), each tagged with its retrieval relevance score, so `paper_quote`
is the quote with the HIGHEST relevance score (the first one only when no quote carries
a score). Until 2026-11-18 it was the first quote, usually the abstract (d-489022). The
registration quotes go to `prereg_quote` the same way.
Dimensions are sent to RegCheck by readable name WITH the arena definition
(`fullpaper_dimension_rows`), the same definitions the LLM players get; RegCheck echoes
the name back and it is mapped to the arena id here. RegCheck does not code disclosure, so
`disclosed` is null and the arena's reported-not-scored disclosure column stays
empty for it.

This module is import-safe (no side effects) so the adapter and a standalone
CLI run can both reuse `regcheck_items_to_output`.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import yaml

ARENA_DIR = Path(__file__).resolve().parents[2] / "arenas" / "prereg-deviation-v1"
DIMENSIONS_YAML = ARENA_DIR / "catalogs" / "dimensions.yaml"
FULLPAPER_ARENA_ID = "prereg-deviation-fullpaper-v1"
FULLPAPER_DIMENSIONS_YAML = (ARENA_DIR.parent / FULLPAPER_ARENA_ID / "catalogs" / "dimensions.yaml")

_CONF_YES = 0.9
_CONF_NO = 0.9
_CONF_MISSING = 0.3


class CatalogUnavailable(FileNotFoundError):
    """The arena's dimension catalog is absent, empty or not a list of dimensions."""


def _read_catalog(catalog: Path) -> list[dict]:
    """The catalog's dimension list, or a refusal naming the file. Never an empty list: a
    run mapped against no dimensions would be scored as "0 deviations". The public mirror
    does not publish prereg-deviation-fullpaper-v1, so there its catalog is absent."""
    if not catalog.is_file():
        raise CatalogUnavailable(
            f"arena catalog {catalog.as_posix()} is not in this checkout (the public mirror "
            "leaves out arenas it does not publish); RegCheck cannot map dimensions without it")
    with catalog.open("r", encoding="utf-8") as fh:
        dims = yaml.safe_load(fh)
    if not isinstance(dims, list) or not dims:
        raise CatalogUnavailable(f"arena catalog {catalog.as_posix()} holds no list of dimensions")
    bad = [i for i, d in enumerate(dims) if not isinstance(d, dict) or not d.get("id")]
    if bad:
        raise CatalogUnavailable(
            f"arena catalog {catalog.as_posix()} has entries without an id (positions {bad[:5]})")
    return dims


def load_dimension_kinds(catalog: Path = DIMENSIONS_YAML) -> dict[str, str]:
    """dimension id -> canonical deviation_kind (from the arena catalog)."""
    return {d["id"]: d["deviation_kind"] for d in _read_catalog(catalog)}


def _judgement_to_dev_conf(judgement: str) -> tuple[bool, float]:
    j = (judgement or "").strip().lower()
    if j == "yes":
        return True, _CONF_YES
    if j == "no":
        return False, _CONF_NO
    # "missing" or anything unexpected: treat as not-a-deviation, low confidence.
    return False, _CONF_MISSING


def regcheck_items_to_output(items: list[dict], dimension_kinds: dict[str, str] | None = None) -> dict:
    """Convert regcheck `result["items"]` into the arena output schema dict."""
    if dimension_kinds is None:
        dimension_kinds = load_dimension_kinds()
    deviations = []
    for item in items or []:
        dim = (item.get("dimension") or "").strip()
        if not dim:
            continue
        deviation, confidence = _judgement_to_dev_conf(item.get("deviation_judgement", ""))
        kind = dimension_kinds.get(dim) if deviation else None
        rec = {
            "dimension": dim,
            "deviation": deviation,
            "deviation_kind": kind,
            "confidence": confidence,
        }
        reg_sum = (item.get("registration_content_summary") or "").strip()
        pap_sum = (item.get("paper_content_summary") or "").strip()
        if reg_sum:
            rec["registered_summary"] = reg_sum[:500]
        if pap_sum:
            rec["paper_summary"] = pap_sum[:500]
        deviations.append(rec)
    return {"deviations": deviations}


_THREEWAY = {"yes": "deviation", "no": "no_deviation", "missing": "insufficient_evidence"}
_CONF_THREEWAY = 0.9


#: RegCheck >= 50c8017 prefixes each retrieved chunk with "[PAPER_0032, relevance_score=0.186] ".
#: The tag is not source text; same pattern RegCheck strips itself (comparisons._EVIDENCE_ID_RE).
_EVIDENCE_ID_RE = re.compile(r"\[(?:PREREG|PAPER)_\d+(?:, relevance_score=[0-9.]+)?\]\s*")


_RELEVANCE_RE = re.compile(r"^\s*\[(?:PREREG|PAPER)_\d+, relevance_score=([0-9.]+)\]")


def _best_quote(value) -> str | None:
    """The quote RegCheck ranked most relevant. RegCheck lists quotes in document order,
    so the first is merely the earliest in the paper (often the abstract). Ties keep the
    earlier quote; with no relevance tags at all it returns the first non-empty quote."""
    best, best_score = None, None
    for chunk in str(value or "").split("\n\n"):
        m = _RELEVANCE_RE.match(chunk)
        text = _EVIDENCE_ID_RE.sub("", chunk).strip()
        if not text:
            continue
        score = float(m.group(1)) if m else None
        if best is None or (score is not None and (best_score is None or score > best_score)):
            best, best_score = text, score
    return best


def load_fullpaper_dimensions(catalog: Path = FULLPAPER_DIMENSIONS_YAML) -> list[dict]:
    return _read_catalog(catalog)


def fullpaper_dimension_rows(dim_ids: list[str], catalog: Path = FULLPAPER_DIMENSIONS_YAML) -> list[dict]:
    """RegCheck `dimension,definition` rows for the task's dimensions: readable name plus
    the arena definition the LLM players get. A dimension without a catalog name and
    definition is refused, never sent bare (a bare id cripples retrieval: d-489022)."""
    by_id = {d["id"]: d for d in load_fullpaper_dimensions(catalog)}
    rows = []
    for dim in dim_ids:
        d = by_id.get(dim)
        if not d or not str(d.get("definition") or "").strip() or not d.get("name"):
            raise ValueError(f"no name/definition for dimension {dim!r} in {catalog}")
        rows.append({"dimension": d["name"], "definition": " ".join(str(d["definition"]).split())})
    return rows


def _name_to_id(catalog: Path = FULLPAPER_DIMENSIONS_YAML) -> dict[str, str]:
    out = {}
    for d in load_fullpaper_dimensions(catalog):
        out[d["id"].lower()] = d["id"]
        if d.get("name"):
            out[" ".join(str(d["name"]).lower().split())] = d["id"]
    return out


def _echoed_name_to_id(echoed: str, to_id: dict[str, str]) -> str:
    """RegCheck takes `dimension` from the judge model's JSON, and the judge sometimes
    qualifies the name we sent ("Data exclusion: attention-check criterion"). Exact match
    first; else the ONE catalog name the echo starts with, followed by a non-word character.
    Anything else passes through unchanged and scores as an unknown dimension, never guessed."""
    raw = " ".join((echoed or "").lower().split())
    if raw in to_id:
        return to_id[raw]
    hits = {i for k, i in to_id.items() if re.match(re.escape(k) + r"(?!\w)", raw)}
    return hits.pop() if len(hits) == 1 else (echoed or "").strip()


#: Ablation (d-420574): RegCheck's own psychology preset (`--dimension-set psychology`)
#: names one arena dimension differently. Its other preset dimensions either carry the
#: arena's name already (Hypotheses, Data source, Sample size, Manipulated variables,
#: Measured variables, Statistical models, Missing data) or have no arena counterpart
#: (Transformations), and the arena's indices, inference_criteria and randomization have
#: no preset dimension: those stay unanswered and score as missed.
PSYCHOLOGY_PRESET_ALIASES = {"inclusion and exclusion criteria": "data_exclusion"}

#: Ablation (d-420574): retrieval keywords for the arena dimensions whose names match no
#: RegCheck preset dimension, so RegCheck's name-matched keyword index gives them none
#: (the other 7 already get keywords by name; 2026-11-27, keywords_for_dimension at
#: 50c8017). Keywords are borrowed from RegCheck's OWN presets, read from the pinned
#: clone's backend/data/discipline_dimensions.json at run time, never authored here.
#: `indices` (composite-score formation) has no counterpart in any preset and gets none.
FULLPAPER_KEYWORD_SOURCES = {
    "data_exclusion": ("psychology", "Inclusion and exclusion criteria"),
    "inference_criteria": ("economics", "Inference & multiple-hypothesis testing"),
    "randomization": ("clinical", "Method of randomisation and allocation"),
}


def borrowed_keywords(regcheck_dir: Path, dim_ids: list[str]) -> dict[str, list[str]]:
    """arena dimension id -> keywords from the RegCheck preset named in
    FULLPAPER_KEYWORD_SOURCES. A named preset dimension missing from the clone raises
    (the ablation would otherwise silently run without its keywords)."""
    data = json.loads((Path(regcheck_dir) / "backend" / "data" / "discipline_dimensions.json")
                      .read_text(encoding="utf-8"))
    out = {}
    for dim in dim_ids:
        src = FULLPAPER_KEYWORD_SOURCES.get(dim)
        if not src:
            continue
        preset, name = src
        hits = [d for d in data.get("sets", {}).get(preset, {}).get("dimensions", [])
                if d.get("dimension") == name and d.get("keywords")]
        if not hits:
            raise ValueError(f"RegCheck clone has no keywords for {preset}/{name!r}")
        out[dim] = list(hits[0]["keywords"])
    return out


def regcheck_items_to_threeway_output(items: list[dict], dimension_kinds: dict[str, str] | None = None,
                                      *, aliases: dict[str, str] | None = None,
                                      keep: set[str] | None = None) -> dict:
    """Convert regcheck `result["items"]` into prereg-deviation-fullpaper-v1's output schema.
    `aliases` adds echoed-name -> arena-id mappings (a preset's own names); `keep`, when
    given, drops dimensions the task did not ask about (a preset judges a fixed set)."""
    if dimension_kinds is None:
        dimension_kinds = load_dimension_kinds(FULLPAPER_DIMENSIONS_YAML)
    to_id = {**_name_to_id(), **(aliases or {})}
    deviations = []
    for item in items or []:
        # RegCheck echoes the name we sent (sometimes extended); map it back to the arena id.
        dim = _echoed_name_to_id(item.get("dimension") or "", to_id)
        judgement = _THREEWAY.get((item.get("deviation_judgement") or "").strip().lower())
        if not dim or judgement is None:
            continue
        if keep is not None and dim not in keep:
            continue
        deviations.append({
            "dimension": dim,
            "judgement": judgement,
            "deviation": judgement == "deviation",
            "disclosed": None,
            "deviation_kind": dimension_kinds.get(dim) if judgement == "deviation" else None,
            "confidence": _CONF_THREEWAY,
            "paper_quote": _best_quote(item.get("paper_content_quotes")),
            "prereg_quote": _best_quote(item.get("registration_content_quotes")),
        })
    return {"deviations": deviations}


def regcheck_result_to_output(result_json_path: str | Path) -> dict:
    data = json.loads(Path(result_json_path).read_text(encoding="utf-8"))
    items = data.get("items", []) if isinstance(data, dict) else []
    return regcheck_items_to_output(items)


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert a regcheck result.json into the prereg-deviation-v1 output schema."
    )
    parser.add_argument("result_json", help="Path to regcheck's --output JSON.")
    parser.add_argument("--out", help="Optional path to write the converted output JSON.")
    args = parser.parse_args(argv)
    output = regcheck_result_to_output(args.result_json)
    text = json.dumps(output, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
