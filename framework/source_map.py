"""Declared independent sources per task set: `arenas/<id>/task_sets/<v>/source_map.json`.

    python -m framework.source_map --check      # every committed map matches its generator
    python -m framework.source_map --write      # (re)write them

WHY (debt d-d500e8). A count of independent units must come from a declared source, not be inferred
from task ids. Before this, `framework.headroom` counted "source families" with an id regex alone,
which (a) missed twin pairs whose recipe id ends in a letter (`pu1-iso-R05a` / `pu1-twin-R05a`, five
pairs counted twice) and (b) could not know anything the id does not spell out.

WHY A SIDECAR. Task sets that runs used are never edited (fingerprints, frozen history), so the
source of each task is declared beside the task set, not inside it. The map lists PUBLIC tasks
only: held-out task ids are never written into a tracked file (LESSONS.md, custody). Held-out
tasks follow the map's declared `held_out` rule instead; the only rule today is `own-source`
(each held-out task is its own source), and the map says why that holds for its task set.

Shape (schema `source-map-v1`):
    {"schema": "source-map-v1",
     "basis": "<how the sources were determined>",
     "held_out": {"rule": "own-source", "why": "<why that is true for this task set>"},
     "caveat": "<dependence a source does not capture, or null>",
     "sources": {"<public task_id>": "<source_id>", ...}}
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCHEMA = "source-map-v1"
FILENAME = "source_map.json"
HELD_OUT_RULES = ("own-source",)


class SourceMapError(ValueError):
    """A source map that cannot be used: never fall back silently from a map that exists."""


@dataclass(frozen=True)
class SourceMap:
    sources: dict
    held_out_rule: str
    basis: str
    path: str = ""

    def source_of(self, task_id: str, *, public: bool = True) -> str:
        if task_id in self.sources:
            return self.sources[task_id]
        if public:
            raise SourceMapError(f"{self.path or 'source map'}: public task {task_id!r} is not declared")
        return task_id  # held_out_rule == "own-source"

    def check_names_only(self, task_ids) -> None:
        """Refuse a map that names a task outside this task set (a stale or wrong-version map)."""
        extra = sorted(set(self.sources) - set(task_ids))
        if extra:
            raise SourceMapError(f"{self.path or 'source map'}: names {len(extra)} task(s) not in the task set, "
                                 f"e.g. {extra[:3]}")


def path_for(arena_dir: Path, version: str) -> Path:
    return Path(arena_dir) / "task_sets" / version / FILENAME


def parse(doc: dict, *, path: str = "") -> SourceMap:
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise SourceMapError(f"{path}: schema is not {SCHEMA!r}")
    src = doc.get("sources")
    if not isinstance(src, dict) or not src:
        raise SourceMapError(f"{path}: `sources` must be a non-empty object")
    if not all(isinstance(k, str) and k and isinstance(v, str) and v for k, v in src.items()):
        raise SourceMapError(f"{path}: every task id and source id must be a non-empty string")
    rule = (doc.get("held_out") or {}).get("rule")
    if rule not in HELD_OUT_RULES:
        raise SourceMapError(f"{path}: held_out.rule {rule!r} is not one of {HELD_OUT_RULES}")
    basis = doc.get("basis")
    if not isinstance(basis, str) or not basis.strip():
        raise SourceMapError(f"{path}: `basis` must say how the sources were determined")
    return SourceMap(dict(src), rule, basis, path)


def load(arena_dir: Path, version: str) -> SourceMap | None:
    """The declared map of one task set, or None when it declares none. A malformed map raises."""
    p = path_for(arena_dir, version)
    if not p.is_file():
        return None
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise SourceMapError(f"{p}: not JSON ({exc})") from exc
    return parse(doc, path=str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p))


# --------------------------------------------------------------------------- the PDF universe maps

#: Task sets built on the shared PDF universe (framework/pdfforge). Their public tasks are exactly the
#: universe's revealed specs; their held-out tasks are the private specs plus real papers.
UNIVERSE_TASK_SETS = (
    ("pdf-citation-matching-v1", "v3"),
    ("pdf-reference-parsing-v1", "v3"),
    ("pdf-section-structure-v1", "v3"),
    ("pdf-table-extraction-v1", "v3"),
    ("pdf-text-fidelity-v1", "v3"),
    ("stats-from-pdf-v1", "v1"),
)


def universe_document(version: str = "v1") -> dict:
    """The map, derived from the generator: one source per generated paper (its spec seed)."""
    from framework.pdfforge import universe

    specs = universe.task_specs(version, include_private=False)
    by_seed: dict[int, list] = {}
    for s in specs:
        by_seed.setdefault(s.seed, []).append(s)
    sources = {}
    for group in by_seed.values():
        heads = [s.task_key for s in group if s.kind != "twin"]
        if len(heads) != 1:
            raise SourceMapError(f"PDF universe {version}: seed group {[s.task_key for s in group]} "
                                 "does not have exactly one non-twin paper")
        # an isolation paper with a twin is named by its recipe (`pu1-B01`), the same id the
        # task-id heuristic gives, so a fold keyed on the source does not move for unchanged pairs
        twin = any(s.kind == "twin" for s in group)
        src = heads[0].replace("-iso-", "-", 1) if twin else heads[0]
        for s in group:
            sources[s.task_key] = src
    n_topics = len({s.topic for s in specs})
    return {
        "schema": SCHEMA,
        "basis": (f"Derived from the generator (framework/pdfforge/universe.py task_specs, universe {version}) by "
                  "`python -m framework.source_map --write`: one source per generated paper (spec seed). A clean "
                  "twin (pu1-twin-X) renders the same paper as its isolation task (pu1-iso-X), so both map to pu1-X."),
        "held_out": {"rule": "own-source",
                     "why": ("Held-out tasks are not listed (custody). Each is its own source: the private universe "
                             "split has no twins and one seed per spec, and each real held-out paper is one task.")},
        "caveat": (f"A source is a paper, not an independent topic: the {len(by_seed)} revealed papers "
                   f"reuse {n_topics} prose topics, and all six PDF-universe arenas share this corpus, so the arenas "
                   "are not independent of each other. The source count is still an upper bound."),
        "sources": dict(sorted(sources.items())),
    }


def _dump(doc: dict) -> str:
    return json.dumps(doc, indent=1, ensure_ascii=False) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m framework.source_map")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    text = _dump(universe_document())
    bad = 0
    for arena, v in UNIVERSE_TASK_SETS:
        p = path_for(REPO / "arenas" / arena, v)
        if a.write:
            p.write_text(text, encoding="utf-8", newline="\n")
            print(f"wrote {p.relative_to(REPO)}")
        elif not p.is_file() or p.read_text(encoding="utf-8") != text:
            print(f"STALE {p.relative_to(REPO)}")
            bad += 1
        else:
            print(f"OK    {p.relative_to(REPO)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
