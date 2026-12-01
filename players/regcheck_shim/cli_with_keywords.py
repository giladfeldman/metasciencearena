"""Run RegCheck's `backend.cli` with per-dimension retrieval keywords read from the
dimensions CSV (ablation d-420574, the "keyword route").

RegCheck's comparison service accepts explicit keywords per dimension
(`backend/services/dimensions.py` `_normalize_selected_dimensions` ->
`keywords_for_dimension(name, item["keywords"])`, as its API and presets use), but its CLI
CSV loader keeps only `dimension` and `definition`. This wrapper extends that loader to
also read an optional `keywords` column (`|`-separated) and then calls RegCheck's own
`backend.cli.main` unchanged. Rows with an empty `keywords` cell keep RegCheck's default
(its name-matched keyword index).

Run with RegCheck's venv python and cwd = the RegCheck clone:
    <regcheck python> <this file> general --dimensions-csv dims.csv ...
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    sys.path.insert(0, os.getcwd())  # the RegCheck clone, as `python -m backend.cli` would
    import backend.cli as cli  # noqa: PLC0415 - only importable from the clone

    original = cli._load_dimensions_from_csv

    def load_with_keywords(csv_path: Path) -> list[dict]:
        dims = original(csv_path)
        with Path(csv_path).open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        by_name = {(r.get("dimension") or "").strip(): r for r in rows}
        for d in dims:
            kws = [k.strip() for k in (by_name.get(d["dimension"], {}).get("keywords") or "").split("|")
                   if k.strip()]
            if kws:
                d["keywords"] = kws
        return dims

    cli._load_dimensions_from_csv = load_with_keywords
    cli.main(argv)


if __name__ == "__main__":
    main()
