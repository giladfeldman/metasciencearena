"""Check that every INVENTED venue in a reference-integrity catalog names no real journal.

Usage (from the repository root):
    python arenas/reference-integrity-v1/tools/check_invented_venues.py \
        arenas/reference-integrity-v1/catalogs/references_v3.yaml \
        [--write arenas/reference-integrity-v1/catalogs/venue_registry_v3.json]

A `predatory_venue` is a name the generator invents as a predatory twin. If a journal of
that name exists, the arena keys a real journal predatory with no evidence (v2's "Global
Journal of Medical Sciences and Clinical Research", ISSN 3139-857X, d-d13661). Each name is
looked up by exact normalised title in two registries:

  OpenAlex sources  https://api.openalex.org/sources?filter=display_name.search:<name>
  Crossref journals https://api.crossref.org/journals?query=<name>

Two-sided: the same lookup runs on each entry's REAL venue, which must be found in at least
one registry, so an empty result is a real absence and not a broken search. Requests carry a
generic User-Agent and no contact details, one at a time with a pause. `--write` records the
result so tests/test_task_set_v3.py can hold the catalog to it offline. Exit 1 when an
invented name is found or a real venue is not.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

import yaml

UA = {"User-Agent": "MetaScienceArena-venue-check/1.0 (reference-integrity)"}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _get(url: str) -> dict:
    time.sleep(0.4)
    return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30))


def lookup(name: str) -> dict:
    oa = _get("https://api.openalex.org/sources?per-page=50&filter=display_name.search:" + urllib.parse.quote(name))
    oa_hit = [{"display_name": s["display_name"], "issn_l": s.get("issn_l")}
              for s in oa.get("results", []) if norm(s["display_name"]) == norm(name)]
    cr = _get("https://api.crossref.org/journals?rows=50&query=" + urllib.parse.quote(name))
    cr_hit = [{"title": it.get("title"), "issn": it.get("ISSN")}
              for it in cr.get("message", {}).get("items", []) if norm(it.get("title")) == norm(name)]
    return {"openalex": oa_hit, "crossref": cr_hit, "found": bool(oa_hit or cr_hit)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("catalog")
    ap.add_argument("--write")
    args = ap.parse_args()
    entries = yaml.safe_load(Path(args.catalog).read_text(encoding="utf-8"))
    invented, real, bad = [], {}, []
    for e in entries:
        if not e.get("predatory_venue"):
            continue
        r = lookup(e["predatory_venue"])
        invented.append({"where": e["id"], "name": e["predatory_venue"], **r})
        if r["found"]:
            bad.append(f"invented name is a real journal: {e['predatory_venue']!r} ({e['id']})")
        if e["venue"] not in real:
            real[e["venue"]] = lookup(e["venue"])
            if not real[e["venue"]]["found"]:
                bad.append(f"control failed: real venue {e['venue']!r} not found (broken search?)")
        print(("FOUND " if r["found"] else "absent") + f"  {e['predatory_venue']}  (control {e['venue']!r}: "
              + ("found" if real[e["venue"]]["found"] else "NOT FOUND") + ")")
    if args.write:
        Path(args.write).write_text(json.dumps({
            "checked_on": date.today().isoformat(),
            "tool": "arenas/reference-integrity-v1/tools/check_invented_venues.py",
            "catalog": Path(args.catalog).as_posix(),
            "invented": invented,
            "controls": [{"venue": k, **v} for k, v in sorted(real.items())],
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for b in bad:
        print("FAIL " + b)
    print(f"{len(invented)} invented names checked, {sum(i['found'] for i in invented)} found; "
          f"{len(real)} real venues as controls, {sum(not v['found'] for v in real.values())} not found")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
