"""Check every DOI in a reference-integrity catalog against Crossref (title, first author, year).

Usage (from the repository root):
    python arenas/reference-integrity-v1/tools/verify_catalog_crossref.py \
        arenas/reference-integrity-v1/catalogs/references_v2.yaml \
        arenas/reference-integrity-v1/catalogs/clean_controls_v2.yaml \
        [--write arenas/reference-integrity-v1/catalogs/crossref_v2.json]

Walks every entry, including nested `known_replication` blocks, and GETs
https://api.crossref.org/works/<doi> one at a time with a pause between requests.
Requests carry a generic User-Agent and no contact details.

A record passes when Crossref resolves its DOI, the catalog's first-author surname
equals Crossref's first author family name (accent-insensitive), the catalog year
equals Crossref's issued year, and the catalog title matches Crossref's title (case-
and punctuation-insensitive) as one of: `exact` (title, or title + subtitle), `main`
(the catalog gives Crossref's main title only) or `prefix` (Crossref's title + subtitle
is a strict prefix of the catalog title: Crossref sometimes truncates a subtitle). The
match kind is recorded so a reader can see it.

A `known_replication` may carry `evidence`, a phrase that must contain "replicat" and
occur in the replication's own Crossref title/subtitle/abstract, else in its OpenAlex
abstract. The source that held it is recorded; the abstract itself is not.

`--write` records the registry values so the offline test (tests/test_task_set_v2.py)
can hold the v2 catalogs to them. Exit code 1 when any record fails.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

import yaml

UA = "MetaScienceArena-catalog-check/1.0 (reference-integrity)"


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"<[^>]+>", " ", s)  # Crossref titles/abstracts may carry JATS markup
    s = s.lower().replace("&amp;", "&")
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def surname(author: str) -> str:
    return norm(author.split(",", 1)[0])


def title_match(catalog_title: str, title: str, subtitle: str) -> str | None:
    """`exact` | `main` | `prefix` | None (see the module docstring)."""
    a = norm(catalog_title)
    full = norm(title + " " + subtitle) if subtitle else norm(title)
    if a and a in (norm(title), full):
        return "exact"
    main = norm(re.split(r"[:?.]\s", title or "", maxsplit=1)[0])
    if a and a == main:
        return "main"
    if full and a.startswith(full + " "):
        return "prefix"
    return None


def walk(catalog) -> list[dict]:
    """Every bibliographic record in a catalog (list or dict-of-pools), with its path."""
    entries = []
    if isinstance(catalog, list):
        entries = [("", e) for e in catalog]
    elif isinstance(catalog, dict):
        for pool, items in catalog.items():
            entries += [(pool + ":", e) for e in (items or [])]
    out = []
    for prefix, e in entries:
        out.append({"where": prefix + e["id"], "doi": e["doi"], "title": e["title"],
                    "first_author": e["authors"][0], "year": e.get("year")})
        rep = e.get("known_replication")
        if rep:
            rec = {"where": prefix + e["id"] + ".known_replication", "doi": rep["doi"],
                   "title": rep["title"], "first_author": rep["authors"][0], "year": rep.get("year")}
            if "evidence" in rep:
                rec["evidence"] = rep["evidence"]
            out.append(rec)
    return out


def _get(url: str) -> dict | None:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def fetch(doi: str) -> dict | None:
    got = _get("https://api.crossref.org/works/" + urllib.parse.quote(doi, safe=""))
    return got["message"] if got else None


def openalex_abstract(doi: str) -> str:
    got = _get("https://api.openalex.org/works/doi:" + doi) or {}
    inv = got.get("abstract_inverted_index") or {}
    return " ".join(w for _, w in sorted((p, w) for w, ps in inv.items() for p in ps))


def find_evidence(phrase: str, msg: dict, doi: str, pause: float) -> str | None:
    """Where the evidence phrase occurs: crossref-title | crossref-abstract | openalex-abstract."""
    want = norm(phrase)
    if not want or "replicat" not in want:
        return None
    titles = " ".join((msg.get("title") or []) + (msg.get("subtitle") or []))
    if want in norm(titles):
        return "crossref-title"
    if want in norm(msg.get("abstract") or ""):
        return "crossref-abstract"
    time.sleep(pause)
    if want in norm(openalex_abstract(doi)):
        return "openalex-abstract"
    return None


def check(rec: dict, pause: float = 1.0) -> dict:
    msg = fetch(rec["doi"])
    if msg is None:
        return {**rec, "resolved": False, "ok": False}
    cr_title = (msg.get("title") or [""])[0]
    cr_sub = (msg.get("subtitle") or [""])[0]
    authors = msg.get("author") or []
    cr_first = (authors[0].get("family") or authors[0].get("name") or "") if authors else ""
    issued = (msg.get("issued") or {}).get("date-parts") or [[None]]
    match = title_match(rec["title"], cr_title, cr_sub)
    a_ok = surname(rec["first_author"]) == norm(cr_first)
    y_ok = rec.get("year") == issued[0][0]
    out = {**rec, "resolved": True, "crossref_doi": msg.get("DOI"), "crossref_title": cr_title,
           "crossref_subtitle": cr_sub, "crossref_first_family": cr_first,
           "crossref_year": issued[0][0], "crossref_container": (msg.get("container-title") or [""])[0],
           "title_match": match, "title_ok": match is not None, "author_ok": a_ok, "year_ok": y_ok}
    ok = match is not None and a_ok and y_ok
    if "evidence" in rec:
        src = find_evidence(rec["evidence"] or "", msg, rec["doi"], pause)
        out["evidence_source"] = src
        ok = ok and src is not None
    out["ok"] = ok
    return out


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("catalogs", nargs="+")
    ap.add_argument("--write", default=None)
    ap.add_argument("--pause", type=float, default=1.0)
    args = ap.parse_args(argv)
    recs = []
    for p in args.catalogs:
        recs += walk(yaml.safe_load(Path(p).read_text(encoding="utf-8")))
    results = []
    for i, rec in enumerate(recs):
        if i:
            time.sleep(args.pause)
        res = check(rec, args.pause)
        results.append(res)
        status = "OK  " if res["ok"] else "FAIL"
        line = (f"{status} {res['where']}  {res['doi']}\n"
                f"      catalog : {res['first_author']} | {res['title']} | {res.get('year')}\n"
                f"      crossref: {res.get('crossref_first_family', '-')} | "
                f"{res.get('crossref_title', 'NOT RESOLVED')} | {res.get('crossref_subtitle', '')} | "
                f"{res.get('crossref_year')} | {res.get('crossref_container')}\n"
                f"      title={res.get('title_match')} author={res.get('author_ok')} year={res.get('year_ok')}")
        if "evidence" in res:
            line += f" evidence={res.get('evidence_source')}"
        print(line)
    n_bad = sum(1 for r in results if not r["ok"])
    print(f"\n{len(results)} records checked, {len(results) - n_bad} OK, {n_bad} FAIL")
    if args.write:
        Path(args.write).write_text(json.dumps({
            "checked_on": date.today().isoformat(),
            "source": "https://api.crossref.org/works/<doi>; evidence fallback https://api.openalex.org/works/doi:<doi>",
            "tool": "arenas/reference-integrity-v1/tools/verify_catalog_crossref.py",
            "results": results}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
