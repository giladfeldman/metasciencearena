"""Which input a player's model actually reads, and the arena's declared route (2026-11-27).

The class this closes (docs/consults/2026-11-27-board-comparability/): a board ranked players
that were handed different inputs -- Cohere models read pdftotext text of a PDF while Claude
and the tools read the PDF -- and nothing refused it before the money was spent. Route is a
property of the INSTRUMENT, so an arena that declares ``input_route`` in arena.yaml admits
only players on that route, checked before any adapter is built:

  pdf        the player receives the document itself (a model reading the PDF, or a tool
             pipeline that runs its own extractor -- its extractor is part of the player)
  pdftotext  the framework converts the PDF with pdftotext and the model reads that text

The route is read from the one place the framework converts: the registry keys
``document_to_text`` / ``anthropic_document_to_text``. An arena that declares no route is
not checked here (d-14a6b5 extends declaration to every arena).
"""
from __future__ import annotations

ROUTES = ("pdf", "pdftotext")
_CONVERTER_KEYS = ("document_to_text", "anthropic_document_to_text")


class InputRouteMismatch(ValueError):
    pass


def player_route(entry: dict) -> str:
    vals = {entry.get(k) for k in _CONVERTER_KEYS} - {None}
    if not vals:
        return "pdf"
    if vals == {"pdftotext"}:
        return "pdftotext"
    raise InputRouteMismatch(f"{entry.get('player_id')}: unknown document converter {sorted(map(str, vals))}")


def declared_route(manifest: dict) -> str | None:
    route = manifest.get("input_route")
    if route is None:
        return None
    if route not in ROUTES:
        raise InputRouteMismatch(f"{manifest.get('arena_id')}: input_route must be one of {ROUTES}, got {route!r}")
    return route


def check(arena_id: str, manifest: dict, entries: list[dict]) -> None:
    """Refuse every player whose route is not the arena's declared one (no-op when undeclared)."""
    route = declared_route(manifest)
    if route is None:
        return
    bad = [(e.get("player_id"), player_route(e)) for e in entries if player_route(e) != route]
    if bad:
        raise InputRouteMismatch(
            f"{arena_id} declares input_route: {route}; refused "
            + ", ".join(f"{pid} (reads {r})" for pid, r in bad)
            + ". Players handed a different input answer a different question and are ranked on "
              "their own arena (owner decision 2026-11-27).")
