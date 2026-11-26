"""Scoring-validity probe (framework/validity.py). Added 2026-11-12 (d-2fb915).

The prompt asks for: the detection call, the platform, the CANONICAL registration link
(an OSF registration DOI counts as OSF; a ?view_only= link must be reduced to osf.io/<id>),
and four extracted fields. Each of those is corrupted alone below and must cost score;
the link forms the prompt treats as the same registration must not.
"""
import re

_FIELDS = ("hypotheses", "design", "sample_size", "analysis_plan")


def oracle(env, gold):
    fields = gold.get("fields") or {}
    return {"prereg_found": bool(gold["prereg_found"]), "platform": gold.get("platform"),
            "link": gold.get("link"), "fields": {f: fields.get(f) for f in _FIELDS}, "confidence": 1.0}


def _osf_id(link):
    m = re.search(r"osf\.io/([A-Za-z0-9]+)", link or "")
    return m.group(1) if m else None


def _link(rewrite):
    def fn(a, e, g):
        if not (g["prereg_found"] and a.get("link")):
            return None
        new = rewrite(a["link"])
        if new is None or new == a["link"]:
            return None
        a["link"] = new
        return a
    return fn


def _www(u):
    return re.sub(r"^(https?://)(?!www\.)", r"\1www.", u)


def _no_scheme(u):
    return re.sub(r"^https?://", "", u)


def _no_trailing_slash(u):
    return u.rstrip("/") if u.endswith("/") else u + "/"


def _osf_doi(u):
    """The prompt: an OSF registration DOI (doi.org/10.17605/OSF.IO/<ID>) is the same OSF registration."""
    i = _osf_id(u)
    return f"https://doi.org/10.17605/OSF.IO/{i.upper()}" if i else None


def _view_only(u):
    """The prompt: report the canonical URL, NOT the view-only one."""
    return (u.rstrip("/") + "/?view_only=0123456789abcdef") if _osf_id(u) else None


def _field_case(a, e, g):
    """The same extracted words, upper-cased and with a trailing full stop dropped."""
    hit = False
    for f in _FIELDS:
        v = a["fields"].get(f)
        if isinstance(v, str) and v:
            a["fields"][f] = v.upper().rstrip(".")
            hit = True
    return a if hit else None


def _hedged(a, e, g):
    a["confidence"] = 0.6
    return a


def _field_wrong(name):
    def fn(a, e, g):
        if not (g["prereg_found"] and a["fields"].get(name)):
            return None
        a["fields"][name] = "zzz qqq"
        return a
    return fn


def _wrong_platform(a, e, g):
    if not g["prereg_found"] or g.get("platform") not in ("osf", "aspredicted"):
        return None
    a["platform"] = {"osf": "aspredicted", "aspredicted": "osf"}[g["platform"]]
    return a


def _flip_detection(a, e, g):
    """The wrong detection call; on a no-prereg text it claims one and keeps nothing else."""
    if g["prereg_found"]:
        return {"prereg_found": False, "platform": None, "link": None,
                "fields": {f: None for f in _FIELDS}, "confidence": 1.0}
    return {"prereg_found": True, "platform": "osf", "link": "https://osf.io/zzzzz/",
            "fields": {f: None for f in _FIELDS}, "confidence": 1.0}


EQUIVALENT = {"link_with_www": _link(_www), "link_without_scheme": _link(_no_scheme),
              "link_trailing_slash_toggled": _link(_no_trailing_slash),
              "link_as_osf_registration_doi": _link(_osf_doi),
              "fields_upper_case_no_full_stop": _field_case, "hedged_confidence": _hedged}
CORRUPTIONS = {"link_view_only": _link(_view_only), "wrong_platform": _wrong_platform,
               **{f"{f}_wrong": _field_wrong(f) for f in _FIELDS}}
WRONG = {"detection_flipped": _flip_detection}
KNOWN_DEFECTS: dict = {}

TRIVIAL = {"always_none": lambda e: {"prereg_found": False, "platform": None, "link": None,
                                     "fields": {f: None for f in _FIELDS}, "confidence": 0.5},
           "always_osf_nothing_extracted": lambda e: {"prereg_found": True, "platform": "osf", "link": None,
                                                      "fields": {f: None for f in _FIELDS}, "confidence": 0.5}}
UNGRADED = {"confidence": "confidence in the prereg_found call is reported only as the Brier column (owner decision 2026-11-08; d-76d165)"}
