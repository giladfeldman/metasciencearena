"""Scoring-validity probe (framework/validity.py). Audit 2026-11-08."""

_STMT = ("coi", "funding")
_AVAIL = ("data", "code", "materials")


def oracle(env, gold):
    o = {f: {"present": gold[f]["present"], "statement": gold[f]["statement"]} for f in _STMT}
    o.update({f: {"available": gold[f]["available"], "on_request": gold[f]["on_request"], "url": gold[f]["url"]}
              for f in _AVAIL})
    o["prereg"] = {"available": gold["prereg"]["available"], "url": gold["prereg"]["url"]}
    o["confidence"] = 1.0
    return o


def _fabricate_statement(a, e, g):
    hit = False
    for f in _STMT:
        if a[f]["present"]:
            a[f]["statement"], hit = "zzz fabricated statement", True
    return a if hit else None


def _wrong_url(a, e, g):
    hit = False
    for f in _AVAIL:
        if a[f]["available"] and a[f]["url"]:
            a[f]["url"], hit = "https://example.org/not-the-link", True
    return a if hit else None


def _flip_coi(a, e, g):
    a["coi"]["present"] = not a["coi"]["present"]
    return a


EQUIVALENT = {}
CORRUPTIONS = {"flip_coi_present": _flip_coi, "fabricated_statement": _fabricate_statement,
               "wrong_url": _wrong_url}
KNOWN_DEFECTS: dict = {}


UNGRADED = {"confidence": "confidence reported only as the Brier column (owner decision 2026-11-08; d-76d165)",
            # Not ungraded: these three fields are a "$ref" to open_field, which
            # framework.validity.schema_paths does not follow, so it lists the object path
            # itself; their leaves (available, on_request, url) are each graded.
            **{f: "schema $ref the path walker does not follow; data/code/materials leaves are graded" for f in ("data", "code", "materials")}}
