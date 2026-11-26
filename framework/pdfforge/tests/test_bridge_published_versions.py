"""Corrected keys go only to UNPUBLISHED task-set versions; published gold is frozen.

stats-from-pdf-v1 publishes task set v1 (not v3), so its v1 gold keeps formula v1 and
only a later version gets `scoring: "v2"` (d-70b14b). A caller naming no version gets
the published keys.
"""
from collections import defaultdict
from types import SimpleNamespace

from framework.pdfforge import bridge


def _stub():
    deep = lambda: defaultdict(deep)  # noqa: E731
    spec = SimpleNamespace(task_key="pu1-x", kind="twin", house="h")
    bt = SimpleNamespace(gold=deep(), paper=SimpleNamespace(defects=[]))
    return spec, bt


def test_published_lookup_per_arena():
    assert bridge._published("stats-from-pdf-v1", "v1")
    assert not bridge._published("stats-from-pdf-v1", "v2")
    assert not bridge._published("stats-from-pdf-v1", "v3")
    assert bridge._published("pdf-section-structure-v1", "v3")
    assert not bridge._published("pdf-section-structure-v1", "v4")
    assert bridge._published("stats-from-pdf-v1", None)


def test_stats_gold_scoring_key_by_version():
    spec, bt = _stub()
    assert "scoring" not in bridge._arena_gold("stats-from-pdf-v1", spec, bt, "v1")
    assert "scoring" not in bridge._arena_gold("stats-from-pdf-v1", spec, bt)
    assert bridge._arena_gold("stats-from-pdf-v1", spec, bt, "v2")["scoring"] == "v2"
