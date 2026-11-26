"""An ANSWERED free-gateway 503 is the model's output, in every consumer (d-c378de).

The free AI gateway answers HTTP 503 `pool_exhausted` in two different situations.
`provider_side: true` = every provider refused (transport, excluded from the mean).
`provider_side: false` with an attempt `"outcome":"answered"` = the model DID answer
and the answer was unusable: cut off at an output ceiling, or invalid JSON. The
second used to be read as transport because the text says "returned HTTP 503", so a
model's own failure was dropped from its mean instead of scored (or, for a cut-off at
OUR ceiling, re-asked and declared - the C6 rule).

The mechanism is one string read by many classifiers, so the test covers each
consumer that reads it, not only `timeouts.is_transport_error`:
  timeouts (transport rule), ceilings (truncation), cli retry-failed (settled /
  truncated), C6 (truncation check), C7 (transport share), run_health (remedy class).
The Node engine is held to the same strings by unscoreable-parity.test.ts.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from framework import ceilings, cli, timeouts

REPO = Path(__file__).resolve().parents[2]
CASES = {c["why"]: c["error"] for c in json.loads(
    (Path(__file__).parent / "fixtures" / "transport_error_cases.json").read_text(encoding="utf-8"))["cases"]}
TRUNC = next(e for w, e in CASES.items() if "cut off at our max_tokens" in w)
BAD_JSON = next(e for w, e in CASES.items() if "invalid JSON" in w)
REFUSED = next(e for e in CASES.values() if '\\"provider_side\\":true' in json.dumps(e) or '"provider_side":true' in e)


def _rec(err: str, tid: str = "t1", pid: str = "p") -> dict:
    return {"task_id": tid, "player_id": pid, "run_id": f"r-{tid}",
            "score": {"primary": None, "breakdown": {"error": err}}}


def _load(name: str, rel: str):
    path = REPO / rel
    if not path.is_file():
        pytest.skip(f"{rel} is not published - private checkout only")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_answered_is_model_output_refused_is_transport():
    assert timeouts.is_gateway_model_answered(TRUNC)
    assert timeouts.is_gateway_model_answered(BAD_JSON)
    assert not timeouts.is_gateway_model_answered(REFUSED)
    assert timeouts.is_transport_error(REFUSED)
    assert not timeouts.is_transport_error(TRUNC) and not timeouts.is_transport_error(BAD_JSON)


def test_gateway_truncation_is_a_truncation_and_bad_json_is_not():
    assert timeouts.is_gateway_truncation(TRUNC) and not timeouts.is_gateway_truncation(BAD_JSON)
    assert ceilings.record_is_truncated(_rec(TRUNC))
    assert not ceilings.record_is_truncated(_rec(BAD_JSON))
    assert ceilings.record_is_truncated({"response_meta": {"finish_reason": "length"}})


def test_retry_failed_settles_answers_and_reasks_only_truncations():
    for err in (TRUNC, BAD_JSON):
        # settled by default (never silently re-sampled), even with no raw kept
        assert cli._record_is_model_output_error(_rec(err))
        assert cli._record_was_answered(_rec(err), raw_ids=set())
    assert not cli._record_was_answered(_rec(REFUSED), raw_ids=set())
    # --include-truncated re-asks the cut-off one only (d-24a295: bad JSON is never re-sent)
    assert cli._record_is_truncated(_rec(TRUNC))
    assert not cli._record_is_truncated(_rec(BAD_JSON))


def _arena(tmp_path, recs):
    d = tmp_path / "arenas" / "fake-arena-v1" / "runs" / "v1"
    d.mkdir(parents=True)
    (d / "p__revealed__r1.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n",
                                             encoding="utf-8")


def test_c7_does_not_count_answered_gateway_503_as_transport(tmp_path, monkeypatch):
    qa = _load("qa_cov_gw", "scripts/qa_coverage_checks.py")
    _arena(tmp_path, [_rec(BAD_JSON if i % 2 else TRUNC, f"t{i}") for i in range(5)])
    monkeypatch.setattr(qa, "ARENAS", tmp_path / "arenas")
    assert qa.check_transport_error_concentration() == []


def test_c7_still_counts_refused_gateway_503(tmp_path, monkeypatch):
    qa = _load("qa_cov_gw2", "scripts/qa_coverage_checks.py")
    _arena(tmp_path, [_rec(REFUSED, f"t{i}") for i in range(5)])
    monkeypatch.setattr(qa, "ARENAS", tmp_path / "arenas")
    fails = qa.check_transport_error_concentration()
    assert len(fails) == 1 and "5/5" in fails[0]


def test_c6_sees_a_gateway_truncation(tmp_path, monkeypatch):
    qa = _load("qa_cov_gw3", "scripts/qa_coverage_checks.py")
    _arena(tmp_path, [_rec(TRUNC, "t1")])
    monkeypatch.setattr(qa, "ARENAS", tmp_path / "arenas")
    fails = [f for f in qa.check_truncated_completions() if "fake-arena-v1" in f]
    assert len(fails) == 1 and "1 truncated" in fails[0]


def test_run_health_files_answered_503_as_model_not_retry(tmp_path):
    rh = _load("run_health_gw", "scripts/run_health.py")
    p = tmp_path / "p__revealed__r1.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in [_rec(BAD_JSON, "t1"), _rec(TRUNC, "t2")]) + "\n",
                 encoding="utf-8")
    issues = {i.kind: i for i in rh.check(p)}
    assert "errored_transport" not in issues
    assert issues["errored_deterministic"].tasks == ["t1"]
    assert any(k.startswith("truncated") for k in issues)
