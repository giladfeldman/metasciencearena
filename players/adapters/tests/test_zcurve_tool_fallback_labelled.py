"""zcurve_tool.R labels the answers it did not get from z-curve (d-d3c341).

zcurve refuses a fit under 10 z-scores; the tool then answers mean(z) > 2.8. That
answer used to look exactly like a z-curve verdict (only expected_discovery_rate
was null), so 6 of 18 public answers could be cited as z-curve's.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "zcurve_tool.R"
RSCRIPT = shutil.which("Rscript")


def _run(z):
    r = subprocess.run([RSCRIPT, str(SCRIPT)], input=json.dumps({"input": {"z_scores": z}}),
                       capture_output=True, text=True, timeout=120)
    if "zcurve is not installed" in r.stderr:
        pytest.skip("R package zcurve not installed")
    assert r.returncode == 0, r.stderr[-400:]
    return json.loads(r.stdout)


pytestmark = pytest.mark.skipif(RSCRIPT is None, reason="Rscript not on PATH")


def test_too_few_z_scores_is_labelled_a_fallback_with_zcurves_reason():
    out = _run([2.1, 2.5, 3.0, 2.2, 3.8, 2.4, 2.9, 2.05])
    assert out["decision_basis"] == "fallback-mean-z-gt-2.8"
    assert "at least 10 z-scores" in out["fallback_reason"]
    assert out["expected_discovery_rate"] is None


def test_a_fitted_set_is_labelled_a_zcurve_verdict():
    out = _run([2.1, 2.5, 3.0, 2.2, 3.8, 2.4, 2.9, 2.05, 2.3, 2.7, 3.1, 4.2, 2.6, 2.0, 5.1])
    assert out["decision_basis"] == "zcurve-edr-gt-0.10"
    assert "fallback_reason" not in out
    assert isinstance(out["expected_discovery_rate"], float)
