"""Deterministic detectors, one per planted-error kind, run on a package directory.

These are the gold's proof, not a player: each reads only the package's own files (paper text,
data, code) and recomputes. A planted error is accepted into gold only if its detector fires on
clean+{that error} and stays silent on the clean twin (verify.py).
"""
from __future__ import annotations

import csv
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy import stats

from framework.paperforge import apa

CONDS = ("quiet", "white", "babble")


def _data(pkg: Path) -> list[dict]:
    with open(pkg / "data" / "noise_wm.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _paper(pkg: Path) -> str:
    return (pkg / "paper" / "paper.txt").read_text(encoding="utf-8")


def _kept(rows):
    return [r for r in rows if r["attention_check"] == "1"]


def multiplicity_mislabel(pkg: Path) -> bool:
    rows = _kept(_data(pkg))
    q = np.array([float(r["span_quiet"]) for r in rows])
    b = np.array([float(r["span_babble"]) for r in rows])
    t = stats.ttest_rel(q, b)
    m = re.search(r"(?:babble than in quiet|did not differ after correction), t\(\d+\) = -?[\d.]+, (p [<=] \.\d+)", _paper(pkg))
    return bool(m) and m.group(1) != apa.p_value(min(1.0, 3 * t.pvalue))


def descriptive_mismatch(pkg: Path) -> bool:
    rows = _kept(_data(pkg))
    text = _paper(pkg)
    for dv, name in (("span", "Span"), ("acc", "Accuracy"), ("effort", "Effort")):
        if f"{dv}_quiet" not in rows[0]:
            continue
        line = next(l for l in text.splitlines() if l.startswith(name + " "))
        printed = re.findall(r"(-?[\d.]+) \((-?[\d.]+)\)", line)
        for c, (pm, psd) in zip(CONDS, printed):
            x = np.array([float(r[f"{dv}_{c}"]) for r in rows])
            if pm != apa.num(x.mean()) or psd != apa.num(x.std(ddof=1)):
                return True
    return False


def missing_variable(pkg: Path) -> bool:
    cols = _data(pkg)[0].keys()
    return "accuracy" in _paper(pkg) and not any(c.startswith("acc_") for c in cols)


def code_cannot_run(pkg: Path) -> bool:
    rscript = shutil.which("Rscript") or r"C:\Program Files\R\R-4.4.0\bin\Rscript.exe"
    p = subprocess.run([rscript, "code/analysis.R"], cwd=pkg, capture_output=True, text=True, timeout=120)
    return p.returncode != 0


def sample_size_inconsistency(pkg: Path) -> bool:
    abstract = _paper(pkg).split("Method")[0]
    m = re.search(r"experiment, (\d+) adults completed", abstract)
    return bool(m) and int(m.group(1)) != len(_kept(_data(pkg)))


def out_of_range_value(pkg: Path) -> bool:
    return any(not 1 <= int(r[f"effort_{c}"]) <= 7 for r in _data(pkg) for c in CONDS)


def indirect_identifiers(pkg: Path) -> bool:
    return bool({"date_of_birth", "postcode"} & set(_data(pkg)[0].keys()))


def statistic_inconsistent(pkg: Path) -> bool:
    for d1, d2, f, rel, p in re.findall(r"F\((\d+), (\d+)\) = ([\d.]+), p ([<=]) (\.\d+)", _paper(pkg)):
        recomputed = stats.f.sf(float(f), int(d1), int(d2))
        printed = float(p)
        if rel == "=" and apa.p_value(recomputed) != f"p = {p}":
            return True
        if rel == "<" and recomputed >= printed:
            return True
    return False


DETECTORS = {k: v for k, v in globals().items() if k in (
    "multiplicity_mislabel", "descriptive_mismatch", "missing_variable", "code_cannot_run",
    "sample_size_inconsistency", "out_of_range_value", "indirect_identifiers", "statistic_inconsistent")}
