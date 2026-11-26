"""Build a package family's twins and prove every planted error by mutation and reversal.

    python -m framework.pkgforge.verify --out <dir> [--seed N]

Writes <out>/clean/, <out>/error/, <out>/single/<kind>/ and <out>/gold.json + verification.json.
Pass bar (I4R pilot plan, section 12, R3): the clean twin fires no detector; each
clean+{kind} fires its own detector; the error twin fires all of them; removing a kind from the
error twin silences its detector (reversal).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from framework.pkgforge import checks, noise_wm


def write(files: dict[str, str], root: Path) -> None:
    if root.exists():
        shutil.rmtree(root)
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8", newline="\n")


def fired(pkg: Path) -> dict[str, bool]:
    return {k: bool(fn(pkg)) for k, fn in checks.DETECTORS.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    seed = a.seed if a.seed is not None else noise_wm.find_seed()
    kinds = noise_wm.PLANTABLE
    rep = {"seed": seed, "clean": None, "single": {}, "error": None, "reversal": {}, "pass": True}

    files, _ = noise_wm.build(seed, ())
    write(files, a.out / "clean")
    rep["clean"] = fired(a.out / "clean")
    if any(rep["clean"].values()):
        rep["pass"] = False

    for k in kinds:
        files, _ = noise_wm.build(seed, (k,))
        write(files, a.out / "single" / k)
        f = fired(a.out / "single" / k)
        rep["single"][k] = {"own_fires": f[k], "others_fired": [x for x, v in f.items() if v and x != k]}
        if not f[k]:
            rep["pass"] = False

    files, gold = noise_wm.build(seed, kinds)
    write(files, a.out / "error")
    rep["error"] = fired(a.out / "error")
    if not all(rep["error"].values()):
        rep["pass"] = False

    for k in kinds:
        rest = tuple(x for x in kinds if x != k)
        files, _ = noise_wm.build(seed, rest)
        tmp = a.out / "_reversal"
        write(files, tmp)
        silent = not checks.DETECTORS[k](tmp)
        rep["reversal"][k] = silent
        rep["pass"] &= silent
    shutil.rmtree(a.out / "_reversal")

    (a.out / "gold.json").write_text(json.dumps(gold, indent=2), encoding="utf-8")
    (a.out / "verification.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("seed", "pass", "clean", "error", "reversal")}, indent=1))
    print("single:", json.dumps(rep["single"]))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
