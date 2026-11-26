"""Generator for i4r-repro-audit-synthetic-v1 (Board S).

Each task is one synthetic replication package (paper text, README, R script, CSV) built by
framework/pkgforge, in one of two twins: `error` (planted reproducibility errors) or `clean`
(none).

Two sources, ONE content, both hash-pinned (PINNED below: the sha256 of every input file and of
the canonical gold JSON -- hashes, not gold):

  1. custody (preferred, whenever $ARTICLE_REPOSITORY is set; REQUIRE_CUSTODY forbids option 2):
         $ARTICLE_REPOSITORY/ground_truth/i4r-pilot-2026-11/synthetic/<package>/
     every file checked against that folder's MANIFEST.json AND against PINNED, and the
     package's verification.json (framework/pkgforge/verify.py) must say `pass: true`;
  2. rebuilt by the public generator framework/pkgforge (seed and plants in PACKAGES) when
     custody is not configured: the public mirror, where a reader must be able to reproduce the
     task set. The rebuilt files and gold must hash to PINNED or it RAISES, so the two sources
     cannot silently differ. LAST_SOURCE names the source the last generate() read.

A custody folder that IS configured but is missing or altered RAISES (CustodyTasksUnavailable);
it never falls back to the rebuild. The generator never yields an empty or partial task set.

Splits. Task set v1 is REVEALED only: package noise_wm-001 was already shown to cloud models
in the I4R pilot (2026-11-06), so it cannot be a held-out task. `split="private"`
yields no task (no held-out package exists).

Future held-out packages (not built yet; documented slot). A later task set vN would add
`benchmark_splits` to arena.yaml with `private.seed_source: secret_file` (a gitignored
task_sets/vN/.private_seed) and packages built by framework/pkgforge from that seed into a
custody folder of their own; PRIVATE_PACKAGES_BY_VERSION below would name the custody folder.
Read the arena README ("Held-out slot") before doing that: the noise_wm family varies only its
data with the seed, so a held-out noise_wm package would carry the same plants as v1's.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ARENA_ID = "i4r-repro-audit-synthetic-v1"
KNOWN_TASK_SET_VERSIONS = ("v1",)
CUSTODY_REL = ("ground_truth", "i4r-pilot-2026-11", "synthetic")
#: Revealed packages per task set (custody folder names under CUSTODY_REL).
PACKAGES_BY_VERSION = {"v1": ("noise_wm-001",)}
#: Held-out packages per task set. Empty: no held-out package exists yet (see module docstring).
PRIVATE_PACKAGES_BY_VERSION: dict[str, tuple[str, ...]] = {}
#: How each package is rebuilt by framework/pkgforge: family, seed, plants of the error twin.
PACKAGES = {"noise_wm-001": {"family": "noise_wm", "seed": 42, "error_plants": "all"}}
#: sha256 of each package file (custody MANIFEST.json, 2026-11-07) and of the gold as canonical
#: JSON (sort_keys, compact separators). Custody and the pkgforge rebuild must both match.
PINNED = {"noise_wm-001": {
    "gold.canonical.json": "ba8e59111a1e204be32f7a373453057c2ff79263e6986cfadff7eb27c22f0c2a",
    # The same gold with every float rounded to 12 significant digits (_gold_sha_r12). scipy's
    # p-values differ in the 17th digit between Windows and Linux at the same numpy/scipy
    # versions (2026-11-08: the Vercel build refused the exact pin), so a rebuild passes on an
    # exact match OR this one. The package files themselves must still match exactly.
    "gold.canonical.r12.json": "5128788cd33618c033e0636472f3d2a74f83e302aebb4bdd2fbdc663e0fd0d6f",
    "error/paper/paper.txt": "e35d58d106ace40ccaa43831545c1a260b3278d18e5977f176c3a3c47151bb5a",
    "error/README.txt": "b8ce4e05da03ca1a3bcdb619f225b102d0fc8469cde1db5343e3269bf291b84f",
    "error/code/analysis.R": "c234d25c8ad4a3a8fe6d708214ea69331c0c997c69946fed5d3562bdc7964ae7",
    "error/data/noise_wm.csv": "dc7c68bb002b992107d5eb411e08208b2a6be3a48e5a9287aad3b386ec5a4fa7",
    "clean/paper/paper.txt": "3609961e5eacf9f526c380273a1e9b326c4a527997610f62f850cc3820a2f9cc",
    "clean/README.txt": "b8ce4e05da03ca1a3bcdb619f225b102d0fc8469cde1db5343e3269bf291b84f",
    "clean/code/analysis.R": "7de6fdbd737c2c76037036ada932b0f1bbd2925dc13aa817634f7885b56bbd48",
    "clean/data/noise_wm.csv": "24dbffb207b6d4204a95857ed2ae30192a2e5c4e09322581f3ce44c02e2f2a57",
}}
#: True refuses the pkgforge rebuild: a caller that must read custody sets it.
REQUIRE_CUSTODY = False
#: "custody" or "pkgforge": the source the last generate() read.
LAST_SOURCE: str | None = None
TWINS = ("error", "clean")
#: The four package files every player receives, in prompt order (prompts/v1.md fields).
PACKAGE_FILES = (("paper", "paper/paper.txt"), ("readme", "README.txt"),
                 ("code", "code/analysis.R"), ("data", "data/noise_wm.csv"))

_GROUND_TRUTH_CACHE: dict[str, dict] = {}


class CustodyTasksUnavailable(RuntimeError):
    """A package could not be read from article custody, or failed its hash."""


def custody_dir() -> Path:
    repo = os.environ.get("ARTICLE_REPOSITORY")
    if not repo:
        raise CustodyTasksUnavailable(
            "ARTICLE_REPOSITORY is not set; this arena's packages and gold live in article custody")
    return Path(repo).joinpath(*CUSTODY_REL)


def _read_verified(pkg_dir: Path, manifest: dict, rel: str) -> bytes:
    entry = (manifest.get("files") or {}).get(rel)
    if not entry or not entry.get("sha256"):
        raise CustodyTasksUnavailable(f"{pkg_dir.name}/MANIFEST.json records no sha256 for {rel}")
    path = pkg_dir / rel
    if not path.is_file():
        raise CustodyTasksUnavailable(f"{pkg_dir.name}/{rel} is missing from custody")
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != entry["sha256"]:
        raise CustodyTasksUnavailable(
            f"{pkg_dir.name}/{rel} sha256 {actual[:12]} does not match MANIFEST {entry['sha256'][:12]}")
    return data


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _gold_sha(gold: dict) -> str:
    return _sha(json.dumps(gold, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def _round12(x):
    if isinstance(x, float):
        return float(f"{x:.12g}")
    if isinstance(x, dict):
        return {k: _round12(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_round12(v) for v in x]
    return x


def _gold_sha_r12(gold: dict) -> str:
    return _gold_sha(_round12(gold))


def _check_pinned(package: str, gold: dict, twins: dict, source: str) -> None:
    pins = PINNED[package]
    if (_gold_sha(gold) != pins["gold.canonical.json"]
            and _gold_sha_r12(gold) != pins["gold.canonical.r12.json"]):
        raise CustodyTasksUnavailable(f"{package} ({source}): the gold does not hash to the pinned value")
    for twin, files in twins.items():
        for rel, text in files.items():
            if _sha(text.encode("utf-8")) != pins[f"{twin}/{rel}"]:
                raise CustodyTasksUnavailable(
                    f"{package} ({source}): {twin}/{rel} does not hash to the pinned value")


def custody_configured() -> bool:
    return bool(os.environ.get("ARTICLE_REPOSITORY"))


def load_from_custody(package: str) -> dict:
    """{'gold': dict, 'twins': {twin: {rel_path: text}}}, every file hash-checked."""
    pkg_dir = custody_dir() / package
    mpath = pkg_dir / "MANIFEST.json"
    if not mpath.is_file():
        raise CustodyTasksUnavailable(f"{package}/MANIFEST.json missing under {pkg_dir.parent}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    gold = json.loads(_read_verified(pkg_dir, manifest, "gold.json").decode("utf-8"))
    verification = json.loads(_read_verified(pkg_dir, manifest, "verification.json").decode("utf-8"))
    if verification.get("pass") is not True:
        raise CustodyTasksUnavailable(f"{package}/verification.json does not record pass: true")
    if not gold.get("planted"):
        raise CustodyTasksUnavailable(f"{package}/gold.json lists no planted errors")
    twins = {}
    for twin in TWINS:
        twins[twin] = {rel: _read_verified(pkg_dir, manifest, f"{twin}/{rel}").decode("utf-8")
                       for _field, rel in PACKAGE_FILES}
    _check_pinned(package, gold, twins, "custody")
    return {"gold": gold, "twins": twins}


def rebuild_from_pkgforge(package: str) -> dict:
    """The same package rebuilt by the public generator; it must hash to PINNED."""
    from framework.pkgforge import noise_wm
    recipe = PACKAGES[package]
    if recipe["family"] != "noise_wm":
        raise CustodyTasksUnavailable(f"{package}: no rebuild path for family {recipe['family']!r}")
    plants = noise_wm.PLANTABLE if recipe["error_plants"] == "all" else tuple(recipe["error_plants"])
    twins, gold = {}, None
    for twin in TWINS:
        files, g = noise_wm.build(recipe["seed"], plants if twin == "error" else ())
        twins[twin] = {rel: files[rel] for _field, rel in PACKAGE_FILES}
        if twin == "error":
            gold = g
    _check_pinned(package, gold, twins, "pkgforge rebuild")
    return {"gold": gold, "twins": twins}


def load_package(package: str) -> dict:
    """Custody when configured (a broken custody folder raises, never falls back), else the rebuild."""
    global LAST_SOURCE
    if custody_configured() or REQUIRE_CUSTODY:
        pkg = load_from_custody(package)
        LAST_SOURCE = "custody"
    else:
        pkg = rebuild_from_pkgforge(package)
        LAST_SOURCE = "pkgforge"
    return pkg


def task_id_for(package: str, twin: str) -> str:
    """Neutral id: the twin is not readable from it (the envelope id reaches some players)."""
    return "i4rs-r-" + hashlib.sha256(f"{ARENA_ID}|{package}|{twin}".encode("utf-8")).hexdigest()[:12]


def _envelope(task_id: str, files: dict[str, str], n_planted: int, version: str) -> dict:
    return {
        "task_id": task_id,
        "arena_id": ARENA_ID,
        "task_set_version": version,
        "split": "revealed",
        "visibility": "public",
        "difficulty": {"error_twin": 1 if n_planted else 0},
        "input": {
            "files": dict(files),
            "prompt_fields": {field: files[rel] for field, rel in PACKAGE_FILES},
        },
    }


def generate(task_set_version: str, seed: int = 0, split: str = "revealed"):
    if task_set_version not in KNOWN_TASK_SET_VERSIONS:
        raise ValueError(f"{ARENA_ID} has no task set {task_set_version!r}")
    if split == "private":
        # No held-out package exists for this task set (its only package was already shown to
        # cloud models in the I4R pilot). An arena without a private split emits NOTHING for it,
        # the convention framework/audit.py records as the benign "empty" kind (as for
        # replication-target-lookup-v1). Declared, not silent: PRIVATE_PACKAGES_BY_VERSION.
        if PRIVATE_PACKAGES_BY_VERSION.get(task_set_version):
            raise NotImplementedError("held-out packages are declared but not wired; see README")
        return
    if split != "revealed":
        raise ValueError(f"unknown split {split!r}")
    # `seed` is accepted for the contract signature; v1 is a fixed list of custody packages.
    for package in PACKAGES_BY_VERSION[task_set_version]:
        pkg = load_package(package)
        planted = pkg["gold"]["planted"]
        for twin in TWINS:
            tid = task_id_for(package, twin)
            twin_planted = planted if twin == "error" else []
            _GROUND_TRUTH_CACHE[tid] = {
                "package": package, "twin": twin, "planted": twin_planted,
                "mistake_kinds": sorted({p["kind"] for p in twin_planted}),
            }
            yield _envelope(tid, pkg["twins"][twin], len(twin_planted), task_set_version)


def ground_truth(task_id: str) -> dict:
    if task_id not in _GROUND_TRUTH_CACHE:
        raise KeyError(f"No cached gold for {task_id!r}; call generate() first.")
    return _GROUND_TRUTH_CACHE[task_id]
