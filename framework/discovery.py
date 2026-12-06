"""Discover and validate arenas conforming to the C-level Arena Contract."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator

from framework.paths import schema_path

logger = logging.getLogger(__name__)

# Resolved through the package, not the checkout: under `pip install` a
# `parents[1]`-derived path lands in site-packages, where `contract/` does not
# exist. See framework/paths.py.
CONTRACT_SCHEMA_PATH = schema_path("arena_manifest.schema.json")


class ArenaDiscoveryError(Exception):
    pass


def _load_yaml(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_arena(arena_dir: Path) -> dict:
    """Load + validate one arena directory. Returns dict with manifest + paths."""
    manifest_path = arena_dir / "arena.yaml"
    if not manifest_path.is_file():
        raise ArenaDiscoveryError(f"Missing arena.yaml in {arena_dir}")
    manifest = _load_yaml(manifest_path)
    schema = _load_json(CONTRACT_SCHEMA_PATH)
    errors = sorted(Draft202012Validator(schema).iter_errors(manifest), key=lambda e: e.path)
    if errors:
        msgs = [f"{manifest_path}: {e.message}" for e in errors]
        raise ArenaDiscoveryError("\n".join(msgs))
    _validate_version_ladder(manifest, manifest_path)
    return {
        "manifest": manifest,
        "arena_id": manifest["arena_id"],
        "root": arena_dir,
        "input_schema_path": arena_dir / "schemas" / "input.schema.json",
        "output_schema_path": arena_dir / "schemas" / "output.schema.json",
        "generator_path": arena_dir / "generator.py",
        "scorer_path": arena_dir / "scorer.py",
    }


def output_schema_path_for(arena: dict, task_set_version: str | None) -> Path:
    """The output schema a record on ``task_set_version`` was validated against.

    ``schemas/<version>/output.schema.json`` when the task set declares its own
    answer shape (publication-bias-v1 v2 asks for statistics, v1 for a verdict);
    otherwise the arena-wide ``schemas/output.schema.json``. Mirrored by
    leaderboard-app/scripts/build-data.mjs::outputSchemaPath.
    """
    if task_set_version:
        per_version = Path(arena["root"]) / "schemas" / task_set_version / "output.schema.json"
        if per_version.is_file():
            return per_version
    return Path(arena["output_schema_path"])


def discover_arenas(search_root: Path, *, strict: bool = False) -> list[dict]:
    """Find every arena under search_root. Each must have an arena.yaml.

    A directory whose arena.yaml fails schema validation is SKIPPED (so one
    broken arena can't take down the whole tournament) — but the skip is now
    logged at WARNING with the path + reason. Previously it was a silent
    ``continue`` that made a typo'd arena.yaml vanish with zero diagnostic
    output (the 2026-06-06 trap, DR-0012). Pass ``strict=True`` to re-raise
    instead of skipping (useful in CI / `framework audit`).

    Gates must not drop an arena in silence (d-aebcbf): the audit commands in `framework/cli.py` pass
    ``strict=True``, and ``SCIENCEARENA_STRICT_DISCOVERY=1`` forces it for any caller (CI-like runs,
    the release QA). Only the human-facing `list` keeps the warn-and-skip behaviour.
    """
    import os
    strict = strict or os.environ.get("SCIENCEARENA_STRICT_DISCOVERY") == "1"
    arenas: list[dict] = []
    for manifest_path in sorted(search_root.rglob("arena.yaml")):
        try:
            arenas.append(load_arena(manifest_path.parent))
        except ArenaDiscoveryError as exc:
            if strict:
                raise
            logger.warning("Skipping arena %s: %s", manifest_path.parent, exc)
    return arenas


# --- task-set version ladder ------------------------------------------------
#
# ORDER IS NOT MEANING. Which version the leaderboard builds from is decided by
# `status: current`, never by position in the list. The rule this replaces --
# "the last declared entry wins", in build-data.mjs::resolveTaskSetVersion --
# meant that merely DECLARING a new version made every run of the previous one
# invisible, with nothing failing anywhere.
#
# Arenas that have only ever had one task set declare no status at all; for them
# the legacy last-entry rule still applies, unchanged, so nothing had to be
# touched to keep the other 19 arenas building exactly as before.

#: A version with one of these statuses is immutable: the generator must
#: reproduce it byte-for-byte and the runner refuses to append records to it.
#: ``draft`` (d-614c94) is a minted, fingerprinted, NOT YET PLAYED version: immutable like a
#: frozen one, and never published (see ``is_publishable``).
FROZEN_STATUSES = ("frozen", "superseded", "draft")

#: Every status a ladder entry may carry. Anything else is refused at load time.
KNOWN_STATUSES = ("current", "frozen", "superseded", "draft")

#: Statuses published as history -- and then only when the version has run records.
HISTORY_STATUSES = ("frozen", "superseded")


def _validate_version_ladder(manifest: dict, manifest_path: Path) -> None:
    """Fail loudly on a version ladder that cannot be resolved unambiguously.

    JSON Schema cannot express any of these: they are relations BETWEEN entries.
    """
    versions = manifest.get("task_set_versions") or []
    names = [v["version"] for v in versions]

    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        raise ArenaDiscoveryError(
            f"{manifest_path}: duplicate task_set_versions entries: {sorted(dupes)}")

    statuses = [v.get("status") for v in versions]
    declared = [s for s in statuses if s]
    if not declared:
        if len(versions) > 1:
            # d-614c94: "the last entry is current" is a default, and with more than one
            # entry it is ambiguous -- declaring a new version silently re-points the board.
            raise ArenaDiscoveryError(
                f"{manifest_path}: {len(versions)} task_set_versions declare no status; "
                "declare a status on each (the last-entry default applies to a one-entry ladder only)")
        return  # one-entry legacy ladder: that entry is current

    unknown = [f"{v['version']}:{v.get('status')!r}" for v in versions
               if v.get("status") and v.get("status") not in KNOWN_STATUSES]
    if unknown:
        raise ArenaDiscoveryError(
            f"{manifest_path}: unknown task_set_version status {unknown} (known: {list(KNOWN_STATUSES)})")

    if len(declared) != len(versions):
        missing = [v["version"] for v in versions if not v.get("status")]
        raise ArenaDiscoveryError(
            f"{manifest_path}: task_set_versions mixes declared and undeclared "
            f"status; add a status to {missing}")
    n_current = statuses.count("current")
    if n_current != 1:
        raise ArenaDiscoveryError(
            f"{manifest_path}: exactly one task_set_version must have status "
            f"'current', found {n_current} in {names}")

    known = set(names)
    for v in versions:
        for field in ("supersedes", "superseded_by"):
            ref = v.get(field)
            if ref is not None and ref not in known:
                raise ArenaDiscoveryError(
                    f"{manifest_path}: task_set_version {v['version']}.{field} "
                    f"names '{ref}', which is not a declared version {sorted(known)}")
        if v.get("status") in FROZEN_STATUSES and not v.get("generator_fingerprint"):
            # WARNING, not an error: an arena is frozen before the fingerprint is
            # computed (`framework audit --write-fingerprints`).
            # But an unfingerprinted frozen version is UNGUARDED, which is the
            # exact failure mode this whole feature exists to close.
            logger.warning(
                "%s: task_set_version %s is %s but carries no "
                "generator_fingerprint - its immutability is UNGUARDED. Run "
                "`framework audit --write-fingerprints`.",
                manifest_path, v["version"], v["status"])


def version_ladder(manifest: dict) -> list[dict]:
    """Every declared task-set version, with `status` filled in for a one-entry legacy ladder.

    Entries come back in declaration order and ALWAYS carry a `status`, so no
    caller has to re-implement the fallback. A multi-entry ladder that declares no status is
    ambiguous and raises (d-614c94); it used to resolve to its last entry.
    Mirror: leaderboard-app/scripts/lib/publication.mjs::versionLadder.
    """
    versions = [dict(v) for v in (manifest.get("task_set_versions") or [])]
    if not versions:
        return []
    if any(v.get("status") for v in versions):
        return versions
    if len(versions) > 1:
        raise ArenaDiscoveryError(
            f"{manifest.get('arena_id', '<arena>')}: {len(versions)} task_set_versions declare no "
            "status; the last-entry default applies to a one-entry ladder only")
    versions[0]["status"] = "current"
    return versions


def resolve_task_set_version(manifest: dict) -> str:
    """The task-set version new runs go to and the leaderboard defaults to.

    Raises when the ladder has no current version: there is no default (it used to return
    "v1", so an arena with an empty or unresolvable ladder silently built v1; d-614c94).
    """
    current = [v["version"] for v in version_ladder(manifest) if v["status"] == "current"]
    if len(current) != 1:
        raise ArenaDiscoveryError(
            f"{manifest.get('arena_id', '<arena>')}: expected exactly one current task-set version, "
            f"found {len(current)}")
    return current[0]


def is_publishable(entry: dict, has_records: bool) -> bool:
    """May this version reach a published file? (d-614c94; fail-closed allowlist)

    current -> yes; frozen/superseded -> only with run records; draft or anything else -> never.
    Mirror: leaderboard-app/scripts/lib/publication.mjs::isPublishable.
    """
    status = entry.get("status")
    if status == "current":
        return True
    if status in HISTORY_STATUSES:
        return bool(has_records)
    return False


def publishable_versions(manifest: dict, has_records) -> list[dict]:
    """The ladder a reader may see; ``has_records(version) -> bool``."""
    return [v for v in version_ladder(manifest) if is_publishable(v, has_records(v["version"]))]


def task_set_status(manifest: dict, version: str) -> str | None:
    """Status of one declared version, or None when the arena does not declare it."""
    for v in version_ladder(manifest):
        if v["version"] == version:
            return v["status"]
    return None


def is_frozen(manifest: dict, version: str) -> bool:
    """True when `version` is immutable and must not receive new run records."""
    return task_set_status(manifest, version) in FROZEN_STATUSES


def revealed_seed(manifest: dict) -> int:
    """The seed the runner plays an arena's revealed split with (framework.cli._resolve_seed):
    ``benchmark_splits.revealed.seed``, or 0 for a revealed-only arena that declares no splits
    (image-duplication-v1). Every tool that regenerates the revealed tasks reads it here, so a
    rescore or a record check regenerates exactly the tasks that were played."""
    splits = manifest.get("benchmark_splits") or {}
    if not splits:
        return 0
    return int(splits["revealed"]["seed"])
