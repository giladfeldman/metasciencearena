"""Private-split seeds must be too large to search (d-5092de, 2026-11-12).

The generators are public, so a private split is only as secret as its seed. With a 9-digit
seed anyone holding one private task input can regenerate candidate splits until one matches
(measured: ~36k seeds/s/core on composition_order, so 1e9 seeds in ~7.7 core-hours), and then
holds the whole private answer key. A seed is STRONG when it is at least 2**63; new seeds are
drawn from `secrets.randbits(128)` (`mint`).

Three kinds of seed, one rule:

* `site`   - `arenas/<arena>/task_sets/<v>/.private_seed` (or SCIENCEARENA_PRIVATE_SEED);
* `kaggle` - `arenas/<arena>/task_sets/<v>/.kaggle_private_seed`;
* `pdfu`   - the shared PDF universe's `arenas_private/pdf-universe/.private_seed`.

A task set that was already used keeps its seed: re-seeding changes its private tasks, which
the task-set rules forbid. Those are listed in WEAK_LEGACY, which may only shrink
(framework/tests/test_private_seed_strength.py); their protection is the opaque-id rule
(held-out ids never published: framework/holdout.py, leaderboard-app/scripts/lib/held-out-ids.mjs).
A weak seed for anything not listed is refused.
"""
from __future__ import annotations

import secrets
from pathlib import Path

STRONG_MIN = 2 ** 63

#: (arena, task set, kind) whose weak seed predates this rule. May only shrink.
WEAK_LEGACY: frozenset[tuple[str, str, str]] = frozenset({
    ("citation-claim-fidelity-v1", "v1", "site"), ("citation-claim-fidelity-v1", "v2", "site"),
    ("citation-claim-fidelity-v1", "v3", "site"), ("citation-claim-fidelity-v1", "v4", "site"),
    ("code-translation-r-v1", "v1", "site"), ("effect-size-conversion-v1", "v1", "site"),
    ("grim-consistency-v1", "v1", "site"), ("open-practices-repro-v1", "v1", "site"),
    ("open-practices-repro-v1", "v2", "site"), ("p-curve-v1", "v1", "site"),
    ("power-reporting-v1", "v1", "site"), ("prereg-deviation-fullpaper-v1", "v1", "site"),
    ("prereg-deviation-v1", "v1", "site"), ("prereg-deviation-v1", "v2", "site"),
    ("prereg-extraction-v1", "v1", "site"), ("publication-bias-v1", "v1", "site"),
    ("publication-bias-v1", "v2", "site"), ("reference-integrity-v1", "v1", "site"),
    ("reporting-completeness-v1", "v1", "site"), ("significance-language-v1", "v1", "site"),
    ("sprite-plausibility-v1", "v1", "site"), ("sprite-plausibility-v1", "v2", "site"),
    ("stats-extraction-v1", "v1", "site"), ("stats-extraction-v1", "v2", "site"),
    ("stats-extraction-v1", "v3", "site"), ("stats-extraction-v1", "v4", "site"),
    ("stats-extraction-v1", "v5", "site"), ("stats-extraction-v1", "v6", "site"),
    ("transparency-statements-v1", "v1", "site"), ("zcurve-evidential-v1", "v1", "site"),
    ("publication-bias-v1", "v2", "kaggle"),
    ("pdf-universe", "shared", "pdfu"),
}) | frozenset()  # + the dated 2026-11-25 addition below, read from a file withheld from the mirror


def _grandfathered_unlisted() -> frozenset[tuple[str, str, str]]:
    """Weak seeds grandfathered 2026-11-25 for arenas that are not yet listed (owner decision, relayed
    from the parent session: "Grandfather both"). Both private splits were in use from 2026-11-06, before
    this rule, but lived on a feature branch when the 2026-11-12 list was frozen; re-seeding would change
    their manuscripts and break every comparison. Protection is the opaque-id rule above.

    Kept in framework/private_seed_unlisted.json, not here: the public-mirror manifest drops any file that
    names an unlisted arena, and dropping this module broke six published importers (2026-11-26,
    framework/tests/test_public_imports_are_published.py; same as pass_bars.py on 2026-11-13). The JSON is
    withheld by that rule, so the public package reads it as absent. Move an entry back here once listed.
    """
    import json
    f = Path(__file__).with_name("private_seed_unlisted.json")
    if not f.is_file():
        return frozenset()
    rows = json.loads(f.read_text(encoding="utf-8")).get("weak_legacy_grandfathered_2026_11_25", [])
    return frozenset(tuple(r) for r in rows)


GRANDFATHERED_UNLISTED = _grandfathered_unlisted()
WEAK_LEGACY = WEAK_LEGACY | GRANDFATHERED_UNLISTED

#: Legacy entries for arenas that are unlisted (off the public board). Their ids may not appear
#: in a published file (the public manifest drops any file naming an unlisted arena, and this
#: module is imported by published code), so they are kept as blake2b-128 fingerprints of
#: "arena|task set|kind". Owner-approved 2026-11-27 (d-d82d01): two task sets used from
#: 2026-11-06, before this rule, and omitted from the 2026-11-12 list; re-seeding would change
#: their private manuscripts. May only shrink, like WEAK_LEGACY.
WEAK_LEGACY_FINGERPRINTS: frozenset[str] = frozenset({
    "254254fbbc9ac1d28f758384f29f6821",
    "dc89fee946f013afd4b5a6ed55a17604",
})


def legacy_fingerprint(arena_id: str, task_set: str, kind: str) -> str:
    import hashlib
    return hashlib.blake2b(f"{arena_id}|{task_set}|{kind}".encode(), digest_size=16).hexdigest()


def is_legacy(arena_id: str, task_set: str, kind: str) -> bool:
    return ((arena_id, task_set, kind) in WEAK_LEGACY
            or legacy_fingerprint(arena_id, task_set, kind) in WEAK_LEGACY_FINGERPRINTS)


class WeakPrivateSeed(ValueError):
    """A private split would be generated from a seed small enough to search."""


def is_strong(seed: int) -> bool:
    return int(seed) >= STRONG_MIN


def check(arena_id: str, task_set: str, kind: str, seed: int) -> None:
    """Refuse a weak seed unless (arena, task set, kind) is a listed legacy one."""
    if is_strong(seed) or is_legacy(arena_id, task_set, kind):
        return
    raise WeakPrivateSeed(
        f"REFUSING the {kind} private seed of {arena_id} {task_set}: it is below 2**63, so the "
        "private split can be regenerated by searching seeds. Write a new one with "
        "`python -m framework.private_seed <seed file>` before any task of this set is used "
        "(d-5092de; framework/private_seed.py).")


def read_seed_file(path: Path, arena_id: str, task_set: str, kind: str = "site") -> int:
    """The seed in `path`, refused by :func:`check` when weak and unlisted (d-ccbf87).

    Every reader of a ``.private_seed`` goes through here, so a tool that reads the
    secret is held to the same strength rule as the runner that plays it."""
    seed = int(Path(path).read_text(encoding="utf-8").strip())
    check(arena_id, task_set, kind, seed)
    return seed


def mint(path: Path) -> None:
    """Write a fresh 128-bit seed to `path`; refuses to overwrite an existing seed."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already holds a seed; a used seed is never replaced")
    path.parent.mkdir(parents=True, exist_ok=True)
    seed = secrets.randbits(128) | (1 << 127)  # top bit set: always >= 2**127
    path.write_text(f"{seed}\n", encoding="utf-8")


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
        # A flag is never a path: `--help` once minted a seed into a file named "--help".
        raise SystemExit("usage: python -m framework.private_seed <task_sets/<vN>/.private_seed>")
    mint(Path(sys.argv[1]))
    print(f"wrote a 128-bit seed to {sys.argv[1]} (value not printed)")
