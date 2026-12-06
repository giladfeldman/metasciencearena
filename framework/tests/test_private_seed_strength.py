"""Private seeds too small to search (d-5092de): every seed kind, every gate."""
from pathlib import Path

import pytest

from framework import private_seed

ROOT = Path(__file__).resolve().parents[2]
#: The legacy weak seeds as of 2026-11-12 (30 site, 1 Kaggle, the PDF universe).
WEAK_LEGACY_2026_11_12 = frozenset({
    ('citation-claim-fidelity-v1', 'v1', 'site'),
    ('citation-claim-fidelity-v1', 'v2', 'site'),
    ('citation-claim-fidelity-v1', 'v3', 'site'),
    ('citation-claim-fidelity-v1', 'v4', 'site'),
    ('code-translation-r-v1', 'v1', 'site'),
    ('effect-size-conversion-v1', 'v1', 'site'),
    ('grim-consistency-v1', 'v1', 'site'),
    ('open-practices-repro-v1', 'v1', 'site'),
    ('open-practices-repro-v1', 'v2', 'site'),
    ('p-curve-v1', 'v1', 'site'),
    ('pdf-universe', 'shared', 'pdfu'),
    ('power-reporting-v1', 'v1', 'site'),
    ('prereg-deviation-fullpaper-v1', 'v1', 'site'),
    ('prereg-deviation-v1', 'v1', 'site'),
    ('prereg-deviation-v1', 'v2', 'site'),
    ('prereg-extraction-v1', 'v1', 'site'),
    ('publication-bias-v1', 'v1', 'site'),
    ('publication-bias-v1', 'v2', 'kaggle'),
    ('publication-bias-v1', 'v2', 'site'),
    ('reference-integrity-v1', 'v1', 'site'),
    ('reporting-completeness-v1', 'v1', 'site'),
    ('significance-language-v1', 'v1', 'site'),
    ('sprite-plausibility-v1', 'v1', 'site'),
    ('sprite-plausibility-v1', 'v2', 'site'),
    ('stats-extraction-v1', 'v1', 'site'),
    ('stats-extraction-v1', 'v2', 'site'),
    ('stats-extraction-v1', 'v3', 'site'),
    ('stats-extraction-v1', 'v4', 'site'),
    ('stats-extraction-v1', 'v5', 'site'),
    ('stats-extraction-v1', 'v6', 'site'),
    ('transparency-statements-v1', 'v1', 'site'),
    ('zcurve-evidential-v1', 'v1', 'site'),
})


#: Owner-approved 2026-11-27 (d-d82d01): two task sets in use from 2026-11-06 that the
#: 2026-11-12 list omitted. Not a widening of the rule: both predate it. Kept as fingerprints
#: because both arenas are unlisted and this file is published.
WEAK_LEGACY_FINGERPRINTS_2026_11_27 = frozenset({
    "254254fbbc9ac1d28f758384f29f6821",
    "dc89fee946f013afd4b5a6ed55a17604",
})


def _seed_files():
    for f in sorted((ROOT / "arenas").glob("*/task_sets/*/.private_seed")):
        yield f.parts[-4], f.parts[-2], "site", f
    for f in sorted((ROOT / "arenas").glob("*/task_sets/*/.kaggle_private_seed")):
        yield f.parts[-4], f.parts[-2], "kaggle", f
    f = ROOT / "arenas_private" / "pdf-universe" / ".private_seed"
    if f.is_file():
        yield "pdf-universe", "shared", "pdfu", f


SEEDS = list(_seed_files())


#: The one dated addition (owner decision 2026-11-25): two private splits of not-yet-listed arenas, in use since
#: 2026-11-06, that lived on a feature branch when the list was frozen. They live in
#: framework/private_seed_unlisted.json (this file must not name an unlisted arena, or the mirror drops it).
GRANDFATHERED_2026_11_25 = private_seed.GRANDFATHERED_UNLISTED
#: The two entries, pinned by hash (sha256 of "arena|task_set|kind") so this file names no unlisted arena. Comparing the
#: JSON with itself let an entry be swapped for any other weak seed (review 2026-11-27, Opus seat).
GRANDFATHERED_2026_11_25_SHA256 = frozenset({
    "771ec227958d6c874e0ab0c15f77945f302a8c62077bb9e8224ebcb57df11a84",
    "a459eb5e683c9fa5b77c70e6148880f3a73b82916b66d9403a95cd5db43988f1",
})


def _entry_sha(entry) -> str:
    import hashlib
    return hashlib.sha256("|".join(entry).encode("utf-8")).hexdigest()


def test_the_grandfathered_entries_are_the_two_pinned_ones():
    assert {_entry_sha(e) for e in GRANDFATHERED_2026_11_25} <= GRANDFATHERED_2026_11_25_SHA256
    # Control: an entry that is not pinned is caught.
    assert _entry_sha(("some-other-arena-v1", "v1", "site")) not in GRANDFATHERED_2026_11_25_SHA256


def test_the_legacy_list_only_shrinks():
    # Frozen in the source as of 2026-11-12: 30 site seeds, 1 Kaggle seed, the PDF universe; plus the dated
    # 2026-11-25 addition of two branch-era splits (this branch) and main's 2026-11-27 fingerprints of the same
    # owner decision (d-d82d01). Both may only shrink.
    assert private_seed.WEAK_LEGACY <= WEAK_LEGACY_2026_11_12 | GRANDFATHERED_2026_11_25
    assert len(WEAK_LEGACY_2026_11_12) == 32 and len(GRANDFATHERED_2026_11_25) <= 2   # may only shrink
    assert all(k == "site" and v == "v1" for _, v, k in GRANDFATHERED_2026_11_25)
    assert private_seed.WEAK_LEGACY_FINGERPRINTS <= WEAK_LEGACY_FINGERPRINTS_2026_11_27
    assert all(k in {"site", "kaggle", "pdfu"} for _, _, k in private_seed.WEAK_LEGACY)


@pytest.mark.skipif(not SEEDS, reason="no private seeds in this checkout (they are gitignored)")
@pytest.mark.parametrize("arena,task_set,kind,path", SEEDS, ids=[f"{a}/{v}/{k}" for a, v, k, _ in SEEDS])
def test_every_seed_on_disk_is_strong_or_listed(arena, task_set, kind, path):
    seed = int(path.read_text(encoding="utf-8").strip())
    private_seed.check(arena, task_set, kind, seed)
    if private_seed.is_strong(seed):
        assert not private_seed.is_legacy(arena, task_set, kind), \
            f"{arena} {task_set} {kind} is strong now: remove it from WEAK_LEGACY"


def test_mint_writes_a_128_bit_seed_and_never_overwrites(tmp_path):
    p = tmp_path / "v9" / ".private_seed"
    private_seed.mint(p)
    seed = int(p.read_text(encoding="utf-8").strip())
    assert seed.bit_length() == 128 and private_seed.is_strong(seed)
    with pytest.raises(FileExistsError):
        private_seed.mint(p)


def test_a_weak_unlisted_seed_is_refused():
    with pytest.raises(private_seed.WeakPrivateSeed, match="REFUSING"):
        private_seed.check("grim-consistency-v1", "v2", "site", 123456789)
    private_seed.check("grim-consistency-v1", "v2", "site", 2 ** 63)


def test_the_site_gate_refuses_a_weak_seed(tmp_path, monkeypatch):
    from framework import cli

    arena = tmp_path / "toy-v1"
    (arena / "task_sets" / "v2").mkdir(parents=True)
    (arena / "task_sets" / "v2" / ".private_seed").write_text("987654321", encoding="utf-8")
    monkeypatch.setattr(cli, "load_arena", lambda d: {"manifest": {"benchmark_splits": {
        "revealed": {"seed": 1}, "private": {"seed_source": "secret_file"}}}})
    with pytest.raises(private_seed.WeakPrivateSeed):
        cli._resolve_seed(arena, "v2", "private", None)
    (arena / "task_sets" / "v2" / ".private_seed").write_text(str(2 ** 100), encoding="utf-8")
    assert cli._resolve_seed(arena, "v2", "private", None) == 2 ** 100


def test_the_kaggle_gate_refuses_a_weak_seed(tmp_path):
    from framework import export_kaggle

    d = tmp_path / "toy-v1" / "task_sets" / "v1"
    d.mkdir(parents=True)
    (d / ".kaggle_private_seed").write_text(str(2 ** 60), encoding="utf-8")  # 19 digits, 61 bits
    with pytest.raises(private_seed.WeakPrivateSeed):
        export_kaggle._kaggle_private_seed(tmp_path / "toy-v1", "v1")


def test_the_pdf_universe_gate_refuses_a_weak_seed(monkeypatch):
    from framework.pdfforge import universe

    monkeypatch.setattr(private_seed, "WEAK_LEGACY", frozenset())
    monkeypatch.setenv("SCIENCEARENA_PDFU_PRIVATE_SEED", "123456789")
    with pytest.raises(private_seed.WeakPrivateSeed):
        universe.private_seed()


def test_the_cli_never_takes_a_flag_for_a_path(tmp_path):
    """`python -m framework.private_seed --help` wrote a seed to a file named --help (2026-11-12)."""
    import subprocess
    import sys
    for args in (["--help"], ["-h"], []):
        r = subprocess.run([sys.executable, "-m", "framework.private_seed", *args], cwd=tmp_path,
                           capture_output=True, text=True,
                           env={**__import__("os").environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])})
        assert r.returncode != 0 and "usage" in r.stderr
    assert list(tmp_path.iterdir()) == []


def test_an_explicit_seed_is_held_to_the_strength_rule_on_a_private_run():
    """Consult 2026-11-12 #3: `--seed 123456789 --split private` skipped the check."""
    from framework import cli
    arena = Path(__file__).resolve().parents[2] / "arenas" / "stats-extraction-v1"
    with pytest.raises(private_seed.WeakPrivateSeed):
        cli._resolve_seed(arena, "v7", "private", 123456789)
    assert cli._resolve_seed(arena, "v7", "private", 2**127 + 1) == 2**127 + 1
    assert cli._resolve_seed(arena, "v7", "revealed", 7) == 7  # revealed seeds are public
    with pytest.raises(SystemExit, match="does not load"):
        cli._resolve_seed(arena.parent / "no-such-arena-v1", "v1", "private", None)


def test_a_legacy_weak_site_seed_never_reaches_a_kaggle_export(monkeypatch, tmp_path):
    """Consult 2026-11-12 #5: without a .kaggle_private_seed the export used the site seed,
    and a WEAK_LEGACY site seed passed there on a 10-character length rule alone."""
    from framework import cli, export_kaggle
    arena = tmp_path / "grim-consistency-v1"
    (arena / "task_sets" / "v1").mkdir(parents=True)
    monkeypatch.setattr(cli, "_resolve_seed", lambda *a, **k: 1234567890123)  # legacy-listed, weak
    with pytest.raises(private_seed.WeakPrivateSeed):
        export_kaggle.export_private_seed(arena, "v1")
    monkeypatch.setattr(cli, "_resolve_seed", lambda *a, **k: 2**127 + 3)
    assert export_kaggle.export_private_seed(arena, "v1") == (2**127 + 3, "site private split")


def test_legacy_fingerprints_match_a_real_seed_on_disk():
    """Each fingerprint must name a seed file that exists (else it is dead weight), two-sided."""
    if not SEEDS:
        pytest.skip("no private seeds in this checkout (they are gitignored)")
    on_disk = {private_seed.legacy_fingerprint(a, v, k) for a, v, k, _ in SEEDS}
    assert private_seed.WEAK_LEGACY_FINGERPRINTS <= on_disk
    assert private_seed.legacy_fingerprint("grim-consistency-v1", "v2", "site")         not in private_seed.WEAK_LEGACY_FINGERPRINTS
