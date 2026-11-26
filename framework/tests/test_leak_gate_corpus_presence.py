"""The leak scan must see every held-out corpus, or refuse (d-e70d05).

It used to refuse only when it found ZERO held-out files. One missing corpus walked past
that guard, and a worktree (where every session ships from) held none: its pre-push scan
compared the mirror against private seeds only. Corpora are gitignored and live in the main
checkout's working tree, so the scan now reads them from there and refuses when a required
corpus is in neither place.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from framework import publish

ARENA = "demo-heldout-v1"
REL = f"arenas/{ARENA}/task_sets/v1/_held_out"
PASSAGE = ("The participants in the second study rated each vignette on a seven point scale "
           "after a short delay, and the manipulation check confirmed the induced mood state "
           "in every condition of the preregistered design.")


def _checkout(root: Path, *, corpus: bool) -> Path:
    (root / "arenas" / ARENA / "task_sets" / "v1").mkdir(parents=True)
    (root / "arenas" / ARENA / "arena.yaml").write_text(f"arena_id: {ARENA}\n", encoding="utf-8")
    (root / "arenas" / ARENA / "task_sets" / "v1" / ".private_seed").write_text("98765432101234\n",
                                                                               encoding="utf-8")
    if corpus:
        (root / REL).mkdir(parents=True)
        (root / REL / "paper.txt").write_text(PASSAGE, encoding="utf-8")
    (root / "public.md").write_text("Nothing private here, only our own words.\n", encoding="utf-8")
    (root / "pasted.md").write_text("Notes:\n" + PASSAGE + "\n", encoding="utf-8")
    return root


@pytest.fixture
def required(monkeypatch):
    monkeypatch.setattr(publish, "REQUIRED_HELD_OUT_CORPORA", (REL,))


def _refusals(reasons):
    return [r for r in reasons if "REFUSING TO CERTIFY" in r]


def test_a_missing_required_corpus_refuses_even_with_seeds_present(tmp_path, monkeypatch, required):
    wt = _checkout(tmp_path / "wt", corpus=False)
    monkeypatch.setattr(publish, "main_checkout_root", lambda _r: None)
    reasons = publish.scan_for_leaks(wt, [Path("public.md")], gates="all")
    assert any(REL in r for r in _refusals(reasons)), reasons


def test_an_emptied_corpus_counts_as_missing(tmp_path, monkeypatch, required):
    wt = _checkout(tmp_path / "wt", corpus=False)
    (wt / REL).mkdir(parents=True)  # the directory survives a tidy-up, its files do not
    monkeypatch.setattr(publish, "main_checkout_root", lambda _r: None)
    assert _refusals(publish.scan_for_leaks(wt, [Path("public.md")], gates="all"))


def test_a_worktree_scans_the_main_checkouts_corpus(tmp_path, monkeypatch, required):
    """The case every ship hits: the corpus exists only in the main checkout."""
    main = _checkout(tmp_path / "main", corpus=True)
    wt = _checkout(tmp_path / "wt", corpus=False)
    monkeypatch.setattr(publish, "main_checkout_root", lambda _r: main)
    reasons = publish.scan_for_leaks(wt, [Path("public.md"), Path("pasted.md")], gates="all")
    assert not _refusals(reasons), reasons
    assert any(r.startswith("pasted.md") and "held-out" in r for r in reasons), reasons
    assert not any(r.startswith("public.md") for r in reasons), reasons


def test_CONTROL_a_present_local_corpus_is_clean_and_still_catches_a_paste(tmp_path, monkeypatch, required):
    wt = _checkout(tmp_path / "wt", corpus=True)
    monkeypatch.setattr(publish, "main_checkout_root", lambda _r: None)
    assert publish.scan_for_leaks(wt, [Path("public.md")], gates="all") == []
    assert publish.scan_for_leaks(wt, [Path("pasted.md")], gates="all")


def test_a_checkout_without_the_arena_is_not_asked_for_its_corpus(tmp_path, monkeypatch, required):
    """Fixture repos and trimmed trees carry none of the real arenas; they are not refused for them."""
    (tmp_path / "x.md").write_text("hello\n", encoding="utf-8")
    monkeypatch.setattr(publish, "main_checkout_root", lambda _r: None)
    assert publish.held_out_dirs(tmp_path) == ([], [])


def test_main_checkout_root_names_the_main_tree_from_a_worktree():
    here = Path(__file__).resolve().parents[2]
    main = publish.main_checkout_root(here)
    if main is None:
        assert not (here / ".git").is_file(), "a worktree must resolve its main checkout"
    else:
        assert (main / ".git").is_dir() and main.resolve() != here.resolve()


def test_every_held_out_corpus_on_disk_is_declared():
    """Keeps REQUIRED_HELD_OUT_CORPORA honest where the corpora exist (the owner's machine)."""
    here = Path(__file__).resolve().parents[2]
    roots = [here] + [m for m in [publish.main_checkout_root(here)] if m]
    found = {d.relative_to(r).as_posix()
             for r in roots for d in r.glob("arenas/*/task_sets/*/_held_out")
             if any(p.is_file() for p in d.rglob("*"))}
    if not found:
        pytest.skip("no held-out corpus on this machine (public checkout or CI)")
    assert found <= set(publish.REQUIRED_HELD_OUT_CORPORA), sorted(found - set(publish.REQUIRED_HELD_OUT_CORPORA))


# --- d-4577ae: a held-out passage pasted with a per-line prefix -------------------------------

LONG = ("Across three preregistered experiments with a combined sample of more than nine hundred "
        "adults, participants who imagined the outcome in advance reported stronger regret than "
        "those who did not, although the effect shrank once we controlled for baseline mood and "
        "the order in which the counterfactual prompts were presented to each participant in the "
        "laboratory sessions, which suggests the anticipated emotion is partly a reporting artefact.")


def _wrapped(width=70):
    import textwrap
    return textwrap.wrap(LONG, width)


def _paste(kind):
    lines = _wrapped()
    if kind == "blockquote":
        return "\n".join("> " + l for l in lines)
    if kind == "comments":
        return "\n".join("# " + l for l in lines)
    if kind == "bullets":
        return "\n".join("* " + l for l in lines)
    if kind == "literals":
        return "TEXT = (\n" + "\n".join(f'    "{l} "' for l in lines) + "\n)\n"
    # Added after the Sonnet consult of 2026-11-08 reproduced each one unflagged.
    if kind == "sql":
        return "\n".join("-- " + l for l in lines)
    if kind == "numbered":
        return "\n".join(f"{i}. " + l for i, l in enumerate(lines, 1))
    if kind == "pipes":
        return "\n".join("| " + l + " |" for l in lines)
    if kind == "comma_literals":
        return "PARTS = [\n" + ",\n".join(f'    "{l} "' for l in lines) + "\n]\n"
    if kind == "plus_literals":
        return "TEXT = (" + " +\n".join(f'"{l} "' for l in lines) + ")\n"
    raise ValueError(kind)


@pytest.mark.parametrize("kind", ["blockquote", "comments", "bullets", "literals",
                                  "sql", "numbered", "pipes", "comma_literals", "plus_literals"])
def test_a_prefixed_paste_of_a_held_out_passage_is_flagged(tmp_path, monkeypatch, required, kind):
    wt = _checkout(tmp_path / "wt", corpus=True)
    (wt / REL / "paper2.txt").write_text(LONG, encoding="utf-8")
    suffix = ".py" if kind in ("comments", "literals", "comma_literals", "plus_literals") else ".md"
    (wt / f"paste{suffix}").write_text(_paste(kind), encoding="utf-8")
    monkeypatch.setattr(publish, "main_checkout_root", lambda _r: None)
    reasons = publish.scan_for_leaks(wt, [Path(f"paste{suffix}")], gates="all")
    assert any("held-out" in r for r in reasons), (kind, reasons)


def test_CONTROL_prefixed_text_of_our_own_is_not_flagged(tmp_path, monkeypatch, required):
    wt = _checkout(tmp_path / "wt", corpus=True)
    (wt / REL / "paper2.txt").write_text(LONG, encoding="utf-8")
    own = ("> We built this arena to score extraction tools on synthetic papers whose answers we\n"
           "> generate ourselves, so nothing here comes from a held-out article at all, and the\n"
           "# comment lines below describe our own scorer and its tolerance for rounding error.\n")
    (wt / "own.md").write_text(own, encoding="utf-8")
    monkeypatch.setattr(publish, "main_checkout_root", lambda _r: None)
    assert publish.scan_for_leaks(wt, [Path("own.md")], gates="all") == []


def test_a_partial_local_corpus_does_not_hide_the_main_checkouts_full_one(tmp_path, monkeypatch, required):
    """Sonnet consult 2026-11-08, finding 1b: a worktree holding one stale file of a corpus won
    over the complete main-checkout copy, so the main copy's other papers were never compared."""
    main = _checkout(tmp_path / "main", corpus=True)
    wt = _checkout(tmp_path / "wt", corpus=False)
    (wt / REL).mkdir(parents=True)
    (wt / REL / "stale.txt").write_text("an unrelated stale note of the right length " * 4, encoding="utf-8")
    monkeypatch.setattr(publish, "main_checkout_root", lambda _r: main)
    reasons = publish.scan_for_leaks(wt, [Path("pasted.md")], gates="all")
    assert any(r.startswith("pasted.md") and "held-out" in r for r in reasons), reasons


def test_a_worktree_missing_the_arena_still_scans_the_main_checkouts_corpus(tmp_path, monkeypatch, required):
    """Finding 1a: the arena.yaml skip dropped a corpus the main checkout holds."""
    main = _checkout(tmp_path / "main", corpus=True)
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / "pasted.md").write_text("Notes:\n" + PASSAGE + "\n", encoding="utf-8")
    monkeypatch.setattr(publish, "main_checkout_root", lambda _r: main)
    reasons = publish.scan_for_leaks(wt, [Path("pasted.md")], gates="all")
    assert any(r.startswith("pasted.md") and "held-out" in r for r in reasons), reasons


def test_one_scan_looks_for_the_corpora_once(tmp_path, monkeypatch, required):
    """sciencearena-review 2026-11-08, finding 2: each scan ran git and walked every corpus
    three times over (held_out_shingles, the missing-corpus check, the acknowledgement path)."""
    wt = _checkout(tmp_path / "wt", corpus=True)
    calls = []
    monkeypatch.setattr(publish, "main_checkout_root", lambda r: calls.append(r))
    publish.scan_for_leaks(wt, [Path("public.md")], gates="all")
    assert len(calls) == 1, calls
