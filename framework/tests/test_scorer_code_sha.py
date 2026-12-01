"""d-18e1ab: the instrument must identify ALL the code that computed a score, not scorer.py alone.

Class (every way a scorer reaches code): a dotted framework.scoring import, a dotted arenas.*
import, a bare arena-local import after sys.path.insert, a bare import from the arenas/ root, a
module loaded by file path, a relative import inside a reached package, and a lazy import inside
a function. Each member gets a mutation that must move the digest; an unrelated file must not.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from framework.publish import IN_PUBLIC_MIRROR

from framework import runner, scorer_code

REPO = Path(__file__).resolve().parents[2]


def _tree(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "framework" / "scoring").mkdir(parents=True)
    (root / "framework" / "__init__.py").write_text("", encoding="utf-8")
    (root / "framework" / "scoring" / "__init__.py").write_text("", encoding="utf-8")
    (root / "framework" / "scoring" / "text.py").write_text("from .helpers import h\n", encoding="utf-8")
    (root / "framework" / "scoring" / "helpers.py").write_text("def h(): return 1\n", encoding="utf-8")
    (root / "framework" / "scoring" / "lazy.py").write_text("X = 1\n", encoding="utf-8")
    (root / "framework" / "unrelated.py").write_text("Y = 1\n", encoding="utf-8")
    a = root / "arenas" / "demo-v1"
    a.mkdir(parents=True)
    (root / "arenas" / "__init__.py").write_text("", encoding="utf-8")
    (root / "arenas" / "shared_common.py").write_text("Z = 1\n", encoding="utf-8")
    (root / "arenas" / "family.py").write_text("W = 1\n", encoding="utf-8")
    (a / "_normalize.py").write_text("N = 1\n", encoding="utf-8")
    (a / "r_runner.py").write_text("R = 1\n", encoding="utf-8")
    (a / "harvest.R").write_text("x <- 1\n", encoding="utf-8")
    (a / "generator.py").write_text("G = 1\n", encoding="utf-8")
    (a / "scorer.py").write_text(
        "import sys\nfrom pathlib import Path\n"
        "from framework.scoring.text import h\n"
        "from arenas.family import W\n"
        "import _normalize\n"
        "from shared_common import Z\n"
        "R_PATH = Path(__file__).parent / 'r_runner.py'\n"
        "HARVEST = 'harvest.R'\n"
        "def score(o, g):\n    from framework.scoring.lazy import X\n    return {'primary': 1.0}\n",
        encoding="utf-8")
    return root


MEMBERS = [
    "framework/scoring/text.py",      # dotted framework.scoring import
    "framework/scoring/helpers.py",   # relative import inside a reached package
    "framework/scoring/lazy.py",      # lazy import inside a function
    "arenas/family.py",               # dotted arenas.* import
    "arenas/demo-v1/_normalize.py",   # bare arena-local import
    "arenas/shared_common.py",        # bare import from the arenas/ root
    "arenas/demo-v1/r_runner.py",     # module loaded by file path
    "arenas/demo-v1/harvest.R",       # data/script file read at scoring time
    "arenas/demo-v1/scorer.py",       # the scorer itself
]


@pytest.mark.parametrize("member", MEMBERS)
def test_editing_any_reached_module_moves_the_digest(tmp_path, member):
    root = _tree(tmp_path)
    scorer = root / "arenas" / "demo-v1" / "scorer.py"
    before = scorer_code.scorer_code_sha256(scorer, root=root)
    with open(root / member, "a", encoding="utf-8") as fh:
        fh.write("\n# changed\n")
    assert scorer_code.scorer_code_sha256(scorer, root=root) != before, member


def test_an_unrelated_file_does_not_move_the_digest(tmp_path):
    root = _tree(tmp_path)
    scorer = root / "arenas" / "demo-v1" / "scorer.py"
    before = scorer_code.scorer_code_sha256(scorer, root=root)
    (root / "framework" / "unrelated.py").write_text("Y = 2\n", encoding="utf-8")
    assert scorer_code.scorer_code_sha256(scorer, root=root) == before


def test_line_endings_do_not_move_the_digest(tmp_path):
    root = _tree(tmp_path)
    scorer = root / "arenas" / "demo-v1" / "scorer.py"
    p = root / "framework" / "scoring" / "helpers.py"
    lf = p.read_bytes().replace(b"\r\n", b"\n")
    p.write_bytes(lf)
    before = scorer_code.scorer_code_sha256(scorer, root=root)
    p.write_bytes(lf.replace(b"\n", b"\r\n"))
    assert scorer_code.scorer_code_sha256(scorer, root=root) == before


@pytest.mark.skipif(IN_PUBLIC_MIRROR and not (REPO / "arenas" / "pdf-reference-parsing-v1").is_dir(),
                    reason="pdf-reference-parsing-v1 (private arena) is not in the public mirror -- NOT verified here")
def test_new_records_carry_the_closure_digest():
    """The runner's own instrument block names the closure, not just scorer.py (fails before d-18e1ab)."""
    arena_dir = REPO / "arenas" / "pdf-reference-parsing-v1"
    scorer = runner._import_arena_module(arena_dir, "scorer")
    inst = runner._build_instrument(scorer, "pdf-reference-parsing-v1", {"x": 1}, {"y": 2})
    assert inst["scorer_code_sha256"] == scorer_code.scorer_code_sha256(scorer.__file__)
    files = scorer_code.scorer_code_files(scorer.__file__)
    assert "framework/scoring/references.py" in files, sorted(files)
    # scorer_sha256 keeps its documented meaning (scorer.py bytes) so stored records stay comparable.
    assert inst["scorer_sha256"] == runner._file_sha256(scorer.__file__)


def _all_scorers() -> list[Path]:
    return sorted(p for p in (REPO / "arenas").glob("*/scorer.py") if p.parent.name != "_archive")


@pytest.mark.parametrize("scorer_path", _all_scorers(), ids=lambda p: p.parent.name)
def test_static_closure_covers_every_module_the_scorer_actually_loads(scorer_path):
    """Two-sided: import each real scorer and check every repository module it pulled into
    sys.modules (outside the runner's own framework code) is in the static closure."""
    files = scorer_code.scorer_code_files(scorer_path)
    assert f"arenas/{scorer_path.parent.name}/scorer.py" in files
    before = set(sys.modules)
    path_before = list(sys.path)
    try:
        runner._import_arena_module(scorer_path.parent, "scorer")
    except Exception as exc:  # noqa: BLE001 -- an arena that cannot import has nothing loaded to check
        pytest.skip(f"scorer does not import here: {type(exc).__name__}: {exc}")
    finally:
        # An arena scorer may sys.path.insert its own dir (pdf-text-fidelity-v1 has a regular `tools`
        # package); left in place it shadows the repo's `tools` namespace package for every later test
        # (test_trivial_answer_floor then fails "No module named 'tools.ma_human_coded'" in file order).
        sys.path[:] = path_before
    missing = []
    for name in set(sys.modules) - before:
        f = getattr(sys.modules[name], "__file__", None)
        if not f:
            continue
        try:
            rel = Path(f).resolve().relative_to(REPO).as_posix()
        except ValueError:
            continue
        if rel.startswith(("arenas/", "framework/scoring/")) and rel not in files:
            missing.append(rel)
    assert not missing, f"{scorer_path.parent.name}: loaded but not hashed: {sorted(missing)}"


def test_a_v15_record_must_carry_the_closure_digest_and_an_older_one_need_not():
    import json

    from jsonschema import Draft202012Validator
    schema = json.loads((REPO / "framework/contract/schemas/run_record.schema.json").read_text(encoding="utf-8"))
    sub = {"allOf": schema["allOf"], "properties": {"instrument": schema["properties"]["instrument"]}}
    v = Draft202012Validator(sub)

    def missing_digest(rec):
        return any("scorer_code_sha256" in e.message for e in v.iter_errors(rec))
    inst = {"formula_id": "f", "scorer_sha256": "a" * 64}
    assert missing_digest({"schema_version": 15, "instrument": inst}), "v15 without the digest accepted"
    assert not missing_digest({"schema_version": 15, "instrument": {**inst, "scorer_code_sha256": "b" * 64}})
    assert not missing_digest({"schema_version": 14, "instrument": inst})


def test_the_closure_check_leaves_sys_path_as_it_found_it():
    """QA 2026-11-25: importing pdf-text-fidelity-v1's scorer left its dir on sys.path, whose `tools`
    package then shadowed the repo's `tools` namespace package for every later test."""
    scorer = REPO / "arenas" / "pdf-text-fidelity-v1" / "scorer.py"
    if not scorer.is_file():
        pytest.skip("pdf-text-fidelity-v1 is not in this checkout -- NOT verified here")
    before = list(sys.path)
    try:
        test_static_closure_covers_every_module_the_scorer_actually_loads(scorer)
    except pytest.skip.Exception:
        pass
    assert sys.path == before, [p for p in sys.path if p not in before]


def test_a_text_route_siblings_digest_moves_with_its_parents_scorer(tmp_path):
    """A sibling's scorer.py loads its parent's scorer BY PATH (text_route_arena.parent_module),
    so no import names it; the closure must still reach it (cohere-grant QA 2026-11-27).
    Two-sided: an arena that is not a sibling does not pick up the parent."""
    root = _tree(tmp_path)
    # Declared the way a real sibling declares it (arena.yaml text_route_of); no import of
    # framework.text_route_arena, which the public mirror does not ship (review 2026-11-27).
    sib, parent = "demo-text-v1", "demo-pdf-v1"
    for name, body in ((parent, "from arenas.family import W\n"),
                       (sib, "from framework import text_route_arena as _t\n")):
        d = root / "arenas" / name
        d.mkdir(parents=True)
        (d / "scorer.py").write_text(body, encoding="utf-8")
    (root / "arenas" / sib / "arena.yaml").write_text(f"arena_id: {sib}\ntext_route_of: {parent}\n", encoding="utf-8")
    shim = root / "arenas" / sib / "scorer.py"
    files = scorer_code.scorer_code_files(shim, root=root)
    assert f"arenas/{parent}/scorer.py" in files and "arenas/family.py" in files
    before = scorer_code.scorer_code_sha256(shim, root=root)
    with open(root / "arenas" / parent / "scorer.py", "a", encoding="utf-8") as fh:
        fh.write("\n# changed\n")
    assert scorer_code.scorer_code_sha256(shim, root=root) != before
    demo = scorer_code.scorer_code_files(root / "arenas" / "demo-v1" / "scorer.py", root=root)
    assert f"arenas/{parent}/scorer.py" not in demo
