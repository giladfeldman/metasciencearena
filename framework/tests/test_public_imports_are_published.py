"""Every framework module a PUBLISHED module imports is itself published.

Class (found 2026-11-13, /ship mirror --verify-tests): `framework/runner.py` imports
`framework.pass_bars`, but `pass_bars.py` named five unlisted arenas, so the manifest's
"names an unlisted arena" rule silently dropped it. The public package's runner then failed
to import, and 25 mirrored test files errored at collection. Any published module can hit
the same mechanism: a sibling it imports is dropped by a manifest rule (NEVER_PUBLISH, a
private import, a private test list, an unlisted-arena name). This checks the whole
published import graph, not only pass_bars.

Depth (release review 2026-11-27): the check read only the first name under `framework`
(`framework.attacks.degenerate` -> `attacks`), so a published `framework/attacks/library.py`
importing an UNpublished `framework/attacks/degenerate.py` passed. Every dotted level is now
resolved. An import guarded by `try: ... except ImportError` is a deliberate optional
dependency (the stats-extraction tests' `_corpora` fallback) and is not counted.
"""
from __future__ import annotations

import ast
from pathlib import Path

from framework import publish
from framework.tests._withheld import withheld

ROOT = Path(__file__).resolve().parents[2]


_IMPORT_ERRORS = {"ImportError", "ModuleNotFoundError", "Exception", "BaseException"}


def _guarded(tree: ast.AST) -> set[int]:
    """ids of import nodes inside a `try` whose handlers catch an import failure."""
    out: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            names = set()
            for h in node.handlers:
                t = h.type
                if t is None:
                    names.add("BaseException")
                for e in (t.elts if isinstance(t, ast.Tuple) else [t] if t is not None else []):
                    if isinstance(e, ast.Name):
                        names.add(e.id)
            if names & _IMPORT_ERRORS:
                for stmt in node.body:
                    out.update(id(n) for n in ast.walk(stmt) if isinstance(n, (ast.Import, ast.ImportFrom)))
    return out


def _framework_imports(path: Path) -> set[str]:
    """Dotted framework module names a file imports (every level: framework.a.b -> 'a.b'),
    plus `from framework.a import b` as 'a.b' (b may be a module or a name; only an existing
    file counts). Guarded imports are left out."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    guarded = _guarded(tree)
    out: set[str] = set()
    for node in ast.walk(tree):
        if id(node) in guarded:
            continue
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            parts = node.module.split(".")
            if parts[0] != "framework":
                continue
            base = ".".join(parts[1:])
            if base:
                out.add(base)
            out.update(f"{base}.{a.name}" if base else a.name for a in node.names)
        elif isinstance(node, ast.Import):
            for a in node.names:
                parts = a.name.split(".")
                if parts[0] == "framework" and len(parts) >= 2:
                    out.add(".".join(parts[1:]))
    return out


def _missing(manifest: set[str]) -> list[tuple[str, str]]:
    missing = []
    for rel in sorted(manifest):
        if not rel.endswith(".py"):
            continue
        for mod in _framework_imports(ROOT / rel):
            path = "framework/" + mod.replace(".", "/")
            as_file, as_pkg = f"{path}.py", f"{path}/__init__.py"
            exists = (ROOT / as_file).is_file() or (ROOT / as_pkg).is_file()
            if exists and as_file not in manifest and as_pkg not in manifest:
                missing.append((rel, mod))
    return missing


def test_every_framework_module_a_published_file_imports_is_published():
    manifest = {p.as_posix() for p in publish.public_manifest(ROOT)}
    assert "framework/runner.py" in manifest  # the check is about a real published graph
    missing = _missing(manifest)
    assert not missing, ("published files import framework modules the manifest drops "
                         f"(the public package cannot import them): {missing[:10]}")


def test_the_check_catches_a_dropped_import():
    """Control: drop pass_bars from the manifest and the check must report runner.py."""
    manifest = {p.as_posix() for p in publish.public_manifest(ROOT)} - {"framework/pass_bars.py"}
    assert ("framework/runner.py", "pass_bars") in _missing(manifest)


def test_the_check_reads_submodules_and_skips_guarded_imports(tmp_path):
    """Control for the depth fix: a submodule import is resolved to its own file, and an
    import inside `try/except ImportError` is optional."""
    f = tmp_path / "m.py"
    f.write_text("\n".join(["from framework.attacks import degenerate", "import framework.attacks.library",
                            "try:", "    from framework.tests._optional_dummy import x", "except ImportError:",
                            "    x = None", ""]), encoding="utf-8")
    got = _framework_imports(f)
    assert {"attacks", "attacks.degenerate", "attacks.library"} <= got
    assert not any(m.startswith("tests") for m in got), got


def test_the_check_covers_published_test_files_of_a_held_back_package():
    """Control (release review 2026-12-02): a merge after QA added framework/tests/
    test_heldout_attacks.py, which imports the held-back attacks package, and the regenerated
    manifest published it. The check must read published TEST files too, not only modules:
    put that test back in the manifest and the check must name it."""
    if publish.IN_PUBLIC_MIRROR and not (ROOT / "framework/tests/test_heldout_attacks.py").is_file():
        import pytest
        pytest.skip("its control file test_heldout_attacks.py is not published - private checkout only")
    manifest = {p.as_posix() for p in publish.public_manifest(ROOT)}
    assert "framework/tests/test_heldout_attacks.py" not in manifest
    withheld(ROOT / "framework" / "tests" / "test_heldout_attacks.py", "the held-back test it reads")
    got = _missing(manifest | {"framework/tests/test_heldout_attacks.py"})
    assert ("framework/tests/test_heldout_attacks.py", "attacks.heldout") in got, got
