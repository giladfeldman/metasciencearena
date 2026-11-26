"""Every framework module a PUBLISHED module imports is itself published.

Class (found 2026-11-13, /ship mirror --verify-tests): `framework/runner.py` imports
`framework.pass_bars`, but `pass_bars.py` named five unlisted arenas, so the manifest's
"names an unlisted arena" rule silently dropped it. The public package's runner then failed
to import, and 25 mirrored test files errored at collection. Any published module can hit
the same mechanism: a sibling it imports is dropped by a manifest rule (NEVER_PUBLISH, a
private import, a private test list, an unlisted-arena name). This checks the whole
published import graph, not only pass_bars.
"""
from __future__ import annotations

import ast
from pathlib import Path

from framework import publish

ROOT = Path(__file__).resolve().parents[2]


def _framework_imports(path: Path) -> set[str]:
    """Top-level framework module names a file imports (framework.X / from framework import X)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            parts = node.module.split(".")
            if parts[0] != "framework":
                continue
            if len(parts) >= 2:
                out.add(parts[1])
            else:
                out.update(a.name for a in node.names)
        elif isinstance(node, ast.Import):
            for a in node.names:
                parts = a.name.split(".")
                if parts[0] == "framework" and len(parts) >= 2:
                    out.add(parts[1])
    return out


def _missing(manifest: set[str]) -> list[tuple[str, str]]:
    missing = []
    for rel in sorted(manifest):
        if not rel.endswith(".py"):
            continue
        for mod in _framework_imports(ROOT / rel):
            as_file, as_pkg = f"framework/{mod}.py", f"framework/{mod}/__init__.py"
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
