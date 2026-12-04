"""Load a module from the repository's `tools/` tree by file path.

The repository's `tools/` is a namespace package (no __init__.py). Five PDF arenas and
stats-from-pdf hold a regular `tools` package of their own, and a regular package beats a
namespace package wherever it sits on sys.path; several arena modules leave their folder on
sys.path. So `import tools.<x>` from an arena's runtime module can resolve to another arena's
package (framework/tests/test_import_shadowing.py). Runtime modules load repository tools here
instead, under a name no arena folder can shadow.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
_PREFIX = "_sciencearena_repo_tools"


def _package(rel_dir: str) -> str:
    """Register `tools/<rel_dir>` as a package under a private name; return that name."""
    name = f"{_PREFIX}.{rel_dir.replace('/', '.')}"
    if name in sys.modules:
        return name
    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        sub = ".".join(parts[:i])
        if sub in sys.modules:
            continue
        pkg = ModuleType(sub)
        where = ROOT / "tools" / Path(*parts[1:i]) if i > 1 else ROOT / "tools"
        pkg.__path__ = [str(where)]
        pkg.__package__ = sub
        sys.modules[sub] = pkg
    return name


def load_tools_module(rel_dir: str, module: str) -> ModuleType:
    """`load_tools_module("<pkg>", "<module>")` is tools/<pkg>/<module>.py, with its relative
    imports (`from . import x`) resolved inside the same folder."""
    pkg = _package(rel_dir)
    full = f"{pkg}.{module}"
    if full in sys.modules:
        return sys.modules[full]
    path = ROOT / "tools" / rel_dir / f"{module}.py"
    spec = importlib.util.spec_from_file_location(full, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        del sys.modules[full]
        raise
    return mod
