"""The code that computes a score: the scorer file and every repository module it reaches (d-18e1ab).

`instrument.scorer_sha256` hashes `scorer.py` alone. A score also depends on what the scorer
imports: `framework/scoring/references.py` changed in review-2 of S1 (2026-09-30) and every
pdf-reference record kept the same scorer_sha256, so two records computed by different code read
as the same instrument. `scorer_code_sha256` (run-record schema v15) closes that gap for NEW
records; stored records are not touched.

The closure is static and over-inclusive on purpose (a hash that changes too often costs a
comparison; one that misses a file publishes two formulas as one):

  * `import framework.x` / `from arenas.y import z` resolve to repository files (the package
    `__init__.py` files on the way are included, because importing `a.b` runs `a/__init__.py`);
  * a BARE import (`import _normalize`, `from manuscript_review_common import ...`) resolves
    against the importing file's own directory and the `arenas/` root, which is where scorers put
    themselves on `sys.path`;
  * a string constant naming a file that exists beside the importing file (`ARENA_DIR /
    "r_runner.py"`, a `.R` harvest script) is included, because a module loaded by path or a data
    file read at scoring time is part of the scorer as much as an import is.

Each file is hashed with CRLF normalised to LF, so the value identifies content on every platform
(the lesson of `provenance.prompt_template_sha256`, 2026-08-19). The digest is the sha256 of the
canonical JSON of {repo-relative posix path: file sha256}.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
#: Top-level repository packages whose dotted imports are followed.
LOCAL_PACKAGES = ("framework", "players", "arenas")


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _dotted(name: str, root: Path) -> Path | None:
    parts = name.split(".")
    if not parts or parts[0] not in LOCAL_PACKAGES:
        return None
    base = root.joinpath(*parts)
    for cand in (base.with_suffix(".py"), base / "__init__.py"):
        if cand.is_file():
            return cand
    return None


def _bare(name: str, dirs: list[Path]) -> Path | None:
    top = name.split(".")[0]
    if not top:
        return None
    for d in dirs:
        for cand in (d / f"{top}.py", d / top / "__init__.py"):
            if cand.is_file():
                return cand
    return None


def _text_route_parent_scorer(rel: Path, root: Path) -> Path | None:
    """`arenas/<parent>/scorer.py` when `rel` is a text-route sibling's `arenas/<sibling>/scorer.py`.

    Read from the sibling's own arena.yaml (`text_route_of`, which test_text_route_arenas ties to
    framework.text_route_arena.SIBLINGS), never by importing that module: this file is mirrored
    publicly and text_route_arena is not, so an import here crashed every call there (review
    2026-11-27). No arena.yaml or no key: not a sibling."""
    if len(rel.parts) != 3 or rel.parts[0] != "arenas" or rel.parts[2] != "scorer.py":
        return None
    manifest = root / "arenas" / rel.parts[1] / "arena.yaml"
    if not manifest.is_file():
        return None
    import yaml
    parent = (yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}).get("text_route_of")
    cand = root / "arenas" / str(parent) / "scorer.py" if parent else None
    return cand.resolve() if cand is not None and cand.is_file() else None


def scorer_code_files(scorer_file: str | Path, *, root: Path = REPO_ROOT) -> dict[str, str]:
    """{repo-relative posix path: content sha256} for the scorer and everything it reaches."""
    root = Path(root).resolve()
    arenas_root = root / "arenas"
    files: dict[str, str] = {}
    todo = [Path(scorer_file).resolve()]
    while todo:
        f = todo.pop()
        try:
            rel = f.relative_to(root)
        except ValueError:
            continue  # outside the repository: an installed package, versioned elsewhere
        key = rel.as_posix()
        if key in files or not f.is_file():
            continue
        files[key] = _file_sha(f)
        # A text-route sibling's scorer.py is a shim that loads its PARENT's scorer by path
        # (framework/text_route_arena.parent_module), which no import statement names.
        parent = _text_route_parent_scorer(rel, root)
        if parent is not None:
            todo.append(parent)
        for i in range(1, len(rel.parts) - 1):
            init = root.joinpath(*rel.parts[:i], "__init__.py")
            if init.is_file():
                todo.append(init)
        if f.suffix != ".py":
            continue
        try:
            tree = ast.parse(f.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError, OSError):
            continue
        here = f.parent
        bare_dirs = [here, arenas_root]
        pkg = list(rel.with_suffix("").parts[:-1])
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
                level = 0
            elif isinstance(node, ast.ImportFrom):
                level = node.level
                mod = node.module or ""
                if level:
                    base = pkg[: max(len(pkg) - (level - 1), 0)]
                    mod = ".".join([*base, *([mod] if mod else [])])
                names = [mod, *(f"{mod}.{a.name}" for a in node.names)] if mod else []
            elif (isinstance(node, ast.Constant) and isinstance(node.value, str)
                  and 0 < len(node.value) < 200 and "\n" not in node.value):
                # A file named beside this one (loaded by path, or read as data).
                try:
                    cand = (here / node.value)
                    if cand.is_file() and cand.resolve().parent == here.resolve():
                        todo.append(cand.resolve())
                except (OSError, ValueError):
                    pass
                continue
            else:
                continue
            for n in names:
                hit = _dotted(n, root) or (None if level else _bare(n, bare_dirs))
                if hit:
                    todo.append(hit.resolve())
    return dict(sorted(files.items()))


def digest(files: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def scorer_code_sha256(scorer_file: str | Path | None, *, root: Path = REPO_ROOT) -> str | None:
    """The digest of `scorer_code_files`, or None when there is no scorer file to read."""
    if not scorer_file or not Path(scorer_file).is_file():
        return None
    return digest(scorer_code_files(scorer_file, root=root))
