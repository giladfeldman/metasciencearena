"""A "not in the public mirror" skip must fire ONLY in the public mirror.

/ship review + Sonnet consult 2026-11-25 (docs/consults/2026-11-25-mirror-test-list/): a skip
gated on "is the asset here?" turns a red test into a silent skip in the PRIVATE repo the day
that asset is renamed, deleted or not linked into a fresh clone. Gate it on
`framework.publish.IN_PUBLIC_MIRROR and not <asset>` instead, so privately it fails loudly.

PARTIAL GATE: it sees only `pytest.mark.skipif(...)` calls whose reason is a literal, f-string or
"+" join containing the phrase. It is blind to an imperative `pytest.skip("...")` (e.g.
test_cli_session_log.py) and to a reason passed as a variable (test_prompts.py); both in d-db9bc4.

KNOWN holds the older skips that predate this rule (count per file). It is a ratchet: a file
may go down, never up, and no new file may appear. Clearing it is debt d-db9bc4.
"""
from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MARK = "not in the public mirror"

KNOWN: dict[str, int] = {
    "framework/pdfforge/tests/test_consult_2026_10_17.py": 1,
    "framework/tests/test_container_live.py": 1,
    "framework/tests/test_contrib_intake.py": 1,
    "framework/tests/test_contributions.py": 1,
    "framework/tests/test_data_tiers.py": 1,
    "framework/tests/test_parity_checks_current_version.py": 1,
    "framework/tests/test_publication_contract.py": 2,
    "framework/tests/test_site_reproduce_commands.py": 1,
    "players/adapters/tests/test_anthropic_api.py": 2,
    "players/adapters/tests/test_docpluck_tables_caption_status.py": 1,
    "players/adapters/tests/test_human_replay.py": 2,
    "players/adapters/tests/test_markdown_projection.py": 1,
    "players/adapters/tests/test_marker_worker_json.py": 1,
    "players/adapters/tests/test_timeout.py": 1,
    "players/adapters/tests/test_tool_worker_egress.py": 2,
}


def _reason_text(node: ast.AST) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(_reason_text(v) for v in node.values)
    if isinstance(node, ast.BinOp):
        return _reason_text(node.left) + _reason_text(node.right)
    return ""


def _gated(cond: ast.AST) -> bool:
    return (isinstance(cond, ast.BoolOp) and isinstance(cond.op, ast.And)
            and isinstance(cond.values[0], ast.Name) and cond.values[0].id == "IN_PUBLIC_MIRROR") \
        or (isinstance(cond, ast.Name) and cond.id == "IN_PUBLIC_MIRROR")


def ungated_mirror_skips(root: Path = REPO) -> Counter:
    found: Counter = Counter()
    for top in ("framework", "arenas", "players"):
        for path in (root / top).rglob("test_*.py"):
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "skipif" and node.args):
                    continue
                reason = next((k.value for k in node.keywords if k.arg == "reason"), None)
                if reason is None and len(node.args) > 1:
                    reason = node.args[1]
                if reason is not None and MARK in _reason_text(reason) and not _gated(node.args[0]):
                    found[path.relative_to(root).as_posix()] += 1
    return found


def test_no_new_mirror_skip_can_fire_in_the_private_repo():
    found = ungated_mirror_skips()
    grown = {f: (n, KNOWN.get(f, 0)) for f, n in found.items() if n > KNOWN.get(f, 0)}
    assert not grown, (
        "a 'not in the public mirror' skip is gated on the asset alone; write "
        "`skipif(IN_PUBLIC_MIRROR and not <asset>, ...)` (from framework.publish): "
        + ", ".join(f"{f} has {n}, allowed {k}" for f, (n, k) in sorted(grown.items())))


def test_the_scanner_sees_an_ungated_skip(tmp_path):
    """Non-vacuity: a planted ungated skip is counted, a gated one is not."""
    d = tmp_path / "framework" / "tests"
    d.mkdir(parents=True)
    (d / "test_planted.py").write_text(
        "import pytest\nfrom pathlib import Path\nIN_PUBLIC_MIRROR = False\n"
        "@pytest.mark.skipif(not Path('x').is_file(), reason='x is not in the public mirror -- NOT verified here')\n"
        "def test_a(): pass\n"
        "@pytest.mark.skipif(IN_PUBLIC_MIRROR and not Path('x').is_file(), reason='x is not in the public mirror')\n"
        "def test_b(): pass\n", encoding="utf-8")
    assert ungated_mirror_skips(tmp_path) == Counter({"framework/tests/test_planted.py": 1})
