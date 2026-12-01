"""An alias font copy carries the pinned head.modified, whenever and however often it is rebuilt (d-c007d2).

fontTools stamps a saved font with the current time unless told not to. The alias copies live in
the system temp folder, so each time Windows cleared it the next build re-stamped them, and 38
public PDFs changed by that one header field while text, gold and layout stayed the same
(root-caused 2026-11-27). The cache file name carries the stamp, so a copy written before the
pin is never reused (d-44a31a).
"""
from __future__ import annotations

import tempfile

import pytest

pytest.importorskip("fontTools")
from fontTools.ttLib import TTFont  # noqa: E402

from framework.pdfforge import render  # noqa: E402

BASE = "STIXTwoText-Regular.ttf"

# The public mirror does not publish the font files (framework/pdfforge/fonts/); there the
# render path raises FileNotFoundError naming the font, and these tests skip, naming it too.
# Skip only where the whole fonts folder is absent (the mirror). A checkout that has the
# folder but lost this face fails below instead of skipping.
pytestmark = pytest.mark.skipif(
    not render.FONT_DIR.is_dir(),
    reason=f"needs {render.FONT_DIR.as_posix()}/{BASE}, absent from this checkout "
           "(the public mirror does not publish the pdfforge fonts)")


def test_the_base_face_is_present_wherever_the_fonts_folder_is():
    assert (render.FONT_DIR / BASE).is_file(), (render.FONT_DIR / BASE).as_posix()


def _build(monkeypatch, tmp_path, alias: str):
    tmp_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return render._renamed_copy(alias, BASE)


def test_a_pinned_alias_is_stamped_with_its_published_time_on_every_rebuild(monkeypatch, tmp_path):
    alias = "PF/LieF03"
    ps = render.alias_ps_name(alias)
    assert ps in render._ALIAS_MODIFIED
    first = _build(monkeypatch, tmp_path / "a", alias)
    second = _build(monkeypatch, tmp_path / "b", alias)   # a cleared temp folder: built afresh
    assert TTFont(str(first))["head"].modified == render._ALIAS_MODIFIED[ps]
    assert first.read_bytes() == second.read_bytes()


def test_an_unpinned_alias_keeps_the_committed_faces_own_stamp(monkeypatch, tmp_path):
    alias = "PF/NotPinned99"
    assert render.alias_ps_name(alias) not in render._ALIAS_MODIFIED
    out = _build(monkeypatch, tmp_path, alias)
    assert TTFont(str(out))["head"].modified == TTFont(str(render.FONT_DIR / BASE))["head"].modified


def test_a_copy_saved_before_the_pin_is_not_reused(monkeypatch, tmp_path):
    alias = "PF/LieF03"
    ps = render.alias_ps_name(alias)
    stale = tmp_path / "pdfforge_font_aliases" / f"{ps}__{BASE}"   # the pre-pin cache name
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"not a font")
    out = _build(monkeypatch, tmp_path, alias)
    assert out != stale and TTFont(str(out))["head"].modified == render._ALIAS_MODIFIED[ps]
