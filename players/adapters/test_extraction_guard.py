"""d-6b83c5: an empty or failed text extraction is refused, never scored as a document without content.

One test per path that hands extracted text to a checker or scorer (the class, not only the
reported docpluck case): stats_pipeline's four Python extractors, docpluck_library (raw and
normalized text, and docpluck's in-band "ERROR:" string), docpluck_sections, and the R
pipeline's statcheck_pdf and metacheck modes. effectcheck's own extract_document already
refuses empty text (effectcheck::extract_document, "An empty extraction is a failure").
"""
from __future__ import annotations

import base64
import io
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from players.adapters._extraction_guard import EmptyExtraction, require_text

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("bad", [None, "", "   \n\f ", "ERROR: pdftotext failed with code 1"])
def test_require_text_refuses_empty_and_inband_error(bad):
    with pytest.raises(EmptyExtraction):
        require_text(bad, tool="x")


def test_require_text_passes_real_text_unchanged():
    assert require_text("t(20) = 2.1, p = .048", tool="x") == "t(20) = 2.1, p = .048"


@pytest.mark.parametrize("extractor", ["pypdf", "pdftotext", "grobid", "docpluck"])
@pytest.mark.parametrize("empty", ["", "  \n ", "ERROR: x"])
def test_stats_pipeline_refuses_empty_text_for_every_extractor(extractor, empty, tmp_path):
    from players.adapters.stats_pipeline import StatsPipelineAdapter
    a = object.__new__(StatsPipelineAdapter)
    a.extractor = extractor
    a._raw_text = lambda pdf, path: empty
    with pytest.raises(EmptyExtraction):
        a._text(b"%PDF", tmp_path / "p.pdf")


def test_stats_pipeline_keeps_real_text(tmp_path):
    from players.adapters.stats_pipeline import StatsPipelineAdapter
    a = object.__new__(StatsPipelineAdapter)
    a.extractor = "pypdf"
    a._raw_text = lambda pdf, path: "F(1, 20) = 4.2, p = .05"
    assert a._text(b"%PDF", tmp_path / "p.pdf") == "F(1, 20) = 4.2, p = .05"


class _FakeDP:
    def __init__(self, raw, normalized):
        self.raw, self.normalized = raw, normalized
        self.extract_pdf_layout = None

    def extract_pdf(self, b):
        return self.raw, "pdftotext"

    def normalize_text(self, text, level, layout=None):
        return self.normalized, SimpleNamespace(footnote_texts=())


def _docpluck_adapter(dp):
    from players.adapters.docpluck_library import DocpluckLibraryAdapter
    a = object.__new__(DocpluckLibraryAdapter)
    a.docpluck_level = "academic"
    a._level = "academic"
    a._dp = dp
    return a


@pytest.mark.parametrize("raw,normalized", [
    ("ERROR: pdftotext failed with code 1", "ERROR: pdftotext failed with code 1"),  # in-band failure
    ("", ""),                                                                        # empty raw
    ("Results: t(20) = 2.1", "   "),                                                 # normalizer emptied it (T0 case)
])
def test_docpluck_library_refuses_failed_or_emptied_text(raw, normalized):
    a = _docpluck_adapter(_FakeDP(raw, normalized))
    with pytest.raises(EmptyExtraction):
        a._extract(b"%PDF")


def test_docpluck_library_keeps_real_text():
    a = _docpluck_adapter(_FakeDP("Results: t(20) = 2.1", "Results: t(20) = 2.1"))
    assert a._extract(b"%PDF")["full_text"] == "Results: t(20) = 2.1"


def test_docpluck_sections_refuses_empty_document():
    from players.adapters.docpluck_sections import DocpluckSectionsAdapter
    a = object.__new__(DocpluckSectionsAdapter)
    a._label_map = {}
    a._dp = SimpleNamespace(extract_sections=lambda file_bytes: SimpleNamespace(sections=[], normalized_text=""))
    with pytest.raises(EmptyExtraction):
        a._extract(b"%PDF")


def _blank_pdf(path: Path) -> None:
    import pypdf
    w = pypdf.PdfWriter()
    w.add_blank_page(width=612, height=792)
    buf = io.BytesIO()
    w.write(buf)
    path.write_bytes(buf.getvalue())


def _rscript():
    from framework.player_adapter import resolve_rscript_binary  # the resolver the adapter uses
    return resolve_rscript_binary(None)


def test_r_statcheck_pdf_refuses_a_blank_pdf(tmp_path):
    try:
        rscript = _rscript()
    except Exception as e:  # pragma: no cover - machine without R
        pytest.skip(f"Rscript unavailable: {e}")
    probe = subprocess.run([rscript, "-e", "library(statcheck); library(pdftools)"], capture_output=True)
    if probe.returncode != 0:
        pytest.skip("statcheck/pdftools not installed")
    pdf = tmp_path / "blank.pdf"
    _blank_pdf(pdf)
    r = subprocess.run([rscript, str(REPO / "players/adapters/stats_pipeline.R")],
                       input=json.dumps({"mode": "statcheck_pdf", "pdf_path": str(pdf).replace("\\", "/")}),
                       capture_output=True, text=True, encoding="utf-8", timeout=300)
    assert r.returncode != 0, f"blank PDF was scored, not refused: {r.stdout[:300]}"
    assert "empty text" in r.stderr


def test_r_metacheck_guard_reads_the_paper_text_table():
    """PARTIAL GATE (source check only; running metacheck mode needs a live GROBID). The metacheck guard tests paper$text$text, the field metacheck's read() fills (checked on
    metacheck 0.3.3.12's demos/to_err_is_human.xml: 37 rows, columns text/text_id/...)."""
    src = (REPO / "players/adapters/stats_pipeline.R").read_text(encoding="utf-8")
    assert "txt <- txt[!is.na(txt)]" in src and "!any(nzchar(trimws(txt)))" in src
