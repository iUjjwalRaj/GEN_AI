"""Unit tests for PyMuPDF PDF ingestion and text cleaning."""

from pathlib import Path
from app.services.pdf_ingestion import clean_extracted_text, ingest_directory, ingest_pdf


def test_clean_extracted_text_removes_headers_and_normalizes():
    raw = (
        "APEX MANUFACTURING INDUSTRIES  |  APEX-SOP-101\n"
        "Spindle   speed   is 24,000 RPM.\n\n\n\n"
        "Check chiller   flow.\n"
        "APEX-SOP-101_CNC_Spindle_Maintenance.pdf   |   Page 1 of 3\n"
    )
    cleaned = clean_extracted_text(raw)
    assert "APEX MANUFACTURING INDUSTRIES" not in cleaned
    assert "Page 1 of 3" not in cleaned
    assert "Spindle speed is 24,000 RPM." in cleaned
    assert "\n\n\n" not in cleaned


def test_ingest_generated_corpus():
    corpus_dir = Path(__file__).resolve().parents[1] / "data" / "corpus_pdfs"
    pages = ingest_directory(corpus_dir)
    assert len(pages) == 15  # 5 PDFs x 3 pages each
    doc_ids = {p.doc_id for p in pages}
    assert doc_ids == {
        "APEX-SOP-101",
        "APEX-MAN-204",
        "APEX-SAF-309",
        "APEX-QLT-412",
        "APEX-PLC-505",
    }
    for p in pages:
        assert p.page_number >= 1
        assert len(p.text) > 100
        assert p.source_file.endswith(".pdf")
