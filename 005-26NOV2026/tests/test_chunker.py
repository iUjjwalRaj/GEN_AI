"""Unit tests for recursive text chunking with overlap."""

import pytest
from app.models.schemas import DocumentPage
from app.services.chunker import RecursiveTextChunker


def test_chunker_validates_params():
    with pytest.raises(ValueError):
        RecursiveTextChunker(chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        RecursiveTextChunker(chunk_size=100, chunk_overlap=100)


def test_chunker_preserves_metadata_and_overlap():
    long_text = "\n\n".join(
        [f"Paragraph {i}: Inspect bearing temperature and vibration limits carefully." for i in range(1, 15)]
    )
    page = DocumentPage(
        doc_id="APEX-SOP-101",
        source_file="APEX-SOP-101_CNC_Spindle_Maintenance.pdf",
        title="CNC Spindle Maintenance",
        page_number=2,
        text=long_text,
    )
    chunker = RecursiveTextChunker(chunk_size=220, chunk_overlap=50)
    chunks = chunker.chunk_pages([page])

    assert len(chunks) > 1
    for idx, c in enumerate(chunks):
        assert c.doc_id == "APEX-SOP-101"
        assert c.page_number == 2
        assert c.chunk_index == idx
        assert c.chunk_id == f"APEX-SOP-101_p2_c{idx}"
        assert len(c.text) <= 260  # within chunk_size + overlap tolerance
