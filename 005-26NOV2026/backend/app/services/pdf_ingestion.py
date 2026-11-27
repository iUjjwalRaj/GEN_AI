"""PDF document ingestion and text cleaning using PyMuPDF."""

import re
from pathlib import Path
import pymupdf

from app.logging_config import get_logger
from app.models.schemas import DocumentPage

logger = get_logger(__name__)

_HEADER_FOOTER_PATTERNS = [
    re.compile(r"^APEX MANUFACTURING INDUSTRIES\s*\|\s*[A-Z0-9-]+\s*$", re.MULTILINE),
    re.compile(r"^[^\n]+\|\s*Page\s+\d+\s+of\s+\d+\s*$", re.MULTILINE),
]


def clean_extracted_text(raw_text: str) -> str:
    """Clean extracted PDF text while preserving paragraph structure."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    for pattern in _HEADER_FOOTER_PATTERNS:
        text = pattern.sub("", text)

    # Collapse spaces/tabs within lines, preserve newlines
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    # Collapse 3+ consecutive newlines to double newline (paragraph boundary)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_doc_id(filename: str, subject: str | None = None) -> str:
    """Derive canonical document ID from PDF subject metadata or filename."""
    if subject and subject.strip():
        return subject.strip()
    stem = Path(filename).stem
    return stem.split("_")[0] if "_" in stem else stem


def ingest_pdf(pdf_path: Path) -> list[DocumentPage]:
    """Extract and clean text from a single PDF, preserving page numbers and metadata."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    pages: list[DocumentPage] = []
    with pymupdf.open(pdf_path) as doc:
        meta = doc.metadata or {}
        doc_id = extract_doc_id(pdf_path.name, meta.get("subject"))
        title = (meta.get("title") or pdf_path.stem).strip()

        for page_idx in range(len(doc)):
            page = doc[page_idx]
            raw_text = page.get_text("text")
            cleaned = clean_extracted_text(raw_text)
            if not cleaned:
                continue

            pages.append(
                DocumentPage(
                    doc_id=doc_id,
                    source_file=pdf_path.name,
                    title=title,
                    page_number=page_idx + 1,
                    text=cleaned,
                    metadata={
                        "author": meta.get("author", ""),
                        "total_pages": len(doc),
                    },
                )
            )

    logger.info(
        "Ingested PDF",
        extra={"extra_fields": {"file": pdf_path.name, "pages": len(pages), "doc_id": doc_id}},
    )
    return pages


def ingest_directory(corpus_dir: Path) -> list[DocumentPage]:
    """Ingest all PDFs in a directory in deterministic sorted order."""
    if not corpus_dir.exists():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")

    pdf_files = sorted(corpus_dir.glob("*.pdf"))
    all_pages: list[DocumentPage] = []
    for pdf_path in pdf_files:
        all_pages.extend(ingest_pdf(pdf_path))
    return all_pages
