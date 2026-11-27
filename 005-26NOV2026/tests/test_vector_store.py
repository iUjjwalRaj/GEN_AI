"""Unit tests for ChromaDB vector store and retrieval."""

from pathlib import Path
from app.models.schemas import TextChunk
from app.services.vector_store import VectorStoreService


class DummyEmbedder:
    """Deterministic lightweight embedder for fast isolated unit tests."""

    def _vec(self, text: str) -> list[float]:
        lower = text.lower()
        return [
            1.0 if "spindle" in lower or "vibration" in lower else 0.0,
            1.0 if "hydraulic" in lower or "pressure" in lower else 0.0,
            1.0 if "lockout" in lower or "loto" in lower else 0.0,
            0.1,
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def test_vector_store_upsert_and_query(tmp_path: Path):
    store = VectorStoreService(
        chroma_dir=tmp_path / "chroma",
        collection_name="test_collection",
        embedder=DummyEmbedder(),
    )
    chunks = [
        TextChunk(
            chunk_id="C1",
            doc_id="APEX-SOP-101",
            source_file="APEX-SOP-101.pdf",
            title="Spindle SOP",
            page_number=1,
            chunk_index=0,
            text="CNC spindle vibration limit is 1.8 mm/s RMS.",
        ),
        TextChunk(
            chunk_id="C2",
            doc_id="APEX-MAN-204",
            source_file="APEX-MAN-204.pdf",
            title="Hydraulic Manual",
            page_number=2,
            chunk_index=0,
            text="Hydraulic press operating pressure is 24.5 MPa.",
        ),
    ]
    inserted = store.upsert_chunks(chunks)
    assert inserted == 2
    assert store.count() == 2

    results = store.query("spindle vibration", top_k=1)
    assert len(results) == 1
    assert results[0].chunk_id == "C1"
    assert results[0].page_number == 1

    docs = store.list_documents()
    assert len(docs) == 2
