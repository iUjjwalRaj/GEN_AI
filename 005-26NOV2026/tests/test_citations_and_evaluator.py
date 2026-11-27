"""Unit tests for citation generation, evaluation metrics, and RAG pipeline."""

import pytest
from app.models.schemas import RetrievalMode, RetrievedChunk
from app.services.evaluator import mean_reciprocal_rank, precision_at_k, recall_at_k
from app.services.rag_pipeline import RAGPipeline, build_citations


def _chunk(cid: str, src: str, page: int, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        doc_id=src.split("_")[0],
        source_file=src,
        title="Test Doc",
        page_number=page,
        chunk_index=0,
        text=text,
        similarity_score=0.9,
    )


def test_build_citations_deduplicates_and_preserves_page():
    chunks = [
        _chunk("C1", "APEX-SOP-101_CNC_Spindle_Maintenance.pdf", 1, "Acceptable vibration <= 1.8 mm/s RMS."),
        _chunk("C1", "APEX-SOP-101_CNC_Spindle_Maintenance.pdf", 1, "Acceptable vibration <= 1.8 mm/s RMS."),
        _chunk("C2", "APEX-SOP-101_CNC_Spindle_Maintenance.pdf", 3, "Check chiller flow >= 14 L/min."),
    ]
    citations = build_citations(chunks)
    assert len(citations) == 2
    assert citations[0].page_number == 1
    assert citations[1].page_number == 3


def test_retrieval_metrics_precision_recall_mrr():
    retrieved = [
        _chunk("C1", "APEX-MAN-204.pdf", 1, "Irrelevant page"),
        _chunk("C2", "APEX-SOP-101.pdf", 1, "Relevant page 1"),
        _chunk("C3", "APEX-SOP-101.pdf", 3, "Relevant page 3"),
    ]
    expected = [
        {"source_file": "APEX-SOP-101.pdf", "page_number": 1},
        {"source_file": "APEX-SOP-101.pdf", "page_number": 3},
    ]
    assert precision_at_k(retrieved, expected, k=3) == pytest.approx(2 / 3, abs=1e-4)
    assert recall_at_k(retrieved, expected, k=3) == pytest.approx(1.0, abs=1e-4)
    assert mean_reciprocal_rank(retrieved, expected) == pytest.approx(0.5, abs=1e-4)


class FakeVectorStore:
    def query(self, query_text: str, top_k: int = 5) -> list[RetrievedChunk]:
        return [
            _chunk(
                "APEX-SOP-101_p1_c0",
                "APEX-SOP-101_CNC_Spindle_Maintenance.pdf",
                1,
                "Acceptable Axial & Radial Vibration (ISO 10816-3): <= 1.8 mm/s RMS.",
            )
        ]


class FakeGeminiClient:
    def generate_text(self, prompt: str, system_instruction: str | None = None, temperature: float = 0.2) -> str:
        if "Generate exactly" in prompt:
            return '["CNC spindle ISO 10816-3 vibration limit", "spindle bearing thermal limit", "HSK-A63 chiller flow"]'
        return "The acceptable vibration limit is <= 1.8 mm/s RMS [APEX-SOP-101_CNC_Spindle_Maintenance.pdf, p. 1]."


class FakeReranker:
    def rerank(self, question: str, chunks: list[RetrievedChunk], top_k: int | None = None) -> list[RetrievedChunk]:
        return [c.model_copy(update={"rerank_score": 4.5}) for c in chunks[:top_k]]


def test_rag_pipeline_end_to_end_with_fakes():
    pipeline = RAGPipeline(
        vector_store=FakeVectorStore(),  # type: ignore[arg-type]
        gemini_client=FakeGeminiClient(),  # type: ignore[arg-type]
        reranker=FakeReranker(),  # type: ignore[arg-type]
    )
    resp = pipeline.run("What is the spindle vibration limit?", mode=RetrievalMode.MULTI_QUERY_RERANK, top_k=3)
    assert resp.mode == RetrievalMode.MULTI_QUERY_RERANK
    assert len(resp.expanded_queries) == 3
    assert len(resp.citations) == 1
    assert "APEX-SOP-101_CNC_Spindle_Maintenance.pdf" in resp.answer
