"""Unit tests for Cross-Encoder reranking."""

from app.models.schemas import RetrievedChunk
from app.services.reranker import CrossEncoderReranker


class MockCrossEncoder:
    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        # Score higher if "nitrogen" appears in text
        return [5.2 if "nitrogen" in text.lower() else 0.4 for _, text in pairs]


def test_cross_encoder_reranker_orders_by_score():
    c1 = RetrievedChunk(
        chunk_id="C1",
        doc_id="APEX-MAN-204",
        source_file="APEX-MAN-204.pdf",
        title="Hydraulic Manual",
        page_number=1,
        chunk_index=0,
        text="Reservoir capacity is 1200 liters.",
        rrf_score=0.032,
    )
    c2 = RetrievedChunk(
        chunk_id="C2",
        doc_id="APEX-MAN-204",
        source_file="APEX-MAN-204.pdf",
        title="Hydraulic Manual",
        page_number=3,
        chunk_index=0,
        text="Pre-charge accumulator with dry industrial nitrogen at 11.0 MPa.",
        rrf_score=0.016,
    )
    reranker = CrossEncoderReranker(model=MockCrossEncoder())
    reranked = reranker.rerank("What gas pre-charges the accumulator?", [c1, c2], top_k=2)

    assert reranked[0].chunk_id == "C2"
    assert reranked[0].rerank_score == 5.2
    assert reranked[1].chunk_id == "C1"
