"""Unit tests for Reciprocal Rank Fusion (RRF)."""

import pytest
from app.models.schemas import RetrievedChunk
from app.services.rrf import reciprocal_rank_fusion


def _make_chunk(cid: str, sim: float = 0.8) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        doc_id="APEX-SOP-101",
        source_file="APEX-SOP-101.pdf",
        title="Spindle SOP",
        page_number=1,
        chunk_index=0,
        text=f"Text for {cid}",
        similarity_score=sim,
    )


def test_rrf_combines_ranks_and_deduplicates():
    q1 = [_make_chunk("C1", 0.9), _make_chunk("C2", 0.8)]
    q2 = [_make_chunk("C2", 0.95), _make_chunk("C3", 0.7)]
    q3 = [_make_chunk("C2", 0.85), _make_chunk("C1", 0.75)]

    fused = reciprocal_rank_fusion({"q1": q1, "q2": q2, "q3": q3}, rrf_k=60, top_k=3)

    assert len(fused) == 3
    # C2 appears at rank 2, 1, 1 -> highest RRF score
    assert fused[0].chunk_id == "C2"
    assert fused[0].query_ranks == {"q1": 2, "q2": 1, "q3": 1}
    assert set(fused[0].matched_queries) == {"q1", "q2", "q3"}
    expected_c2 = (1 / 62) + (1 / 61) + (1 / 61)
    assert fused[0].rrf_score == pytest.approx(expected_c2, abs=1e-5)

    # C1 appears at rank 1, 2
    assert fused[1].chunk_id == "C1"
    assert fused[2].chunk_id == "C3"
