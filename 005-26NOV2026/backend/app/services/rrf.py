"""Reciprocal Rank Fusion (RRF) for combining and deduplicating multi-query results."""

from app.models.schemas import RetrievedChunk


def reciprocal_rank_fusion(
    per_query_results: dict[str, list[RetrievedChunk]],
    rrf_k: int = 60,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Combine ranked chunk lists from multiple queries using Reciprocal Rank Fusion.

    Formula: RRF_score(d) = sum_{q in Q} 1 / (rrf_k + rank_q(d))
    """
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")

    fused: dict[str, RetrievedChunk] = {}
    scores: dict[str, float] = {}

    for query, chunks in per_query_results.items():
        for rank, chunk in enumerate(chunks, start=1):
            contribution = 1.0 / (rrf_k + rank)
            cid = chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + contribution

            if cid not in fused:
                fused[cid] = chunk.model_copy(
                    update={
                        "query_ranks": {query: rank},
                        "matched_queries": [query],
                    }
                )
            else:
                existing = fused[cid]
                updated_ranks = dict(existing.query_ranks)
                updated_ranks[query] = rank
                updated_queries = list(existing.matched_queries)
                if query not in updated_queries:
                    updated_queries.append(query)
                fused[cid] = existing.model_copy(
                    update={
                        "similarity_score": max(existing.similarity_score, chunk.similarity_score),
                        "query_ranks": updated_ranks,
                        "matched_queries": updated_queries,
                    }
                )

    ranked_chunks = [
        chunk.model_copy(update={"rrf_score": round(scores[cid], 6)})
        for cid, chunk in fused.items()
    ]
    ranked_chunks.sort(
        key=lambda c: (c.rrf_score or 0.0, len(c.matched_queries), c.similarity_score),
        reverse=True,
    )

    if top_k is not None:
        return ranked_chunks[:top_k]
    return ranked_chunks
