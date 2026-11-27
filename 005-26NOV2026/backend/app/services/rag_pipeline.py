"""End-to-end RAG pipelines: Baseline, Multi-Query RRF, and Multi-Query RRF + Reranker."""

import time

from app.config import Settings, get_settings
from app.logging_config import get_logger
from app.models.schemas import (
    Citation,
    CompareResponse,
    LatencyBreakdown,
    QueryResponse,
    RetrievalMode,
    RetrievedChunk,
)
from app.services.gemini_client import GeminiClient
from app.services.query_expander import MultiQueryExpander
from app.services.reranker import CrossEncoderReranker
from app.services.rrf import reciprocal_rank_fusion
from app.services.vector_store import VectorStoreService

logger = get_logger(__name__)

_ANSWER_SYSTEM_PROMPT = (
    "You are FactoryIQ, an industrial maintenance and manufacturing operations AI assistant for "
    "Apex Manufacturing Industries. Answer the user's question using ONLY the provided context passages. "
    "Every technical claim, threshold, fault code, or procedure MUST include an inline citation in the exact "
    "format [source_file, p. X] (for example: [APEX-SOP-101_CNC_Spindle_Maintenance.pdf, p. 1]). "
    "If the provided context does not contain enough information to answer, state clearly what is missing "
    "and do not fabricate specifications."
)


def build_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    """Build structured Citation objects from retrieved chunks, preserving order."""
    citations: list[Citation] = []
    seen_chunks: set[str] = set()
    for chunk in chunks:
        if chunk.chunk_id in seen_chunks:
            continue
        seen_chunks.add(chunk.chunk_id)
        excerpt = chunk.text[:240].strip() + ("..." if len(chunk.text) > 240 else "")
        citations.append(
            Citation(
                source_file=chunk.source_file,
                doc_id=chunk.doc_id,
                title=chunk.title,
                page_number=chunk.page_number,
                chunk_id=chunk.chunk_id,
                excerpt=excerpt,
            )
        )
    return citations


def format_context_for_prompt(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit source and page headers for grounded generation."""
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"--- Passage {idx} | Source: {chunk.source_file} | Page: {chunk.page_number} | DocID: {chunk.doc_id} ---\n"
            f"{chunk.text}"
        )
    return "\n\n".join(blocks)


class RAGPipeline:
    """Orchestrates Baseline Single-Query, Multi-Query RRF, and Multi-Query + Reranker RAG."""

    def __init__(
        self,
        vector_store: VectorStoreService | None = None,
        gemini_client: GeminiClient | None = None,
        query_expander: MultiQueryExpander | None = None,
        reranker: CrossEncoderReranker | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.vector_store = vector_store or VectorStoreService(settings=self.settings)
        self.gemini_client = gemini_client or GeminiClient(settings=self.settings)
        self.query_expander = query_expander or MultiQueryExpander(gemini_client=self.gemini_client)
        self.reranker = reranker or CrossEncoderReranker(model_name=self.settings.reranker_model)

    def retrieve(
        self,
        question: str,
        mode: RetrievalMode,
        top_k: int = 5,
        num_expanded_queries: int = 4,
        precomputed_queries: list[str] | None = None,
    ) -> tuple[list[str], dict[str, list[RetrievedChunk]], list[RetrievedChunk], LatencyBreakdown]:
        """Execute only the retrieval (+ optional expansion/RRF/rerank) stage."""
        t_start = time.perf_counter()
        expansion_ms = 0.0
        rrf_ms = 0.0
        rerank_ms = 0.0

        if mode == RetrievalMode.BASELINE:
            t_ret = time.perf_counter()
            chunks = self.vector_store.query(question, top_k=top_k)
            retrieval_ms = (time.perf_counter() - t_ret) * 1000.0
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return (
                [],
                {question: chunks},
                chunks,
                LatencyBreakdown(
                    retrieval_ms=round(retrieval_ms, 2),
                    total_ms=round(total_ms, 2),
                ),
            )

        # Multi-Query expansion
        if precomputed_queries is not None:
            expanded_queries = precomputed_queries
        else:
            t_exp = time.perf_counter()
            expanded_queries = self.query_expander.expand(question, num_queries=num_expanded_queries)
            expansion_ms = (time.perf_counter() - t_exp) * 1000.0

        # Independent retrieval for each expanded query (plus original question for robustness)
        t_ret = time.perf_counter()
        per_query_results: dict[str, list[RetrievedChunk]] = {}
        candidate_k = max(top_k, self.settings.top_k_per_query)
        for q in expanded_queries:
            per_query_results[q] = self.vector_store.query(q, top_k=candidate_k)
        retrieval_ms = (time.perf_counter() - t_ret) * 1000.0

        # Reciprocal Rank Fusion
        t_rrf = time.perf_counter()
        fusion_pool_k = top_k * 2 if mode == RetrievalMode.MULTI_QUERY_RERANK else top_k
        fused_chunks = reciprocal_rank_fusion(
            per_query_results,
            rrf_k=self.settings.rrf_k,
            top_k=fusion_pool_k,
        )
        rrf_ms = (time.perf_counter() - t_rrf) * 1000.0

        final_chunks = fused_chunks
        if mode == RetrievalMode.MULTI_QUERY_RERANK:
            t_rerank = time.perf_counter()
            final_chunks = self.reranker.rerank(question, fused_chunks, top_k=top_k)
            rerank_ms = (time.perf_counter() - t_rerank) * 1000.0

        total_ms = (time.perf_counter() - t_start) * 1000.0
        latency = LatencyBreakdown(
            query_expansion_ms=round(expansion_ms, 2),
            retrieval_ms=round(retrieval_ms, 2),
            rrf_ms=round(rrf_ms, 2),
            rerank_ms=round(rerank_ms, 2),
            total_ms=round(total_ms, 2),
        )
        return expanded_queries, per_query_results, final_chunks, latency

    def generate_answer(self, question: str, chunks: list[RetrievedChunk]) -> tuple[str, float]:
        """Generate a grounded answer with citations using Gemini."""
        if not chunks:
            raise ValueError("Cannot generate grounded answer: no chunks were retrieved from the vector store.")

        context = format_context_for_prompt(chunks)
        prompt = (
            f"Context Passages:\n{context}\n\n"
            f"User Question: {question}\n\n"
            "Provide a clear, actionable technical answer grounded strictly in the context passages above, "
            "citing sources inline as [source_file, p. X]."
        )
        t_gen = time.perf_counter()
        answer = self.gemini_client.generate_text(
            prompt=prompt,
            system_instruction=_ANSWER_SYSTEM_PROMPT,
            temperature=0.1,
        )
        gen_ms = (time.perf_counter() - t_gen) * 1000.0
        return answer, round(gen_ms, 2)

    def run(
        self,
        question: str,
        mode: RetrievalMode = RetrievalMode.MULTI_QUERY_RERANK,
        top_k: int = 5,
        num_expanded_queries: int = 4,
        precomputed_queries: list[str] | None = None,
    ) -> QueryResponse:
        """Run full RAG pipeline (retrieval + grounded Gemini generation)."""
        t_total = time.perf_counter()
        expanded_queries, per_query_results, final_chunks, latency = self.retrieve(
            question=question,
            mode=mode,
            top_k=top_k,
            num_expanded_queries=num_expanded_queries,
            precomputed_queries=precomputed_queries,
        )
        answer, gen_ms = self.generate_answer(question, final_chunks)
        citations = build_citations(final_chunks)

        latency.generation_ms = gen_ms
        latency.total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)

        return QueryResponse(
            question=question,
            mode=mode,
            answer=answer,
            expanded_queries=expanded_queries,
            per_query_results=per_query_results,
            retrieved_chunks=final_chunks,
            citations=citations,
            latency=latency,
        )

    def compare(
        self,
        question: str,
        top_k: int = 5,
        num_expanded_queries: int = 4,
    ) -> CompareResponse:
        """Run Baseline, Multi-Query RRF, and Multi-Query + Reranker on the same question."""
        baseline_resp = self.run(
            question=question,
            mode=RetrievalMode.BASELINE,
            top_k=top_k,
            num_expanded_queries=num_expanded_queries,
        )
        multi_resp = self.run(
            question=question,
            mode=RetrievalMode.MULTI_QUERY,
            top_k=top_k,
            num_expanded_queries=num_expanded_queries,
        )
        rerank_resp = self.run(
            question=question,
            mode=RetrievalMode.MULTI_QUERY_RERANK,
            top_k=top_k,
            num_expanded_queries=num_expanded_queries,
            precomputed_queries=multi_resp.expanded_queries,
        )

        baseline_ids = {c.chunk_id for c in baseline_resp.retrieved_chunks}
        multi_ids = {c.chunk_id for c in rerank_resp.retrieved_chunks}
        overlap = sorted(baseline_ids & multi_ids)
        unique_multi = sorted(multi_ids - baseline_ids)

        return CompareResponse(
            question=question,
            baseline=baseline_resp,
            multi_query=multi_resp,
            multi_query_rerank=rerank_resp,
            overlap_chunk_ids=overlap,
            multi_query_unique_chunks=unique_multi,
        )
