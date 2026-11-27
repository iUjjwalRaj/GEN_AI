"""Evaluation utilities for Precision@K, Recall@K, MRR, Answer Faithfulness, and Latency."""

import json
import re
from pathlib import Path
from typing import Any

from app.logging_config import get_logger
from app.models.schemas import RetrievalMode, RetrievedChunk
from app.services.gemini_client import GeminiClient
from app.services.rag_pipeline import RAGPipeline, format_context_for_prompt

logger = get_logger(__name__)


def _source_key(source_file: str, page_number: int) -> tuple[str, int]:
    return (source_file, int(page_number))


def precision_at_k(
    retrieved_chunks: list[RetrievedChunk],
    expected_sources: list[dict[str, Any]],
    k: int,
) -> float:
    """Fraction of top-k retrieved chunks whose (source_file, page_number) is in expected_sources."""
    if k <= 0:
        return 0.0
    top = retrieved_chunks[:k]
    if not top:
        return 0.0
    expected = {_source_key(s["source_file"], s["page_number"]) for s in expected_sources}
    hits = sum(1 for c in top if _source_key(c.source_file, c.page_number) in expected)
    return round(hits / len(top), 4)


def recall_at_k(
    retrieved_chunks: list[RetrievedChunk],
    expected_sources: list[dict[str, Any]],
    k: int,
) -> float:
    """Fraction of expected (source_file, page_number) pairs found in top-k retrieved chunks."""
    expected = {_source_key(s["source_file"], s["page_number"]) for s in expected_sources}
    if not expected:
        return 0.0
    found = {_source_key(c.source_file, c.page_number) for c in retrieved_chunks[:k]}
    hits = len(expected & found)
    return round(hits / len(expected), 4)


def mean_reciprocal_rank(
    retrieved_chunks: list[RetrievedChunk],
    expected_sources: list[dict[str, Any]],
) -> float:
    """Reciprocal rank of the first relevant chunk (1/rank), or 0.0 if none found."""
    expected = {_source_key(s["source_file"], s["page_number"]) for s in expected_sources}
    for rank, chunk in enumerate(retrieved_chunks, start=1):
        if _source_key(chunk.source_file, chunk.page_number) in expected:
            return round(1.0 / rank, 4)
    return 0.0


def evaluate_faithfulness(
    gemini_client: GeminiClient,
    question: str,
    retrieved_chunks: list[RetrievedChunk],
    answer: str,
) -> float:
    """Use Gemini as a strict faithfulness judge (0.0 to 1.0) against retrieved context."""
    context = format_context_for_prompt(retrieved_chunks)
    prompt = (
        "Evaluate whether the Answer is strictly faithful to (supported by) the Context Passages.\n"
        "Score from 0.0 (completely unsupported or hallucinated) to 1.0 (every factual claim is grounded in context).\n"
        'Return ONLY JSON in the format: {"faithfulness": 0.95, "reason": "..."}\n\n'
        f"Question: {question}\n\n"
        f"Context Passages:\n{context}\n\n"
        f"Answer:\n{answer}"
    )
    raw = gemini_client.generate_text(prompt=prompt, temperature=0.0)
    match = re.search(r'"faithfulness"\s*:\s*([0-9]*\.?[0-9]+)', raw)
    if match:
        score = float(match.group(1))
        return round(max(0.0, min(1.0, score)), 4)
    raise ValueError(f"Could not parse faithfulness score from Gemini judge output: {raw!r}")


def run_benchmark_evaluation(
    pipeline: RAGPipeline,
    benchmark_path: Path,
    top_k: int = 5,
    include_generation: bool = True,
) -> dict[str, Any]:
    """Evaluate all three retrieval modes across the benchmark dataset."""
    dataset = json.loads(benchmark_path.read_text(encoding="utf-8"))
    modes = [
        RetrievalMode.BASELINE,
        RetrievalMode.MULTI_QUERY,
        RetrievalMode.MULTI_QUERY_RERANK,
    ]

    summary: dict[str, Any] = {}
    per_question: list[dict[str, Any]] = []

    for item in dataset:
        qid = item["id"]
        question = item["question"]
        expected = item["expected_sources"]
        q_record: dict[str, Any] = {
            "id": qid,
            "question": question,
            "category": item.get("category", "general"),
            "results": {},
        }

        # Cache expanded queries across multi_query and multi_query_rerank for fair comparison
        cached_queries: list[str] | None = None

        for mode in modes:
            if include_generation:
                resp = pipeline.run(
                    question=question,
                    mode=mode,
                    top_k=top_k,
                    precomputed_queries=cached_queries if mode == RetrievalMode.MULTI_QUERY_RERANK else None,
                )
                if mode == RetrievalMode.MULTI_QUERY:
                    cached_queries = resp.expanded_queries
                chunks = resp.retrieved_chunks
                latency_ms = resp.latency.total_ms
                faithfulness = evaluate_faithfulness(pipeline.gemini_client, question, chunks, resp.answer)
                answer_preview = resp.answer[:200]
            else:
                exp_q, _, chunks, latency = pipeline.retrieve(
                    question=question,
                    mode=mode,
                    top_k=top_k,
                    precomputed_queries=cached_queries if mode == RetrievalMode.MULTI_QUERY_RERANK else None,
                )
                if mode == RetrievalMode.MULTI_QUERY:
                    cached_queries = exp_q
                latency_ms = latency.total_ms
                faithfulness = None
                answer_preview = None

            p_at_k = precision_at_k(chunks, expected, top_k)
            r_at_k = recall_at_k(chunks, expected, top_k)
            mrr = mean_reciprocal_rank(chunks, expected)

            q_record["results"][mode.value] = {
                "precision_at_k": p_at_k,
                "recall_at_k": r_at_k,
                "mrr": mrr,
                "faithfulness": faithfulness,
                "latency_ms": latency_ms,
                "retrieved_sources": [
                    {"source_file": c.source_file, "page_number": c.page_number} for c in chunks
                ],
                "answer_preview": answer_preview,
            }

        per_question.append(q_record)

    for mode in modes:
        m = mode.value
        rows = [q["results"][m] for q in per_question]
        n = len(rows) or 1
        faith_vals = [r["faithfulness"] for r in rows if r["faithfulness"] is not None]
        summary[m] = {
            "avg_precision_at_k": round(sum(r["precision_at_k"] for r in rows) / n, 4),
            "avg_recall_at_k": round(sum(r["recall_at_k"] for r in rows) / n, 4),
            "avg_mrr": round(sum(r["mrr"] for r in rows) / n, 4),
            "avg_faithfulness": round(sum(faith_vals) / len(faith_vals), 4) if faith_vals else None,
            "avg_latency_ms": round(sum(r["latency_ms"] for r in rows) / n, 2),
            "num_questions": len(rows),
        }

    return {
        "top_k": top_k,
        "include_generation": include_generation,
        "summary": summary,
        "per_question": per_question,
    }
