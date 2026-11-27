"""CLI script to ingest the Apex corpus and generate the evaluation report."""

import argparse
import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "backend"))

from app.config import get_settings
from app.logging_config import setup_logging
from app.services.chunker import RecursiveTextChunker
from app.services.evaluator import run_benchmark_evaluation
from app.services.pdf_ingestion import ingest_directory
from app.services.rag_pipeline import RAGPipeline
from app.services.vector_store import VectorStoreService


def write_markdown_report(report: dict, output_path: Path) -> None:
    """Format evaluation metrics into a clear academic-ready Markdown report."""
    summary = report["summary"]
    lines = [
        "# FactoryIQ Retrieval & Generation Evaluation Report",
        "",
        f"- **Benchmark Questions**: {next(iter(summary.values()))['num_questions']}",
        f"- **Top-K**: {report['top_k']}",
        f"- **Full Gemini Generation & Faithfulness Included**: {report['include_generation']}",
        "",
        "## Summary Comparison Across Retrieval Approaches",
        "",
        "| Approach | Precision@K | Recall@K | MRR | Faithfulness | Avg Latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    labels = {
        "baseline": "Baseline Single-Query",
        "multi_query": "Multi-Query + RRF",
        "multi_query_rerank": "Multi-Query + RRF + Cross-Encoder",
    }
    for key, label in labels.items():
        s = summary[key]
        faith = f"{s['avg_faithfulness']:.4f}" if s["avg_faithfulness"] is not None else "N/A (retrieval-only)"
        lines.append(
            f"| {label} | {s['avg_precision_at_k']:.4f} | {s['avg_recall_at_k']:.4f} | "
            f"{s['avg_mrr']:.4f} | {faith} | {s['avg_latency_ms']:.2f} |"
        )
    lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FactoryIQ corpus ingestion and benchmark evaluation.")
    parser.add_argument("--retrieval-only", action="store_true", help="Skip Gemini calls and evaluate retrieval only.")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    settings = get_settings()
    setup_logging(settings.log_level)

    # 1. Ingest PDFs reproducibly
    pages = ingest_directory(settings.resolve_path(settings.corpus_dir))
    chunker = RecursiveTextChunker(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
    chunks = chunker.chunk_pages(pages)

    vector_store = VectorStoreService(settings=settings)
    vector_store.reset_collection()
    vector_store.upsert_chunks(chunks)

    # 2. Evaluate
    pipeline = RAGPipeline(vector_store=vector_store, settings=settings)
    report = run_benchmark_evaluation(
        pipeline=pipeline,
        benchmark_path=settings.resolve_path(settings.benchmark_path),
        top_k=args.top_k,
        include_generation=not args.retrieval_only,
    )

    reports_dir = settings.resolve_path(settings.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "evaluation_report.json"
    md_path = reports_dir / "evaluation_report.md"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown_report(report, md_path)
    print(f"Saved report to {json_path} and {md_path}")


if __name__ == "__main__":
    main()
