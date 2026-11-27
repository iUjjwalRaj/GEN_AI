"""REST API endpoints for FactoryIQ."""

import json
from fastapi import APIRouter, Depends, HTTPException, Query

from app.config import Settings, get_settings
from app.logging_config import get_logger
from app.models.schemas import (
    CompareRequest,
    CompareResponse,
    DocumentInfo,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from app.services.chunker import RecursiveTextChunker
from app.services.evaluator import run_benchmark_evaluation
from app.services.gemini_client import GeminiAPIError
from app.services.pdf_ingestion import ingest_directory
from app.services.rag_pipeline import RAGPipeline
from app.services.vector_store import VectorStoreService

logger = get_logger(__name__)
router = APIRouter(prefix="/api", tags=["FactoryIQ"])

_pipeline_singleton: RAGPipeline | None = None


def get_pipeline(settings: Settings = Depends(get_settings)) -> RAGPipeline:
    """Provide shared RAGPipeline instance."""
    global _pipeline_singleton
    if _pipeline_singleton is None:
        _pipeline_singleton = RAGPipeline(settings=settings)
    return _pipeline_singleton


@router.get("/health")
def health_check(
    settings: Settings = Depends(get_settings),
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> dict:
    """Return service health, index count, and whether Gemini API key is configured."""
    key = settings.gemini_api_key
    gemini_configured = bool(key and key != "your_gemini_api_key_here")
    return {
        "status": "ok",
        "gemini_configured": gemini_configured,
        "gemini_model": settings.gemini_model,
        "embedding_provider": settings.embedding_provider,
        "indexed_chunks": pipeline.vector_store.count(),
    }


@router.post("/ingest", response_model=IngestResponse)
def ingest_corpus(
    reset: bool = Query(default=True, description="Reset collection before ingesting"),
    settings: Settings = Depends(get_settings),
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> IngestResponse:
    """Ingest PDFs from corpus_dir, chunk, embed, and store in ChromaDB."""
    corpus_dir = settings.resolve_path(settings.corpus_dir)
    pages = ingest_directory(corpus_dir)
    chunker = RecursiveTextChunker(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    chunks = chunker.chunk_pages(pages)
    if reset:
        pipeline.vector_store.reset_collection()
    inserted = pipeline.vector_store.upsert_chunks(chunks)
    doc_ids = {p.doc_id for p in pages}
    return IngestResponse(
        documents_processed=len(doc_ids),
        pages_extracted=len(pages),
        chunks_created=inserted,
        collection_name=pipeline.vector_store.collection_name,
        embedding_provider=settings.embedding_provider,
    )


@router.get("/documents", response_model=list[DocumentInfo])
def list_documents(pipeline: RAGPipeline = Depends(get_pipeline)) -> list[DocumentInfo]:
    """List all indexed documents in ChromaDB."""
    return pipeline.vector_store.list_documents()


@router.post("/query", response_model=QueryResponse)
def query_rag(
    req: QueryRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> QueryResponse:
    """Execute Baseline, Multi-Query RRF, or Multi-Query + Rerank RAG."""
    if pipeline.vector_store.count() == 0:
        raise HTTPException(
            status_code=400,
            detail="Vector store is empty. Run POST /api/ingest first to index the Apex PDFs.",
        )
    try:
        return pipeline.run(
            question=req.question,
            mode=req.mode,
            top_k=req.top_k,
            num_expanded_queries=req.num_expanded_queries,
        )
    except GeminiAPIError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail=f"Query execution failed: {exc}") from exc


@router.post("/compare", response_model=CompareResponse)
def compare_approaches(
    req: CompareRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> CompareResponse:
    """Compare Baseline, Multi-Query RRF, and Multi-Query + Rerank side by side."""
    if pipeline.vector_store.count() == 0:
        raise HTTPException(
            status_code=400,
            detail="Vector store is empty. Run POST /api/ingest first to index the Apex PDFs.",
        )
    try:
        return pipeline.compare(
            question=req.question,
            top_k=req.top_k,
            num_expanded_queries=req.num_expanded_queries,
        )
    except GeminiAPIError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Comparison failed")
        raise HTTPException(status_code=500, detail=f"Comparison failed: {exc}") from exc


@router.get("/evaluation/report")
def get_evaluation_report(settings: Settings = Depends(get_settings)) -> dict:
    """Return the latest saved evaluation report JSON."""
    report_path = settings.resolve_path(settings.reports_dir) / "evaluation_report.json"
    if not report_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Evaluation report not found. Run evaluation first.",
        )
    return json.loads(report_path.read_text(encoding="utf-8"))


@router.post("/evaluation/run")
def run_evaluation_endpoint(
    retrieval_only: bool = Query(default=False),
    top_k: int = Query(default=5, ge=1, le=20),
    settings: Settings = Depends(get_settings),
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> dict:
    """Run benchmark evaluation across all 3 approaches and persist report."""
    if pipeline.vector_store.count() == 0:
        raise HTTPException(
            status_code=400,
            detail="Vector store is empty. Run POST /api/ingest first.",
        )
    try:
        report = run_benchmark_evaluation(
            pipeline=pipeline,
            benchmark_path=settings.resolve_path(settings.benchmark_path),
            top_k=top_k,
            include_generation=not retrieval_only,
        )
        reports_dir = settings.resolve_path(settings.reports_dir)
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "evaluation_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        return report
    except GeminiAPIError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
