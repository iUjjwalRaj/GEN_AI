"""Pydantic schemas for requests, responses, and internal pipeline artifacts."""

from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


class RetrievalMode(str, Enum):
    BASELINE = "baseline"
    MULTI_QUERY = "multi_query"
    MULTI_QUERY_RERANK = "multi_query_rerank"


class DocumentPage(BaseModel):
    doc_id: str
    source_file: str
    title: str
    page_number: int
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class TextChunk(BaseModel):
    chunk_id: str
    doc_id: str
    source_file: str
    title: str
    page_number: int
    chunk_index: int
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    source_file: str
    title: str
    page_number: int
    chunk_index: int
    text: str
    similarity_score: float = 0.0
    rrf_score: float | None = None
    rerank_score: float | None = None
    query_ranks: dict[str, int] = Field(default_factory=dict)
    matched_queries: list[str] = Field(default_factory=list)


class Citation(BaseModel):
    source_file: str
    doc_id: str
    title: str
    page_number: int
    chunk_id: str
    excerpt: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    mode: RetrievalMode = RetrievalMode.MULTI_QUERY_RERANK
    top_k: int = Field(default=5, ge=1, le=20)
    num_expanded_queries: int = Field(default=4, ge=3, le=5)


class LatencyBreakdown(BaseModel):
    query_expansion_ms: float = 0.0
    retrieval_ms: float = 0.0
    rrf_ms: float = 0.0
    rerank_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0


class QueryResponse(BaseModel):
    question: str
    mode: RetrievalMode
    answer: str
    expanded_queries: list[str] = Field(default_factory=list)
    per_query_results: dict[str, list[RetrievedChunk]] = Field(default_factory=dict)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    latency: LatencyBreakdown


class CompareRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    num_expanded_queries: int = Field(default=4, ge=3, le=5)


class CompareResponse(BaseModel):
    question: str
    baseline: QueryResponse
    multi_query: QueryResponse
    multi_query_rerank: QueryResponse
    overlap_chunk_ids: list[str]
    multi_query_unique_chunks: list[str]


class IngestResponse(BaseModel):
    documents_processed: int
    pages_extracted: int
    chunks_created: int
    collection_name: str
    embedding_provider: str


class DocumentInfo(BaseModel):
    doc_id: str
    source_file: str
    title: str
    pages: int
    chunks: int
