export type RetrievalMode = "baseline" | "multi_query" | "multi_query_rerank";

export interface RetrievedChunk {
  chunk_id: string;
  doc_id: string;
  source_file: string;
  title: string;
  page_number: number;
  chunk_index: number;
  text: string;
  similarity_score: number;
  rrf_score: number | null;
  rerank_score: number | null;
  query_ranks: Record<string, number>;
  matched_queries: string[];
}

export interface Citation {
  source_file: string;
  doc_id: string;
  title: string;
  page_number: number;
  chunk_id: string;
  excerpt: string;
}

export interface LatencyBreakdown {
  query_expansion_ms: number;
  retrieval_ms: number;
  rrf_ms: number;
  rerank_ms: number;
  generation_ms: number;
  total_ms: number;
}

export interface QueryResponse {
  question: string;
  mode: RetrievalMode;
  answer: string;
  expanded_queries: string[];
  per_query_results: Record<string, RetrievedChunk[]>;
  retrieved_chunks: RetrievedChunk[];
  citations: Citation[];
  latency: LatencyBreakdown;
}

export interface CompareResponse {
  question: string;
  baseline: QueryResponse;
  multi_query: QueryResponse;
  multi_query_rerank: QueryResponse;
  overlap_chunk_ids: string[];
  multi_query_unique_chunks: string[];
}

export interface DocumentInfo {
  doc_id: string;
  source_file: string;
  title: string;
  pages: number;
  chunks: number;
}

export interface HealthStatus {
  status: string;
  gemini_configured: boolean;
  gemini_model: string;
  embedding_provider: string;
  indexed_chunks: number;
}

export interface EvalModeSummary {
  avg_precision_at_k: number;
  avg_recall_at_k: number;
  avg_mrr: number;
  avg_faithfulness: number | null;
  avg_latency_ms: number;
  num_questions: number;
}

export interface EvalReport {
  top_k: number;
  include_generation: boolean;
  summary: Record<RetrievalMode, EvalModeSummary>;
  per_question: Array<{
    id: string;
    question: string;
    category: string;
    results: Record<
      RetrievalMode,
      {
        precision_at_k: number;
        recall_at_k: number;
        mrr: number;
        faithfulness: number | null;
        latency_ms: number;
      }
    >;
  }>;
}
