import type {
  CompareResponse,
  DocumentInfo,
  EvalReport,
  HealthStatus,
  QueryResponse,
  RetrievalMode,
} from "./types";

async function requestJson<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed with status ${res.status}`);
  }
  return data as T;
}

export const api = {
  health: () => requestJson<HealthStatus>("/api/health"),
  documents: () => requestJson<DocumentInfo[]>("/api/documents"),
  ingest: () => requestJson("/api/ingest", { method: "POST" }),
  query: (question: string, mode: RetrievalMode, top_k = 5, num_expanded_queries = 4) =>
    requestJson<QueryResponse>("/api/query", {
      method: "POST",
      body: JSON.stringify({ question, mode, top_k, num_expanded_queries }),
    }),
  compare: (question: string, top_k = 5, num_expanded_queries = 4) =>
    requestJson<CompareResponse>("/api/compare", {
      method: "POST",
      body: JSON.stringify({ question, top_k, num_expanded_queries }),
    }),
  getEvaluationReport: () => requestJson<EvalReport>("/api/evaluation/report"),
  runEvaluation: (retrievalOnly = false) =>
    requestJson<EvalReport>(`/api/evaluation/run?retrieval_only=${retrievalOnly}`, {
      method: "POST",
    }),
};
