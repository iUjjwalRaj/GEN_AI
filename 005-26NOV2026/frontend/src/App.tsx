import { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  BookOpen,
  CheckCircle2,
  Cpu,
  Database,
  FileText,
  GitCompare,
  Layers,
  MessageSquare,
  Play,
  RefreshCw,
  Search,
  Send,
  Sparkles,
} from "lucide-react";
import { api } from "./api";
import type {
  CompareResponse,
  DocumentInfo,
  EvalReport,
  HealthStatus,
  QueryResponse,
  RetrievalMode,
} from "./types";

type TabId = "console" | "inspector" | "compare" | "evaluation";

const SAMPLE_QUESTIONS = [
  "My CNC spindle is shaking and getting hot during high-speed runs. What vibration limits and cooling checks apply?",
  "Why is the 400-ton hydraulic press failing to build full forming pressure and moving slowly?",
  "What are the exact six steps to safely isolate energy before servicing a machine?",
  "Our robotic MIG welds have gas holes and lots of spatter. What should technicians check?",
  "The assembly conveyor drive tripped with fault E01 and E02. What do these mean and how do we safely reset E01?",
];

const MODE_LABELS: Record<RetrievalMode, string> = {
  baseline: "Baseline Single-Query",
  multi_query: "Multi-Query + RRF",
  multi_query_rerank: "Multi-Query + RRF + Cross-Encoder",
};

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>("console");
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [docs, setDocs] = useState<DocumentInfo[]>([]);
  const [question, setQuestion] = useState(SAMPLE_QUESTIONS[0]);
  const [mode, setMode] = useState<RetrievalMode>("multi_query_rerank");
  const [topK, setTopK] = useState(5);
  const [numQueries, setNumQueries] = useState(4);

  const [loading, setLoading] = useState(false);
  const [ingesting, setIngesting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [queryResult, setQueryResult] = useState<QueryResponse | null>(null);
  const [compareResult, setCompareResult] = useState<CompareResponse | null>(null);
  const [evalReport, setEvalReport] = useState<EvalReport | null>(null);
  const [evalLoading, setEvalLoading] = useState(false);

  const refreshSystem = async () => {
    try {
      const [h, d] = await Promise.all([api.health(), api.documents()]);
      setHealth(h);
      setDocs(d);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to reach backend API");
    }
  };

  useEffect(() => {
    refreshSystem();
    api.getEvaluationReport().then(setEvalReport).catch(() => {});
  }, []);

  const handleIngest = async () => {
    setIngesting(true);
    setError(null);
    try {
      await api.ingest();
      await refreshSystem();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Ingestion failed");
    } finally {
      setIngesting(false);
    }
  };

  const handleAsk = async (e?: React.FormEvent) => {
    e?.preventDefault();
    if (!question.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.query(question, mode, topK, numQueries);
      setQueryResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Query failed");
    } finally {
      setLoading(false);
    }
  };

  const handleCompare = async () => {
    if (!question.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.compare(question, topK, numQueries);
      setCompareResult(res);
      setActiveTab("compare");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Comparison failed");
    } finally {
      setLoading(false);
    }
  };

  const handleRunEval = async () => {
    setEvalLoading(true);
    setError(null);
    try {
      const report = await api.runEvaluation(false);
      setEvalReport(report);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Evaluation failed");
    } finally {
      setEvalLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col">
      {/* Top Enterprise Header */}
      <header className="border-b border-slate-800 bg-slate-900/80 backdrop-blur px-6 py-3.5 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-lg bg-amber-500/15 border border-amber-500/40 flex items-center justify-center text-amber-400">
            <Cpu className="w-5 h-5" />
          </div>
          <div>
            <h1 className="text-lg font-bold tracking-tight text-white flex items-center gap-2">
              FactoryIQ
              <span className="text-xs font-medium px-2 py-0.5 rounded bg-slate-800 text-amber-400 border border-slate-700">
                Apex Manufacturing
              </span>
            </h1>
            <p className="text-xs text-slate-400">
              Multi-Query RAG • Gemini Expansion • Reciprocal Rank Fusion • Cross-Encoder Reranking
            </p>
          </div>
        </div>

        <div className="flex items-center gap-3 text-xs">
          {health && (
            <>
              <div
                className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-md border ${
                  health.gemini_configured
                    ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                    : "bg-rose-500/10 border-rose-500/30 text-rose-300"
                }`}
              >
                {health.gemini_configured ? (
                  <CheckCircle2 className="w-3.5 h-3.5" />
                ) : (
                  <AlertTriangle className="w-3.5 h-3.5" />
                )}
                <span>{health.gemini_configured ? `Gemini Ready (${health.gemini_model})` : "GEMINI_API_KEY Missing"}</span>
              </div>
              <div className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-md bg-slate-800 border border-slate-700 text-slate-300">
                <Database className="w-3.5 h-3.5 text-sky-400" />
                <span>{health.indexed_chunks} chunks indexed</span>
              </div>
            </>
          )}
          <button
            onClick={handleIngest}
            disabled={ingesting}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-sky-600 hover:bg-sky-500 disabled:opacity-50 text-white font-medium transition cursor-pointer"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${ingesting ? "animate-spin" : ""}`} />
            {ingesting ? "Ingesting..." : "Re-Ingest PDFs"}
          </button>
        </div>
      </header>

      {/* Navigation Tabs */}
      <nav className="border-b border-slate-800 bg-slate-900/40 px-6 flex gap-1 overflow-x-auto">
        {[
          { id: "console", label: "Conversational AI", icon: MessageSquare },
          { id: "inspector", label: "Query, RRF & Chunk Inspector", icon: Layers },
          { id: "compare", label: "Baseline vs Multi-Query", icon: GitCompare },
          { id: "evaluation", label: "Evaluation & Corpus", icon: BarChart3 },
        ].map((tab) => {
          const Icon = tab.icon;
          const active = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id as TabId)}
              className={`flex items-center gap-2 px-4 py-3 text-sm font-medium border-b-2 transition whitespace-nowrap cursor-pointer ${
                active
                  ? "border-amber-400 text-amber-400"
                  : "border-transparent text-slate-400 hover:text-slate-200"
              }`}
            >
              <Icon className="w-4 h-4" />
              {tab.label}
            </button>
          );
        })}
      </nav>

      {/* Error Banner */}
      {error && (
        <div className="mx-6 mt-4 p-3 rounded-lg bg-rose-950/60 border border-rose-500/40 text-rose-200 text-sm flex items-center justify-between">
          <div className="flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0" />
            <span>{error}</span>
          </div>
          <button onClick={() => setError(null)} className="text-xs underline ml-4 cursor-pointer">
            Dismiss
          </button>
        </div>
      )}

      {/* Main Content */}
      <main className="flex-1 p-6 max-w-7xl w-full mx-auto space-y-6">
        {/* Shared Query Control Bar */}
        {activeTab !== "evaluation" && (
          <section className="rounded-xl bg-slate-900 border border-slate-800 p-4 space-y-3">
            <form onSubmit={handleAsk} className="flex flex-col md:flex-row gap-3">
              <div className="relative flex-1">
                <Search className="w-4 h-4 text-slate-400 absolute left-3.5 top-3.5" />
                <input
                  type="text"
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  placeholder="Ask an industrial maintenance, safety, quality, or VFD fault question..."
                  className="w-full pl-10 pr-4 py-2.5 rounded-lg bg-slate-950 border border-slate-700 text-sm text-white focus:outline-none focus:border-amber-400"
                />
              </div>
              <select
                value={mode}
                onChange={(e) => setMode(e.target.value as RetrievalMode)}
                className="px-3 py-2.5 rounded-lg bg-slate-950 border border-slate-700 text-sm text-slate-200"
              >
                <option value="baseline">Baseline Single-Query</option>
                <option value="multi_query">Multi-Query + RRF</option>
                <option value="multi_query_rerank">Multi-Query + RRF + Rerank</option>
              </select>
              <button
                type="submit"
                disabled={loading}
                className="flex items-center justify-center gap-2 px-5 py-2.5 rounded-lg bg-amber-500 hover:bg-amber-400 disabled:opacity-50 text-slate-950 font-semibold text-sm transition cursor-pointer"
              >
                <Send className="w-4 h-4" />
                {loading ? "Running..." : "Ask FactoryIQ"}
              </button>
              <button
                type="button"
                onClick={handleCompare}
                disabled={loading}
                className="flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 text-sm font-medium transition cursor-pointer"
              >
                <GitCompare className="w-4 h-4 text-sky-400" />
                Compare All 3
              </button>
            </form>

            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
              <div className="flex flex-wrap gap-1.5 items-center">
                <span className="text-slate-500">Presets:</span>
                {SAMPLE_QUESTIONS.map((q, idx) => (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => setQuestion(q)}
                    className="px-2 py-1 rounded bg-slate-800/80 hover:bg-slate-700 text-slate-300 truncate max-w-[220px] cursor-pointer"
                    title={q}
                  >
                    Q{idx + 1}: {q.slice(0, 32)}...
                  </button>
                ))}
              </div>
              <div className="flex items-center gap-3">
                <label className="flex items-center gap-1.5">
                  Top-K:
                  <input
                    type="number"
                    min={1}
                    max={10}
                    value={topK}
                    onChange={(e) => setTopK(Number(e.target.value))}
                    className="w-12 px-1.5 py-0.5 rounded bg-slate-950 border border-slate-700 text-slate-200"
                  />
                </label>
                <label className="flex items-center gap-1.5">
                  Queries:
                  <input
                    type="number"
                    min={3}
                    max={5}
                    value={numQueries}
                    onChange={(e) => setNumQueries(Number(e.target.value))}
                    className="w-12 px-1.5 py-0.5 rounded bg-slate-950 border border-slate-700 text-slate-200"
                  />
                </label>
              </div>
            </div>
          </section>
        )}

        {/* TAB 1: CONVERSATIONAL AI & CITATIONS */}
        {activeTab === "console" && (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <div className="lg:col-span-2 space-y-4">
              {!queryResult ? (
                <div className="rounded-xl border border-dashed border-slate-800 bg-slate-900/30 p-10 text-center text-slate-400">
                  <Sparkles className="w-8 h-8 mx-auto mb-3 text-amber-400/70" />
                  <p className="text-sm">
                    Submit a question above to run{" "}
                    <span className="text-slate-200 font-medium">{MODE_LABELS[mode]}</span> against
                    Apex Manufacturing documentation.
                  </p>
                </div>
              ) : (
                <div className="rounded-xl bg-slate-900 border border-slate-800 p-5 space-y-4">
                  <div className="flex items-center justify-between border-b border-slate-800 pb-3">
                    <span className="text-xs font-semibold uppercase tracking-wider text-amber-400">
                      {MODE_LABELS[queryResult.mode]}
                    </span>
                    <div className="flex items-center gap-3 text-xs text-slate-400">
                      <span className="flex items-center gap-1">
                        <Activity className="w-3.5 h-3.5 text-emerald-400" />
                        Total: {queryResult.latency.total_ms} ms
                      </span>
                      <span>Gen: {queryResult.latency.generation_ms} ms</span>
                    </div>
                  </div>
                  <div className="prose prose-invert max-w-none text-sm leading-relaxed whitespace-pre-wrap text-slate-200">
                    {queryResult.answer}
                  </div>

                  {/* Expanded Queries Pill Strip */}
                  {queryResult.expanded_queries.length > 0 && (
                    <div className="pt-3 border-t border-slate-800 space-y-2">
                      <p className="text-xs font-medium text-slate-400">
                        Gemini Expanded Search Queries ({queryResult.expanded_queries.length}):
                      </p>
                      <div className="flex flex-wrap gap-2">
                        {queryResult.expanded_queries.map((eq, i) => (
                          <span
                            key={i}
                            className="text-xs px-2.5 py-1 rounded-full bg-sky-500/10 border border-sky-500/30 text-sky-300"
                          >
                            Q{i + 1}: {eq}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* Source Citation Viewer */}
            <div className="rounded-xl bg-slate-900 border border-slate-800 p-4 space-y-3 h-fit">
              <h2 className="text-sm font-semibold text-white flex items-center gap-2">
                <BookOpen className="w-4 h-4 text-amber-400" />
                Source Citations ({queryResult?.citations.length ?? 0})
              </h2>
              {!queryResult || queryResult.citations.length === 0 ? (
                <p className="text-xs text-slate-500">Citations will appear here after querying.</p>
              ) : (
                <div className="space-y-2.5">
                  {queryResult.citations.map((cit) => (
                    <div
                      key={cit.chunk_id}
                      className="p-3 rounded-lg bg-slate-950 border border-slate-800 space-y-1.5"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-amber-400 truncate">
                          {cit.doc_id}
                        </span>
                        <span className="text-[11px] px-2 py-0.5 rounded bg-slate-800 text-slate-300">
                          Page {cit.page_number}
                        </span>
                      </div>
                      <p className="text-[11px] text-slate-400 truncate">{cit.source_file}</p>
                      <p className="text-xs text-slate-300 leading-snug">{cit.excerpt}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}

        {/* TAB 2: EXPANDED QUERIES, RRF RANKING & CHUNK INSPECTOR */}
        {activeTab === "inspector" && (
          <div className="space-y-6">
            {!queryResult ? (
              <div className="rounded-xl border border-dashed border-slate-800 p-10 text-center text-slate-400 text-sm">
                Run a query first to inspect expanded queries, RRF rank fusion, and chunk scores.
              </div>
            ) : (
              <>
                {/* Expanded Query Fan-out */}
                <div className="rounded-xl bg-slate-900 border border-slate-800 p-5 space-y-3">
                  <h2 className="text-sm font-semibold text-white">
                    1. Expanded Query Fan-Out & Independent Retrieval
                  </h2>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                    {Object.entries(queryResult.per_query_results).map(([q, chunks], idx) => (
                      <div key={idx} className="p-3 rounded-lg bg-slate-950 border border-slate-800 space-y-2">
                        <div className="text-xs font-semibold text-sky-400">{q}</div>
                        <div className="space-y-1">
                          {chunks.slice(0, 3).map((c, rIdx) => (
                            <div key={c.chunk_id} className="flex justify-between text-xs text-slate-300">
                              <span className="truncate">
                                #{rIdx + 1} {c.doc_id} (p.{c.page_number})
                              </span>
                              <span className="text-slate-400 font-mono">sim {c.similarity_score}</span>
                            </div>
                          ))}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* RRF & Rerank Score Table */}
                <div className="rounded-xl bg-slate-900 border border-slate-800 p-5 space-y-3">
                  <h2 className="text-sm font-semibold text-white">
                    2. RRF Ranking & Cross-Encoder Inspector
                  </h2>
                  <div className="space-y-3">
                    {queryResult.retrieved_chunks.map((c, idx) => (
                      <div key={c.chunk_id} className="p-4 rounded-lg bg-slate-950 border border-slate-800 space-y-2">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex items-center gap-2">
                            <span className="w-6 h-6 rounded-full bg-amber-500/20 text-amber-400 text-xs font-bold flex items-center justify-center">
                              {idx + 1}
                            </span>
                            <span className="text-sm font-semibold text-white">{c.source_file}</span>
                            <span className="text-xs px-2 py-0.5 rounded bg-slate-800 text-slate-300">
                              Page {c.page_number}
                            </span>
                          </div>
                          <div className="flex items-center gap-2 text-xs font-mono">
                            <span className="px-2 py-0.5 rounded bg-slate-800 text-sky-300">
                              sim: {c.similarity_score}
                            </span>
                            {c.rrf_score !== null && (
                              <span className="px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-300">
                                RRF: {c.rrf_score.toFixed(5)}
                              </span>
                            )}
                            {c.rerank_score !== null && (
                              <span className="px-2 py-0.5 rounded bg-purple-500/15 text-purple-300">
                                Rerank: {c.rerank_score.toFixed(3)}
                              </span>
                            )}
                          </div>
                        </div>
                        <p className="text-xs text-slate-300 leading-relaxed">{c.text}</p>
                        {Object.keys(c.query_ranks).length > 0 && (
                          <div className="flex flex-wrap gap-1.5 pt-1">
                            {Object.entries(c.query_ranks).map(([q, rank]) => (
                              <span
                                key={q}
                                className="text-[11px] px-2 py-0.5 rounded bg-slate-900 border border-slate-700 text-slate-400"
                              >
                                Rank #{rank} in “{q.slice(0, 35)}...”
                              </span>
                            ))}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              </>
            )}
          </div>
        )}

        {/* TAB 3: BASELINE VS MULTI-QUERY COMPARISON */}
        {activeTab === "compare" && (
          <div className="space-y-4">
            {!compareResult ? (
              <div className="rounded-xl border border-dashed border-slate-800 p-10 text-center text-slate-400 text-sm">
                Click <span className="text-slate-200 font-medium">Compare All 3</span> above to run
                Baseline Single-Query, Multi-Query RRF, and Multi-Query + Reranker side by side.
              </div>
            ) : (
              <>
                <div className="rounded-xl bg-slate-900 border border-slate-800 p-4 flex flex-wrap gap-4 text-xs">
                  <span>
                    Shared chunks:{" "}
                    <strong className="text-sky-400">{compareResult.overlap_chunk_ids.length}</strong>
                  </span>
                  <span>
                    Unique chunks discovered by Multi-Query:{" "}
                    <strong className="text-emerald-400">
                      {compareResult.multi_query_unique_chunks.length}
                    </strong>{" "}
                    ({compareResult.multi_query_unique_chunks.join(", ") || "none"})
                  </span>
                </div>
                <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
                  {[
                    { title: "Baseline Single-Query", data: compareResult.baseline },
                    { title: "Multi-Query + RRF", data: compareResult.multi_query },
                    { title: "Multi-Query + RRF + Rerank", data: compareResult.multi_query_rerank },
                  ].map((col) => (
                    <div
                      key={col.title}
                      className="rounded-xl bg-slate-900 border border-slate-800 p-4 flex flex-col gap-3"
                    >
                      <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                        <h3 className="text-sm font-semibold text-amber-400">{col.title}</h3>
                        <span className="text-xs text-slate-400">{col.data.latency.total_ms} ms</span>
                      </div>
                      <p className="text-xs text-slate-200 whitespace-pre-wrap leading-relaxed flex-1">
                        {col.data.answer}
                      </p>
                      <div className="border-t border-slate-800 pt-2 space-y-1">
                        <p className="text-[11px] font-semibold text-slate-400">Retrieved Sources:</p>
                        {col.data.retrieved_chunks.map((c) => (
                          <div key={c.chunk_id} className="text-[11px] text-slate-300 flex justify-between">
                            <span className="truncate">
                              {c.doc_id} (p.{c.page_number})
                            </span>
                            <span className="font-mono text-slate-400">
                              {c.rerank_score !== null
                                ? `rerank ${c.rerank_score}`
                                : c.rrf_score !== null
                                  ? `rrf ${c.rrf_score.toFixed(4)}`
                                  : `sim ${c.similarity_score}`}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              </>
            )}
          </div>
        )}

        {/* TAB 4: EVALUATION METRICS & CORPUS INSPECTOR */}
        {activeTab === "evaluation" && (
          <div className="space-y-6">
            <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl bg-slate-900 border border-slate-800 p-4">
              <div>
                <h2 className="text-base font-semibold text-white">
                  Benchmark Evaluation Dashboard
                </h2>
                <p className="text-xs text-slate-400">
                  Compares Precision@K, Recall@K, MRR, Answer Faithfulness, and Latency across all 3 approaches.
                </p>
              </div>
              <button
                onClick={handleRunEval}
                disabled={evalLoading}
                className="flex items-center gap-2 px-4 py-2 rounded-lg bg-amber-500 hover:bg-amber-400 disabled:opacity-50 text-slate-950 font-semibold text-sm cursor-pointer"
              >
                <Play className="w-4 h-4" />
                {evalLoading ? "Running Benchmark..." : "Run Full Benchmark"}
              </button>
            </div>

            {evalReport ? (
              <div className="rounded-xl bg-slate-900 border border-slate-800 overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead className="border-b border-slate-800 text-xs uppercase text-slate-400">
                    <tr>
                      <th className="p-4">Approach</th>
                      <th className="p-4">Precision@{evalReport.top_k}</th>
                      <th className="p-4">Recall@{evalReport.top_k}</th>
                      <th className="p-4">MRR</th>
                      <th className="p-4">Faithfulness</th>
                      <th className="p-4">Avg Latency</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800">
                    {(["baseline", "multi_query", "multi_query_rerank"] as RetrievalMode[]).map((m) => {
                      const s = evalReport.summary[m];
                      return (
                        <tr key={m} className="hover:bg-slate-800/40">
                          <td className="p-4 font-medium text-white">{MODE_LABELS[m]}</td>
                          <td className="p-4 font-mono text-sky-300">{s.avg_precision_at_k.toFixed(4)}</td>
                          <td className="p-4 font-mono text-emerald-300">{s.avg_recall_at_k.toFixed(4)}</td>
                          <td className="p-4 font-mono text-amber-300">{s.avg_mrr.toFixed(4)}</td>
                          <td className="p-4 font-mono text-purple-300">
                            {s.avg_faithfulness !== null ? s.avg_faithfulness.toFixed(4) : "N/A"}
                          </td>
                          <td className="p-4 font-mono text-slate-300">{s.avg_latency_ms} ms</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="rounded-xl border border-dashed border-slate-800 p-8 text-center text-sm text-slate-400">
                No evaluation report saved yet. Configure <code className="text-amber-400">GEMINI_API_KEY</code> in{" "}
                <code>.env</code> and click <strong>Run Full Benchmark</strong>.
              </div>
            )}

            {/* Indexed Apex Corpus Documents */}
            <div className="rounded-xl bg-slate-900 border border-slate-800 p-5 space-y-3">
              <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                <FileText className="w-4 h-4 text-sky-400" />
                Apex Manufacturing Indexed Corpus ({docs.length} Documents)
              </h3>
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
                {docs.map((d) => (
                  <div key={d.doc_id} className="p-3 rounded-lg bg-slate-950 border border-slate-800 space-y-1">
                    <div className="text-xs font-bold text-amber-400">{d.doc_id}</div>
                    <div className="text-sm font-medium text-white">{d.title}</div>
                    <div className="text-xs text-slate-400 truncate">{d.source_file}</div>
                    <div className="text-xs text-slate-500 pt-1">
                      {d.pages} pages • {d.chunks} chunks
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
