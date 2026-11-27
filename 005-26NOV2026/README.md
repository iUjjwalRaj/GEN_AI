# FactoryIQ: Multi-Query RAG for Industrial Operations

**FactoryIQ** is an industry-oriented Multi-Query Retrieval-Augmented Generation (RAG) system built for **Apex Manufacturing Industries**. It solves the "terminology gap" and multi-aspect retrieval challenges in industrial maintenance, safety (LOTO), quality control, and PLC/VFD fault diagnostics by combining **Google Gemini query expansion**, **ChromaDB semantic search**, **Reciprocal Rank Fusion (RRF)**, and optional **Cross-Encoder reranking**.

---

## Architecture Overview

```text
User Question ("My CNC spindle is shaking and getting hot...")
   │
   ├──► [1. Baseline Single-Query RAG]
   │       └──► Embed Question ──► ChromaDB Top-K ──► Gemini Grounded Answer
   │
   └──► [2. Multi-Query RAG] & [3. Multi-Query + Cross-Encoder Reranker]
           │
           ▼
     Gemini Query Expander (3–5 diverse technical queries)
           │
           ▼
     Independent ChromaDB Retrieval (Top-K per expanded query)
           │
           ▼
     Reciprocal Rank Fusion (RRF):  score(d) = Σ 1 / (k + rank_q(d))
           │
           ├──► [Optional] Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2)
           │
           ▼
     Gemini Grounded Answer + Inline Citations [source_file, p. X]
```

---

## Viva-Ready Algorithm Guide

1. **PDF Ingestion (`backend/app/services/pdf_ingestion.py`)**:
   - Uses **PyMuPDF (`pymupdf`)** to extract text page-by-page while preserving `doc_id`, `source_file`, `title`, and `page_number`.
   - Strips repeated header/footer artifacts and normalizes whitespace while keeping paragraph boundaries (`\n\n`).

2. **Recursive Text Chunking (`backend/app/services/chunker.py`)**:
   - Splits text hierarchically using `["\n\n", "\n", ". ", " ", ""]` so paragraphs and sentences stay intact whenever possible.
   - Configurable `CHUNK_SIZE` (default `600` chars) and `CHUNK_OVERLAP` (default `120` chars) prevent context loss at chunk boundaries.

3. **Embeddings & ChromaDB (`backend/app/services/vector_store.py`)**:
   - Supports both local `sentence-transformers` (`all-MiniLM-L6-v2`) and Google Gemini embeddings (`gemini-embedding-001`) via `EMBEDDING_PROVIDER` in `.env`.
   - Stores vectors and metadata in persistent **ChromaDB** (`cosine` similarity space).

4. **Gemini Multi-Query Expansion (`backend/app/services/query_expander.py`)**:
   - Operators often describe symptoms colloquially (*"spindle shaking and hot"*), whereas manuals use formal terms (*"ISO 10816-3 axial vibration RMS"*, *"bearing thermal excursion"*).
   - Gemini rewrites each question into **3–5 diverse search queries** covering formal terminology, component IDs/fault codes, diagnostics, and safety thresholds.

5. **Reciprocal Rank Fusion (`backend/app/services/rrf.py`)**:
   - Combines independent ranked lists without needing score calibration across queries:
     $$\text{RRF}(d) = \sum_{q \in Q} \frac{1}{k + \text{rank}_q(d)} \quad (k = 60)$$
   - Documents appearing consistently across multiple expanded queries rise to the top; duplicates are merged with full per-query rank provenance.

6. **Optional Cross-Encoder Reranking (`backend/app/services/reranker.py`)**:
   - Bi-encoders embed query and chunk independently (fast, approximate).
   - A **Cross-Encoder** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) attends jointly over `(question, chunk_text)` pairs for high-precision final ranking of the RRF candidate pool.

7. **Evaluation Metrics (`backend/app/services/evaluator.py`)**:
   - **Precision@K**: Fraction of top-K retrieved chunks matching expected `(source_file, page_number)`.
   - **Recall@K**: Fraction of expected `(source_file, page_number)` sources found in top-K.
   - **MRR (Mean Reciprocal Rank)**: $1 / \text{rank}$ of the first relevant source.
   - **Answer Faithfulness**: Gemini-as-judge score ($0.0$–$1.0$) verifying claims against retrieved passages.
   - **Latency**: Per-stage breakdown (`query_expansion_ms`, `retrieval_ms`, `rrf_ms`, `rerank_ms`, `generation_ms`).

---

## Project Structure

```text
├── backend/app/
│   ├── api/routes.py               # FastAPI endpoints (/health, /ingest, /query, /compare, /evaluation/*)
│   ├── models/schemas.py           # Pydantic request/response schemas
│   ├── services/
│   │   ├── pdf_ingestion.py        # PyMuPDF extraction & cleaning
│   │   ├── chunker.py              # Recursive text splitter with overlap
│   │   ├── vector_store.py         # ChromaDB + embeddings
│   │   ├── gemini_client.py        # google-genai SDK wrapper
│   │   ├── query_expander.py       # Gemini 3–5 query expansion
│   │   ├── rrf.py                  # Reciprocal Rank Fusion
│   │   ├── reranker.py             # Cross-Encoder reranking
│   │   ├── rag_pipeline.py         # Baseline, Multi-Query, and Rerank pipelines + citations
│   │   └── evaluator.py            # Precision@K, Recall@K, MRR, Faithfulness, Latency
│   ├── config.py                   # Environment variable settings
│   ├── logging_config.py           # Structured JSON logging
│   └── main.py                     # FastAPI app + CORS
├── frontend/                       # React + Vite + TypeScript + Tailwind CSS dashboard
├── scripts/
│   ├── generate_corpus.py          # Generates 5 Apex Manufacturing PDFs
│   └── run_evaluation.py           # Ingests corpus & runs 3-way benchmark evaluation
├── data/
│   ├── corpus_pdfs/                # 5 synthetic Apex Manufacturing PDFs
│   └── benchmark/benchmark_dataset.json
└── tests/                          # Pytest unit & API test suite
```

---

## Setup & Execution

### 1. Configure Environment Variables
```bash
cp .env.example .env
# Edit .env and set your real GEMINI_API_KEY
```

### 2. Install Backend Dependencies & Generate Corpus
```bash
uv sync --extra dev
uv run python scripts/generate_corpus.py
```

### 3. Run Unit & API Tests
```bash
uv run pytest -v
```

### 4. Start the Backend API
```bash
PYTHONPATH=backend uv run uvicorn app.main:app --reload --port 8000
```

### 5. Start the React + Vite Frontend
```bash
cd frontend
npm install
npm run dev
```
Open **http://localhost:5173** in your browser, click **Re-Ingest PDFs** (if not already indexed), and start querying or comparing approaches!

### 6. Run Full 3-Way Evaluation Report (requires `GEMINI_API_KEY` in `.env`)
```bash
uv run python scripts/run_evaluation.py
```
This outputs `data/reports/evaluation_report.json` and `data/reports/evaluation_report.md`.
