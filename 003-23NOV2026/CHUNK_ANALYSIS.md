# Lab 9 Chunking Experiment Analysis

## 1. Experiment Objective

The objective of Lab 9 is to evaluate how text chunking parameters (`chunk_size` and `chunk_overlap`) affect document segmentation, chunk counts, length distributions, metadata preservation, and context boundaries when preparing a PDF document for a Retrieval-Augmented Generation (RAG) pipeline.

Previously, `CHUNK_EXPLORER.py` included a hardcoded keyword-matching function (`evaluate_questions()`). That check was removed because exact keyword matching does not perform semantic retrieval and cannot meaningfully measure answer quality. Chunk quality is evaluated here using deterministic structural metrics alongside a manual inspection log (marked pending until manual review is recorded).

---

## 2. PDF Information

- **File**: `PNR.pdf` (located in `003-23NOV2026/`, excluded from Git tracking via `.gitignore`)
- **Document Type**: Sample multi-page reservation/ticket PDF (all personal, passenger, payment, and booking details are intentionally omitted from this report for privacy)
- **Total Pages**: 3
- **Extracted Text Length (via `PyPDFLoader`)**:
  - **Page 1**: 1,841 characters
  - **Page 2**: 5,655 characters
  - **Page 3**: 36 characters
  - **Total extracted characters (before overlap)**: 7,532 characters
- **Metadata Preserved Across Splits**:
  - Per-page/chunk keys preserved by `PyPDFLoader` and `RecursiveCharacterTextSplitter`: `source`, `total_pages`, `page`, `page_label`, and document-level PDF header fields (`producer`, `creator`, `creationdate`, `moddate`, `title`, `author` — values redacted here to avoid exposing personal metadata).
- **Loader Diagnostics Observed**:
  - `pypdf` emitted non-fatal stderr notices: `Ignoring wrong pointing object 7 0 (offset 0)`, `10 0`, `13 0`, and `38 0` while parsing the PDF cross-reference objects.
  - `langchain_community.document_loaders.PyPDFLoader` emitted a `DeprecationWarning` noting that `langchain-community` is being sunset in favor of standalone integration packages.

---

## 3. Chunking Configurations

`CHUNK_EXPLORER.py` evaluates three configurations using `RecursiveCharacterTextSplitter` (`length_function=len`, `separators=["\n\n", "\n", ". ", " ", ""]`):

| Configuration | Chunk Size (chars) | Chunk Overlap (chars) | Overlap Ratio |
|---|---:|---:|---:|
| Small | 300 | 45 | 15% |
| Medium | 800 | 120 | 15% |
| Large | 1500 | 225 | 15% |

For reference, `LOAD.PY` runs a single baseline ingestion check with `CHUNK_SIZE = 500`, `CHUNK_OVERLAP = 75` (15% overlap), and `SEPARATORS = ["\n\n", "\n", " ", ""]`.

---

## 4. Actual Results Obtained

All measurements below were observed directly by running `CHUNK_EXPLORER.py` and `LOAD.PY` against `PNR.pdf` in the existing `.venv` (Python 3.14.6).

### 4.1 `CHUNK_EXPLORER.py` Comparison Summary

| Configuration | Size | Overlap | Total Chunks | Page Breakdown (P1 / P2 / P3) | Avg Length (chars) | Min Length (chars) | Max Length (chars) | Total Chunk Chars |
|---|---:|---:|---:|:---:|---:|---:|---:|---:|
| Small | 300 | 45 | 33 | 8 / 24 / 1 | 234.18 | 36 | 297 | 7,728 |
| Medium | 800 | 120 | 13 | 3 / 9 / 1 | 604.85 | 26 | 783 | 7,863 |
| Large | 1500 | 225 | 8 | 2 / 5 / 1 | 1,029.75 | 36 | 1,482 | 8,238 |

### 4.2 `LOAD.PY` Baseline Reference

| Script | Size | Overlap | Total Chunks | Page Breakdown (P1 / P2 / P3) | Avg Length (chars) | Total Chunk Chars |
|---|---:|---:|---:|:---:|---:|---:|
| `LOAD.PY` | 500 | 75 | 20 | 5 / 14 / 1 | 399.30 | 7,986 |

### 4.3 Observed Structural Behavior

- **Page boundaries remain strict**: Because `PyPDFLoader` returns one `Document` per page and `split_documents()` splits within each `Document`, Page 3 (36 characters) always remains a single 36-character chunk across every configuration.
- **Overlap increases total stored characters**: Compared to the 7,532 raw extracted characters, chunked character totals grow with chunk size and overlap boundaries (`7,728` for Small, `7,863` for Medium, and `8,238` for Large).
- **Random sample inspection**: `CHUNK_EXPLORER.py` prints 5 randomly sampled chunks per configuration on each run (without a fixed random seed, so sampled chunk IDs vary across executions while the aggregate counts and lengths above remain identical).
- **Observed split behavior on `PNR.pdf`**:
  - Under **Small (300 / 45)**, numbered instructions and policy clauses on Page 2 frequently break across multiple chunks, separating conditions from exceptions or contact details.
  - Under **Medium (800 / 120)**, related multi-sentence clauses stay grouped together in most chunks, though a trailing segment near a split boundary created one 26-character minimum chunk.
  - Under **Large (1500 / 225)**, Page 1 fits in 2 chunks and Page 2 in 5 chunks, preserving long policy blocks together while combining distinct document sections (such as summary tables, tax/fare headers, and advisories) inside the same chunk.

---

## 5. Advantages and Disadvantages of Each Chunk Size

| Chunk Size | Advantages | Disadvantages |
|---|---|---|
| **Small (300 / 45)** | - High retrieval granularity for narrow, single-fact fields.<br>- Minimal unrelated noise per retrieved chunk.<br>- Works well when top-*k* retrieval pulls distinct short facts. | - Frequently fragments multi-sentence rules, numbered lists, and table rows.<br>- Produces many chunks (33 vs 8), increasing vector count and context fragmentation.<br>- A single chunk often lacks enough surrounding context for a complete answer. |
| **Medium (800 / 120)** | - Balances focused retrieval with enough surrounding text to keep multi-sentence policies and grouped details together.<br>- Moderate chunk count (13 chunks) with reasonable overlap.<br>- Lower risk of drowning out a specific query in unrelated page text. | - Still splits longer contiguous policy sections or multi-item lists across boundaries.<br>- Can leave occasional short trailing chunks (e.g., 26 chars observed) near split boundaries. |
| **Large (1500 / 225)** | - Preserves broad context and complete multi-clause instructions in fewer chunks (8 total).<br>- Reduces the chance of splitting related sentences across chunks. | - Mixes unrelated topics (booking headers, GST details, instructions, support blocks) in one chunk, adding unnecessary context.<br>- Coarser embeddings: one dense vector must represent many disparate facts, which can hurt semantic match specificity.<br>- Higher character duplication from larger overlaps (225 chars). |

---

## 6. Manual Answer Quality Evaluation

> **Status: PENDING — Manual evaluation has not been performed yet.**
>
> Do not treat automated keyword hits as answer quality. Use the rubric below while manually reviewing sampled/retrieved chunks for representative user questions (without committing personal information from `PNR.pdf` into Git).

### Evaluation Rubric

- **Complete**: A single chunk (or expected top-*k* set) contains all information required to answer the question accurately.
- **Fragmented**: Required facts are split across multiple non-contiguous or partially overlapping chunks, risking incomplete answers.
- **Unnecessary Context**: The chunk contains the answer, but bundles substantial unrelated sections alongside it.

### Manual Recording Table (Pending)

| Test Query Focus (Generic) | Small (300 / 45) | Medium (800 / 120) | Large (1500 / 225) | Manual Notes |
|---|---|---|---|---|
| Primary document identifier / schedule | `PENDING` | `PENDING` | `PENDING` | To be evaluated after Lab 10 semantic retrieval |
| Passenger / booking status summary | `PENDING` | `PENDING` | `PENDING` | To be evaluated after Lab 10 semantic retrieval |
| Waitlist / cancellation / refund rule | `PENDING` | `PENDING` | `PENDING` | To be evaluated after Lab 10 semantic retrieval |
| Customer support / grievance contact info | `PENDING` | `PENDING` | `PENDING` | To be evaluated after Lab 10 semantic retrieval |

---

## 7. Conclusion: Chunking Trade-offs

Lab 9 demonstrates the core RAG chunking trade-off between **retrieval precision** and **context completeness**:

1. **Small chunks (300 / 45)** maximize topical focus per vector, but break multi-sentence rules and structured sections into fragmented pieces, making single-chunk answers incomplete unless multiple adjacent chunks are retrieved.
2. **Large chunks (1500 / 225)** minimize fragmentation by keeping entire sections together, but dilute embedding specificity and introduce unnecessary surrounding context when a user asks a targeted question.
3. **Medium chunks (800 / 120)** (and the `500 / 75` baseline in `LOAD.PY`) provide the strongest starting compromise for structured documents like `PNR.pdf`: most individual clauses stay intact while unrelated sections remain separated.

The optimal choice should be confirmed empirically in **Lab 10** using actual semantic vector retrieval (`top_k = 4`) rather than keyword heuristics.

---

## 8. Lab 10 Readiness & Preparation Recommendations

Lab 10 has **not** been implemented yet. Based on the current Lab 9 structure, the following components and structure are needed before beginning Lab 10:

### 8.1 Core Lab 10 Requirements

- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` generating **384-dimensional** dense embedding vectors locally (verify 384-dim vector length during ingestion).
- **Persistent Vector Store**: **ChromaDB** persisted to a local directory (e.g., `003-23NOV2026/chroma_db/`) so embeddings do not have to be recomputed on every query.
- **Semantic Similarity Search**: Query embedding matched against stored chunk vectors in ChromaDB (replacing all keyword-based tests).
- **Top-K Retrieval**: Retrieve the **top 4** (`k = 4`) most semantically similar chunks along with their preserved `page` / `page_label` metadata.

### 8.2 Recommended Folder Structure (Proposed for Lab 10)

```text
003-23NOV2026/
├── .gitignore              # Add chroma_db/ before persisting vectors
├── PNR.pdf                 # Sample PDF (already ignored in Git)
├── LOAD.PY                 # Lab 9 single-config PDF loader & splitter
├── CHUNK_EXPLORER.py       # Lab 9 chunking comparison experiment
├── CHUNK_ANALYSIS.md       # Lab 9 experiment report & manual log
├── EMBED_STORE.py          # (Lab 10) Chunk -> all-MiniLM-L6-v2 (384-dim) -> ChromaDB
├── RETRIEVE.py             # (Lab 10) Semantic similarity search (top k=4)
└── chroma_db/              # (Lab 10, gitignored) Persistent ChromaDB storage
```

### 8.3 Recommended Dependency Additions (Not Yet Installed)

The shared `GEN_AI/.venv` currently runs **Python 3.14.6** and contains `langchain`, `langchain-community`, `langchain-core`, `langchain-text-splitters`, `pypdf`, `numpy`, `pydantic`, and `python-dotenv`, but does **not** yet include embedding or ChromaDB packages.

For Lab 10, plan to add:
- `sentence-transformers` (for `sentence-transformers/all-MiniLM-L6-v2`)
- `langchain-huggingface` (for `HuggingFaceEmbeddings`, avoiding deprecated community wrappers)
- `chromadb` (persistent local vector store)
- `langchain-chroma` (for LangChain's maintained `Chroma` integration)
- Optional cleanup: `langchain-pypdf` or direct `pypdf` if migrating off the deprecated `langchain-community` `PyPDFLoader` import.

> **Environment Note**: Because the workspace `.venv` uses **Python 3.14.6**, verify prebuilt wheel availability for `chromadb`, `torch`, `onnxruntime`, and `sentence-transformers` before modifying the existing virtual environment.
