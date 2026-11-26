# Generative AI Coursework & Projects

A collection of hands-on Generative AI experiments, RAG pipelines, chunking analyses, and web chat interfaces built using LangChain, Google Gemini API, ChromaDB, FastAPI, Sentence Transformers, and local Ollama LLMs.

---

## 📁 Repository Structure

```
GEN_AI/
├── 001/
│   ├── grounded_tutor.py                  # Structured JSON study assistant using Gemini API
│   └── .env.example                       # Template environment configuration
│
├── 002-15OCT2026/
│   ├── Binary-Trees-Complete-Course.pdf   # Course document (105 pages)
│   ├── ingest.py                          # PDF document loader, text chunker & ChromaDB vector store builder
│   ├── ask.py                             # RAG Q&A retrieval chain with LCEL and Gemini chat model
│   ├── server.py                          # FastAPI service exposing /ask with CORS & conversation memory
│   ├── index.html                         # Three.js & glassmorphism web chat UI connected to /ask
│   ├── assets/
│   │   └── mahiru.jpg                     # UI avatar asset
│   ├── db/                                # Persisted ChromaDB vector database (top-k semantic search)
│   └── .env.example                       # Template environment configuration
│
├── 003-23NOV2026/
│   ├── LOAD.PY                            # Baseline PDF loading and text chunking pipeline
│   ├── CHUNK_EXPLORER.py                  # Lab 9 comparison of Small, Medium & Large chunk configurations
│   ├── CHUNK_ANALYSIS.md                  # Chunking metrics, trade-offs analysis & Lab 10 prep notes
│   └── .gitignore                         # Excludes private PNR.pdf from Git tracking
│
├── 004-25NOV2026/
│   ├── Test.ipynb                         # End-to-end Parent-Child RAG notebook (cleaning, embeddings, ChromaDB, Ollama)
│   ├── northstar_employee_rulebook_sample.pdf  # Sample employee rulebook PDF
│   └── chroma_db/                         # Persisted ChromaDB vector store for child chunk embeddings
│
├── assets/
│   └── mahiru.jpg                         # Root UI avatar asset
├── index.html                             # Root Three.js & glassmorphism web chat frontend
├── server.py                              # Root FastAPI launcher (delegates to 002-15OCT2026/server.py)
├── .gitignore
└── README.md
```

---

## 🚀 Projects Overview

### Session 001: Grounded Tutor (`001/`)
- **Description**: A terse study assistant enforcing structured JSON output (`answer`, `confidence`, `topic`) directly via Google's `google-genai` SDK and system instructions.
- **Run**:
  ```bash
  cd 001
  python3 grounded_tutor.py
  ```

---

### Session 002: Document Ingestion, RAG API & Web Chat UI (`002-15OCT2026/`)
- **Description**: End-to-end Retrieval-Augmented Generation (RAG) system built over the *Binary Trees Complete Course* curriculum, complete with a FastAPI backend and interactive web frontend:
  - **Document Ingestion (`ingest.py`)**: Uses LangChain's `PyPDFLoader` to parse the 105-page course, splits it into 500-character chunks (50 overlap) with `RecursiveCharacterTextSplitter`, embeds them using `models/gemini-embedding-001`, and persists them into a local `Chroma` vector database (`db/`).
  - **Interactive Q&A Chain (`ask.py`)**: Implements an interactive terminal RAG chain with LangChain Expression Language (LCEL), pulling the top 3 most relevant chunks and synthesizing grounded answers with `gemini-3.5-flash`.
  - **FastAPI Web Service (`server.py` / root `server.py`)**: Wraps the RAG chain into an HTTP API with per-session conversation memory (`RunnableWithMessageHistory`) and CORS enabled for browser frontends. Exposes `GET /` (health check), `POST /ask`, `GET /ask`, and `POST /reset`.
  - **Web Chat Frontend (`index.html`, `assets/mahiru.jpg`)**: Interactive Three.js animated particle background and glassmorphism chat interface (available in both `002-15OCT2026/` and the repository root) connected to `http://localhost:8000/ask`.
- **Run**:
  ```bash
  cd 002-15OCT2026

  # Step 1: Ingest document into vector store
  python3 ingest.py

  # Step 2: Query the course material interactively via terminal
  python3 ask.py

  # Step 3: Run the FastAPI web server for frontend clients
  python3 server.py
  # Or from the repository root:
  # python3 server.py
  # Or with Uvicorn:
  # uvicorn server:app --reload --port 8000

  # Step 4: Open index.html in your browser to chat with the RAG backend
  ```

---

### Session 003: PDF Loading & Chunking Strategy Experiment — Lab 9 (`003-23NOV2026/`)
- **Description**: Evaluates how `RecursiveCharacterTextSplitter` parameters (`chunk_size` and `chunk_overlap`) affect document segmentation, length distributions, metadata preservation, and context boundaries:
  - **Baseline Pipeline (`LOAD.PY`)**: Loads a PDF with `PyPDFLoader`, splits pages using `chunk_size=500` and `chunk_overlap=75`, verifies preserved metadata, and reports chunk length statistics.
  - **Chunking Comparison (`CHUNK_EXPLORER.py`)**: Benchmarks **Small** (`300 / 45`), **Medium** (`800 / 120`), and **Large** (`1500 / 225`) configurations side by side and prints random chunk samples for qualitative inspection.
  - **Analysis Report (`CHUNK_ANALYSIS.md`)**: Documents observed structural behavior, precision vs. completeness trade-offs across chunk sizes, and preparation notes for semantic retrieval.
  - **Privacy Note**: The local sample ticket PDF (`PNR.pdf`) is intentionally excluded from Git via `003-23NOV2026/.gitignore` to avoid committing personal reservation data.
- **Run**:
  ```bash
  cd 003-23NOV2026

  # Run baseline loader & chunking statistics
  python3 LOAD.PY

  # Run Small / Medium / Large chunking comparison
  python3 CHUNK_EXPLORER.py
  ```

---

### Session 004: End-to-End Parent-Child RAG Pipeline (`004-25NOV2026/`)
- **Description**: A Jupyter Notebook (`Test.ipynb`) implementing a hierarchical Parent-Child RAG pipeline over `northstar_employee_rulebook_sample.pdf`:
  - **PDF Extraction & Cleaning**: Extracts page text with `pypdf.PdfReader` and strips repeated headers, footers, page numbers, and extra whitespace using regular expressions.
  - **Parent-Child Chunking**: Segments cleaned pages into numbered policy sections (parent chunks) and splits each parent into 250-character child chunks (50 overlap) linked via `parent_id`.
  - **Local Embeddings & Vector Store (`chroma_db/`)**: Encodes child chunks into 384-dimensional normalized vectors using `sentence-transformers/all-MiniLM-L6-v2` and upserts them into a persistent ChromaDB collection (`northstar_employee_policies`) configured for cosine similarity.
  - **Hierarchical Retrieval & Grounded Generation**: Retrieves the top 3 child chunks per query, maps back to deduplicated full parent sections for rich context, and generates strictly grounded, cited answers via a local Ollama model (with automatic retrieval-only fallback if Ollama is unavailable), evaluated across 5 employee policy test questions.
- **Run**:
  ```bash
  # Open and run 004-25NOV2026/Test.ipynb in Jupyter or VS Code
  jupyter notebook 004-25NOV2026/Test.ipynb
  ```

---

## ⚙️ Setup & Requirements

1. **Clone repository**:
   ```bash
   git clone https://github.com/iUjjwalRaj/GEN_AI.git
   cd GEN_AI
   ```

2. **Install dependencies**:
   ```bash
   pip install langchain langchain-community langchain-text-splitters langchain-google-genai chromadb pypdf python-dotenv google-genai fastapi uvicorn sentence-transformers requests jupyter
   ```

3. **Configure API Keys** *(required for Sessions 001 & 002)*:
   Create a `.env` file in the project folder with your Gemini API key:
   ```env
   GOOGLE_API_KEY="your-gemini-api-key"
   GEMINI_API_KEY="your-gemini-api-key"
   ```

4. **Local Ollama Setup** *(optional, for LLM answer generation in Session 004)*:
   ```bash
   ollama serve
   ollama pull llama3.2
   ```
