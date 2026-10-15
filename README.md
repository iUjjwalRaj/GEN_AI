# Generative AI Coursework & Projects

A collection of hands-on Generative AI experiments, RAG pipelines, and agentic workflows built using LangChain, Google Gemini API, and ChromaDB.

---

## 📁 Repository Structure

```
GEN_AI/
├── 001/
│   ├── grounded_tutor.py    # Structured JSON study assistant using Gemini API
│   └── .env.example         # Template environment configuration
│
├── 002-15OCT2026/
│   ├── Binary-Trees-Complete-Course.pdf  # Course document
│   ├── ingest.py            # PDF document loader, text chunker & ChromaDB vector store builder
│   ├── ask.py               # RAG Q&A retrieval chain with LCEL and Gemini chat model
│   ├── db/                  # Persisted ChromaDB vector database (top-k semantic search)
│   └── .env.example         # Template environment configuration
│
├── .gitignore
└── README.md
```

---

## 🚀 Projects Overview

### Session 001: Grounded Tutor
- **Description**: A terse study assistant enforcing structured JSON output (`answer`, `confidence`, `topic`) directly via Google's `google-genai` SDK and system instructions.
- **Run**:
  ```bash
  cd 001
  python3 grounded_tutor.py
  ```

---

### Session 002: Document Ingestion & RAG System
- **Description**: End-to-end Retrieval-Augmented Generation (RAG) system built over the *Binary Trees Complete Course* curriculum:
  - **Document Ingestion (`ingest.py`)**: Uses LangChain's `PyPDFLoader` to parse the 105-page course, splits it into 500-character chunks (50 overlap) with `RecursiveCharacterTextSplitter`, embeds them using `models/gemini-embedding-001`, and persists into a local `Chroma` vector database.
  - **Interactive Q&A Chain (`ask.py`)**: Implements an interactive terminal RAG chain with LangChain Expression Language (LCEL), pulling the top 3 most relevant chunks and synthesizing grounded answers with `gemini-3.5-flash`.
- **Run**:
  ```bash
  cd 002-15OCT2026
  
  # Step 1: Ingest document into vector store
  python3 ingest.py

  # Step 2: Query the course material interactively
  python3 ask.py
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
   pip install langchain langchain-community langchain-google-genai chromadb pypdf python-dotenv google-genai
   ```

3. **Configure API Keys**:
   Create a `.env` file in the project folder with your Gemini API key:
   ```env
   GOOGLE_API_KEY="your-gemini-api-key"
   GEMINI_API_KEY="your-gemini-api-key"
   ```
