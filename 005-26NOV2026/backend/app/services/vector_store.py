"""Embedding generation and ChromaDB persistent vector store."""

from pathlib import Path
from typing import Protocol
import chromadb
from google import genai
from sentence_transformers import SentenceTransformer

from app.config import Settings, get_settings
from app.logging_config import get_logger
from app.models.schemas import DocumentInfo, RetrievedChunk, TextChunk

logger = get_logger(__name__)


class EmbeddingBackend(Protocol):
    """Protocol for embedding providers."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class LocalSentenceTransformerEmbedder:
    """Local reproducible embeddings using sentence-transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        vector = self._model.encode([text], normalize_embeddings=True, show_progress_bar=False)[0]
        return vector.tolist()


class GeminiEmbedder:
    """Google Gemini API embedding provider."""

    def __init__(self, api_key: str, model_name: str = "gemini-embedding-001") -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required when EMBEDDING_PROVIDER=gemini")
        self.model_name = model_name
        self._client = genai.Client(api_key=api_key)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        response = self._client.models.embed_content(model=self.model_name, contents=texts)
        return [list(e.values) for e in response.embeddings]

    def embed_query(self, text: str) -> list[float]:
        response = self._client.models.embed_content(model=self.model_name, contents=text)
        return list(response.embeddings[0].values)


def create_embedder(settings: Settings | None = None) -> EmbeddingBackend:
    """Instantiate configured embedding backend."""
    cfg = settings or get_settings()
    if cfg.embedding_provider == "gemini":
        return GeminiEmbedder(api_key=cfg.gemini_api_key, model_name=cfg.gemini_embedding_model)
    return LocalSentenceTransformerEmbedder(model_name=cfg.local_embedding_model)


class VectorStoreService:
    """Manages ChromaDB collection for chunk storage and semantic retrieval."""

    def __init__(
        self,
        chroma_dir: Path | None = None,
        collection_name: str | None = None,
        embedder: EmbeddingBackend | None = None,
        settings: Settings | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self.chroma_dir = chroma_dir or cfg.resolve_path(cfg.chroma_dir)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name or cfg.chroma_collection
        self.embedder = embedder or create_embedder(cfg)

        self._client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def reset_collection(self) -> None:
        """Delete and recreate the ChromaDB collection for clean reproducible ingestion."""
        try:
            self._client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return self._collection.count()

    def upsert_chunks(self, chunks: list[TextChunk]) -> int:
        """Embed and upsert TextChunks into ChromaDB."""
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed_documents(texts)
        ids = [c.chunk_id for c in chunks]
        metadatas = [
            {
                "doc_id": c.doc_id,
                "source_file": c.source_file,
                "title": c.title,
                "page_number": int(c.page_number),
                "chunk_index": int(c.chunk_index),
            }
            for c in chunks
        ]
        self._collection.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)
        logger.info(
            "Upserted chunks to ChromaDB",
            extra={"extra_fields": {"collection": self.collection_name, "count": len(chunks)}},
        )
        return len(chunks)

    def query(self, query_text: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Retrieve top_k chunks for a single query string."""
        total = self._collection.count()
        if total == 0:
            return []

        k = min(top_k, total)
        query_embedding = self.embedder.embed_query(query_text)
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for rank, (chunk_id, text, meta, dist) in enumerate(zip(ids, docs, metas, dists), start=1):
            similarity = max(0.0, 1.0 - float(dist))
            retrieved.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    doc_id=str(meta.get("doc_id", "")),
                    source_file=str(meta.get("source_file", "")),
                    title=str(meta.get("title", "")),
                    page_number=int(meta.get("page_number", 1)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    text=text,
                    similarity_score=round(similarity, 4),
                    query_ranks={query_text: rank},
                    matched_queries=[query_text],
                )
            )
        return retrieved

    def list_documents(self) -> list[DocumentInfo]:
        """Summarize indexed documents, page counts, and chunk counts."""
        total = self._collection.count()
        if total == 0:
            return []

        data = self._collection.get(include=["metadatas"])
        metas = data.get("metadatas") or []

        by_doc: dict[str, dict] = {}
        for meta in metas:
            doc_id = str(meta.get("doc_id", ""))
            if doc_id not in by_doc:
                by_doc[doc_id] = {
                    "doc_id": doc_id,
                    "source_file": str(meta.get("source_file", "")),
                    "title": str(meta.get("title", "")),
                    "pages": set(),
                    "chunks": 0,
                }
            by_doc[doc_id]["pages"].add(int(meta.get("page_number", 1)))
            by_doc[doc_id]["chunks"] += 1

        return [
            DocumentInfo(
                doc_id=info["doc_id"],
                source_file=info["source_file"],
                title=info["title"],
                pages=len(info["pages"]),
                chunks=info["chunks"],
            )
            for info in sorted(by_doc.values(), key=lambda x: x["doc_id"])
        ]
