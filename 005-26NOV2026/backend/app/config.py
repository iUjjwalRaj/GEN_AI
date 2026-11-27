"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Centralized configuration for FactoryIQ."""

    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Gemini API
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "gemini-embedding-001"

    # Embedding configuration
    embedding_provider: Literal["gemini", "local"] = "local"
    local_embedding_model: str = "all-MiniLM-L6-v2"

    # Chunking & Retrieval
    chunk_size: int = 600
    chunk_overlap: int = 120
    top_k_per_query: int = 5
    final_top_k: int = 5
    rrf_k: int = 60
    enable_reranker: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Storage paths (resolved relative to repo root if relative)
    corpus_dir: str = "data/corpus_pdfs"
    chroma_dir: str = "data/chroma_db"
    chroma_collection: str = "apex_manufacturing_docs"
    benchmark_path: str = "data/benchmark/benchmark_dataset.json"
    reports_dir: str = "data/reports"

    # Logging
    log_level: str = "INFO"

    def resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        return p if p.is_absolute() else ROOT_DIR / p


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
