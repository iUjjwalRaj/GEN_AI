"""Optional Cross-Encoder reranking stage for fused retrieval candidates."""

from typing import Protocol
from sentence_transformers import CrossEncoder

from app.logging_config import get_logger
from app.models.schemas import RetrievedChunk

logger = get_logger(__name__)


class CrossEncoderProtocol(Protocol):
    def predict(self, pairs: list[tuple[str, str]]) -> list[float]: ...


class CrossEncoderReranker:
    """Reranks retrieved chunks against the original user question using a Cross-Encoder."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        model: CrossEncoderProtocol | None = None,
    ) -> None:
        self.model_name = model_name
        self._model: CrossEncoderProtocol | None = model

    def _get_model(self) -> CrossEncoderProtocol:
        if self._model is None:
            logger.info("Loading CrossEncoder model", extra={"extra_fields": {"model": self.model_name}})
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Score (question, chunk.text) pairs and return chunks sorted by rerank_score."""
        if not chunks:
            return []

        model = self._get_model()
        pairs = [(question, chunk.text) for chunk in chunks]
        scores = model.predict(pairs)

        reranked = [
            chunk.model_copy(update={"rerank_score": round(float(score), 4)})
            for chunk, score in zip(chunks, scores)
        ]
        reranked.sort(key=lambda c: c.rerank_score if c.rerank_score is not None else float("-inf"), reverse=True)

        if top_k is not None:
            return reranked[:top_k]
        return reranked
