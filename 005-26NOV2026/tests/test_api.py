"""FastAPI endpoint tests using TestClient."""

from fastapi.testclient import TestClient
from app.api.routes import get_pipeline
from app.main import app
from app.models.schemas import DocumentInfo, RetrievalMode, RetrievedChunk
from app.services.rag_pipeline import RAGPipeline


class StubVectorStore:
    collection_name = "test_collection"

    def count(self) -> int:
        return 1

    def list_documents(self) -> list[DocumentInfo]:
        return [
            DocumentInfo(
                doc_id="APEX-SOP-101",
                source_file="APEX-SOP-101_CNC_Spindle_Maintenance.pdf",
                title="CNC Spindle Maintenance",
                pages=3,
                chunks=6,
            )
        ]

    def query(self, query_text: str, top_k: int = 5) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                chunk_id="APEX-SOP-101_p1_c0",
                doc_id="APEX-SOP-101",
                source_file="APEX-SOP-101_CNC_Spindle_Maintenance.pdf",
                title="CNC Spindle Maintenance",
                page_number=1,
                chunk_index=0,
                text="Acceptable vibration <= 1.8 mm/s RMS.",
                similarity_score=0.92,
            )
        ]


class StubGemini:
    def generate_text(self, prompt: str, system_instruction: str | None = None, temperature: float = 0.2) -> str:
        if "Generate exactly" in prompt:
            return '["CNC spindle vibration limit", "ISO 10816-3 spindle RMS", "bearing thermal alarm"]'
        return "Vibration limit is <= 1.8 mm/s RMS [APEX-SOP-101_CNC_Spindle_Maintenance.pdf, p. 1]."


class StubReranker:
    def rerank(self, question: str, chunks: list[RetrievedChunk], top_k: int | None = None) -> list[RetrievedChunk]:
        return [c.model_copy(update={"rerank_score": 3.1}) for c in chunks[:top_k]]


def test_health_documents_and_query_endpoints():
    stub_pipeline = RAGPipeline(
        vector_store=StubVectorStore(),  # type: ignore[arg-type]
        gemini_client=StubGemini(),  # type: ignore[arg-type]
        reranker=StubReranker(),  # type: ignore[arg-type]
    )
    app.dependency_overrides[get_pipeline] = lambda: stub_pipeline
    try:
        client = TestClient(app)

        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        docs = client.get("/api/documents")
        assert docs.status_code == 200
        assert len(docs.json()) == 1

        resp = client.post(
            "/api/query",
            json={
                "question": "What is the spindle vibration limit?",
                "mode": RetrievalMode.MULTI_QUERY_RERANK.value,
                "top_k": 3,
                "num_expanded_queries": 3,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["expanded_queries"]) == 3
        assert len(body["citations"]) == 1
    finally:
        app.dependency_overrides.clear()
