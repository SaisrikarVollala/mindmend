"""Tests for the single-POST FastAPI backend."""

from dataclasses import dataclass

from fastapi.testclient import TestClient

from backend.main import app, get_pipeline


@dataclass(frozen=True)
class _FakeBookChunk:
    chunk_id: str
    book: str
    section_path: str


@dataclass(frozen=True)
class _FakeRAGResponse:
    answer: str
    book_chunks: list[_FakeBookChunk]


class _FakePipeline:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def answer(
        self,
        query: str,
        reddit_top_k: int = 3,
        book_top_k: int = 3,
        kg_hops: int = 2,
    ) -> _FakeRAGResponse:
        self.calls.append(
            {
                "query": query,
                "reddit_top_k": reddit_top_k,
                "book_top_k": book_top_k,
                "kg_hops": kg_hops,
            }
        )
        return _FakeRAGResponse(
            answer="Here is a supportive, evidence-grounded summary.",
            book_chunks=[
                _FakeBookChunk(
                    chunk_id="dsm5__sec_00012",
                    book="dsm5",
                    section_path="Attention-Deficit/Hyperactivity Disorder > Diagnostic Features",
                )
            ],
        )


def test_post_query_returns_answer_and_citations() -> None:
    fake = _FakePipeline()
    app.dependency_overrides[get_pipeline] = lambda: fake
    try:
        client = TestClient(app)
        resp = client.post("/api/query", json={"query": "  Why do I lose focus?  "})
        assert resp.status_code == 200
        data = resp.json()
        assert data["answer"] == "Here is a supportive, evidence-grounded summary."
        assert len(data["citations"]) == 1
        assert data["citations"][0]["book"] == "dsm5"
        assert fake.calls[0]["query"] == "Why do I lose focus?"
    finally:
        app.dependency_overrides.clear()


def test_blank_query_rejected() -> None:
    fake = _FakePipeline()
    app.dependency_overrides[get_pipeline] = lambda: fake
    try:
        client = TestClient(app)
        resp = client.post("/api/query", json={"query": "   "})
        assert resp.status_code == 422
    finally:
        app.dependency_overrides.clear()


def test_only_post_method_allowed() -> None:
    client = TestClient(app)
    resp = client.get("/api/query")
    assert resp.status_code == 405
