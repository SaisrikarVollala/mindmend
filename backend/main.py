"""FastAPI backend serving the MindMend RAG pipeline via a single POST endpoint."""

from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag.qa_pipeline import MindMendRAG

_pipeline: MindMendRAG | None = None


def get_pipeline() -> MindMendRAG:
    """Return the shared MindMendRAG instance, initializing it if needed."""
    global _pipeline
    if _pipeline is None:
        _pipeline = MindMendRAG()
    return _pipeline


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Preload the RAG pipeline on server startup."""
    get_pipeline()
    yield


app = FastAPI(title="MindMend API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "OPTIONS"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    """Incoming user query payload."""

    query: str = Field(..., min_length=1, description="User question for MindMend.")
    reddit_top_k: int = Field(default=3, ge=1, le=20)
    book_top_k: int = Field(default=3, ge=1, le=20)
    kg_hops: int = Field(default=2, ge=1, le=4)


class Citation(BaseModel):
    """Medical book citation returned alongside the generated answer."""

    chunk_id: str
    book: str
    section_path: str


class QueryResponse(BaseModel):
    """Structured answer and medical citations returned to the client."""

    answer: str
    citations: list[Citation]


@app.post("/api/query", response_model=QueryResponse)
def ask_mindmend(
    payload: QueryRequest,
    pipeline: Annotated[MindMendRAG, Depends(get_pipeline)],
) -> QueryResponse:
    """Answer a user query using the MindMend RAG pipeline."""
    cleaned_query = payload.query.strip()
    if not cleaned_query:
        raise HTTPException(status_code=422, detail="Query must not be empty.")

    result = pipeline.answer(
        query=cleaned_query,
        reddit_top_k=payload.reddit_top_k,
        book_top_k=payload.book_top_k,
        kg_hops=payload.kg_hops,
    )

    citations = [
        Citation(
            chunk_id=chunk.chunk_id,
            book=chunk.book,
            section_path=chunk.section_path,
        )
        for chunk in result.book_chunks
    ]

    return QueryResponse(answer=result.answer, citations=citations)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
