"""Typed domain models for parent Q&A threads, child chunks, and search results."""

from dataclasses import dataclass
from typing import Literal

ChunkType = Literal["title", "body", "answer"]


@dataclass(frozen=True)
class AnswerRecord:
    """A single Reddit comment belonging to a parent submission."""

    comment_id: str
    body: str
    score: int


@dataclass(frozen=True)
class ParentThread:
    """Full parent Q&A thread returned to the caller after retrieval."""

    parent_id: str
    disease: str
    title: str
    body: str
    score: int
    top_answers: list[AnswerRecord]


@dataclass(frozen=True)
class ChildChunk:
    """A focused, embeddable child unit linked back to its parent thread."""

    chunk_id: str
    parent_id: str
    chunk_type: ChunkType
    text: str
    disease: str = ""
    comment_id: str = ""
    comment_score: int = 0


@dataclass(frozen=True)
class MatchedChunk:
    """A child chunk paired with its cosine similarity score."""

    chunk: ChildChunk
    similarity: float


@dataclass(frozen=True)
class SearchResult:
    """A deduplicated parent thread ranked by its best matching child chunks."""

    parent: ParentThread
    score: float
    matched_chunks: list[MatchedChunk]
