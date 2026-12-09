"""Parent-child chunking and ChromaDB retrieval for the Reddit mental-health corpus."""

from reddit_chunking.config import ChunkingConfig, CorpusSource, RetrievalConfig, default_corpus_sources
from reddit_chunking.models import AnswerRecord, ChildChunk, MatchedChunk, ParentThread, SearchResult
from reddit_chunking.pipeline import ParentChildIndexer, build_child_chunks
from reddit_chunking.retriever import ParentChildRetriever

__all__ = [
    "AnswerRecord",
    "ChildChunk",
    "ChunkingConfig",
    "CorpusSource",
    "MatchedChunk",
    "ParentChildIndexer",
    "ParentChildRetriever",
    "ParentThread",
    "RetrievalConfig",
    "SearchResult",
    "build_child_chunks",
    "default_corpus_sources",
]
