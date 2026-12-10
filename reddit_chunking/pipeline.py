"""Parent-child chunk generation and ChromaDB persistence using default embeddings."""

import json
import math
from pathlib import Path
from typing import Iterable

import chromadb
from tqdm import tqdm

from reddit_chunking.config import ChunkingConfig, CorpusSource
from reddit_chunking.loader import load_parent_threads
from reddit_chunking.models import AnswerRecord, ChildChunk, ParentThread
from reddit_chunking.text_utils import (
    TokenCounter,
    chunk_text_by_tokens,
    estimate_token_count,
)


def serialize_top_answers(answers: list[AnswerRecord]) -> str:
    """Serialize top answers to JSON for storage in ChromaDB parent metadata."""
    return json.dumps(
        [{"comment_id": a.comment_id, "body": a.body, "score": a.score} for a in answers],
        ensure_ascii=False,
    )


def deserialize_top_answers(raw_json: str) -> list[AnswerRecord]:
    """Deserialize top answers from ChromaDB parent metadata."""
    if not raw_json:
        return []
    return [
        AnswerRecord(
            comment_id=item["comment_id"],
            body=item["body"],
            score=int(item["score"]),
        )
        for item in json.loads(raw_json)
    ]


def build_child_chunks(
    thread: ParentThread,
    config: ChunkingConfig,
    count_tokens: TokenCounter = estimate_token_count,
) -> list[ChildChunk]:
    """Generate title, body, and top-answer child chunks for a parent thread."""
    chunks: list[ChildChunk] = [
        ChildChunk(
            chunk_id=f"{thread.parent_id}__title__0",
            parent_id=thread.parent_id,
            chunk_type="title",
            text=thread.title,
            disease=thread.disease,
        )
    ]

    body_segments = chunk_text_by_tokens(
        thread.body,
        count_tokens=count_tokens,
        max_tokens=config.chunk_max_tokens,
        overlap_tokens=config.chunk_overlap_tokens,
    )
    for idx, segment in enumerate(body_segments):
        chunks.append(
            ChildChunk(
                chunk_id=f"{thread.parent_id}__body__{idx}",
                parent_id=thread.parent_id,
                chunk_type="body",
                text=segment,
                disease=thread.disease,
            )
        )

    for ans_idx, answer in enumerate(thread.top_answers[: config.top_n_answers_chunks]):
        ans_segments = chunk_text_by_tokens(
            answer.body,
            count_tokens=count_tokens,
            max_tokens=config.chunk_max_tokens,
            overlap_tokens=config.chunk_overlap_tokens,
        )
        for seg_idx, segment in enumerate(ans_segments):
            chunks.append(
                ChildChunk(
                    chunk_id=f"{thread.parent_id}__answer_{ans_idx}__{seg_idx}",
                    parent_id=thread.parent_id,
                    chunk_type="answer",
                    text=segment,
                    disease=thread.disease,
                    comment_id=answer.comment_id,
                    comment_score=answer.score,
                )
            )

    return chunks


class ParentChildIndexer:
    """Stores parent Q&A threads and embedded child chunks in ChromaDB."""

    def __init__(
        self,
        config: ChunkingConfig | None = None,
        count_tokens: TokenCounter = estimate_token_count,
    ) -> None:
        self.config = config or ChunkingConfig()
        self.count_tokens = count_tokens

    def _upsert_parents(
        self,
        parents: list[ParentThread],
        collection: chromadb.Collection,
    ) -> None:
        if not parents:
            return

        collection.upsert(
            ids=[p.parent_id for p in parents],
            documents=[f"{p.title}\n\n{p.body}".strip() for p in parents],
            # Dummy 1-D vector avoids running the embedding model on parent records,
            # which are only fetched by ID rather than searched by vector similarity.
            embeddings=[[0.0] for _ in parents],
            metadatas=[
                {
                    "parent_id": p.parent_id,
                    "disease": p.disease,
                    "title": p.title,
                    "body": p.body,
                    "score": p.score,
                    "top_comment_ids": json.dumps([a.comment_id for a in p.top_answers]),
                    "top_answers_json": serialize_top_answers(p.top_answers),
                }
                for p in parents
            ],
        )

    def _upsert_children(
        self,
        chunks: list[ChildChunk],
        collection: chromadb.Collection,
    ) -> None:
        batch_size = self.config.batch_size
        total_batches = math.ceil(len(chunks) / batch_size) if chunks else 0
        for batch_idx in range(total_batches):
            batch = chunks[batch_idx * batch_size : (batch_idx + 1) * batch_size]
            collection.upsert(
                ids=[c.chunk_id for c in batch],
                documents=[c.text for c in batch],
                metadatas=[
                    {
                        "parent_id": c.parent_id,
                        "chunk_type": c.chunk_type,
                        "disease": c.disease,
                        "comment_id": c.comment_id,
                        "comment_score": c.comment_score,
                    }
                    for c in batch
                ],
            )

    def build_index(
        self,
        sources: Iterable[CorpusSource],
        output_dir: Path | None = None,
        client: chromadb.ClientAPI | None = None,
        limit_per_source: int | None = None,
        flush_every_threads: int = 250,
        reset: bool = True,
    ) -> tuple[int, int]:
        """Chunk and store all ``sources`` in ChromaDB using its default embedding model.

        Returns ``(parent_count, child_chunk_count)`` stored in ChromaDB.
        """
        if client is None:
            if output_dir is None:
                raise ValueError("Provide either output_dir or an existing ChromaDB client.")
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(output_dir))

        if reset:
            for name in (self.config.parents_collection, self.config.children_collection):
                try:
                    client.delete_collection(name)
                except Exception:
                    pass

        parents_col = client.get_or_create_collection(name=self.config.parents_collection)
        children_col = client.get_or_create_collection(
            name=self.config.children_collection,
            metadata={"hnsw:space": "cosine"},
        )

        seen_parents: set[str] = set()
        parent_batch: list[ParentThread] = []
        chunk_batch: list[ChildChunk] = []

        for source in sources:
            threads = load_parent_threads(
                source,
                top_n_answers=self.config.top_n_answers_parent,
                min_post_score=self.config.min_post_score,
                min_body_chars=self.config.min_body_chars,
                limit=limit_per_source,
            )
            progress = tqdm(
                threads,
                desc=f"Indexing {source.disease} ({source.submissions_csv.name})",
                unit="threads",
            )
            for thread in progress:
                if thread.parent_id in seen_parents:
                    continue
                seen_parents.add(thread.parent_id)

                parent_batch.append(thread)
                chunk_batch.extend(
                    build_child_chunks(thread, self.config, count_tokens=self.count_tokens)
                )

                if len(parent_batch) >= flush_every_threads:
                    self._upsert_parents(parent_batch, parents_col)
                    self._upsert_children(chunk_batch, children_col)
                    parent_batch.clear()
                    chunk_batch.clear()

        self._upsert_parents(parent_batch, parents_col)
        self._upsert_children(chunk_batch, children_col)

        return parents_col.count(), children_col.count()
