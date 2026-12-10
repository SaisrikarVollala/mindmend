"""Query-time ChromaDB child search, parent-level MMR, and thread reconstruction."""

from pathlib import Path

import chromadb
import numpy as np

from reddit_chunking.config import RetrievalConfig
from reddit_chunking.models import ChildChunk, MatchedChunk, ParentThread, SearchResult
from reddit_chunking.pipeline import deserialize_top_answers


def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)


def _select_parents_mmr(
    best_scores: dict[str, float],
    parent_vectors: dict[str, np.ndarray],
    top_k: int,
    mmr_lambda: float,
) -> list[str]:
    """Select ``top_k`` diverse parent IDs using Maximal Marginal Relevance."""
    remaining = sorted(best_scores, key=lambda pid: best_scores[pid], reverse=True)
    if not remaining:
        return []

    # Always pick the highest-scoring parent first.
    selected: list[str] = [remaining.pop(0)]

    while remaining and len(selected) < top_k:
        best_pid = ""
        best_mmr = float("-inf")

        for pid in remaining:
            relevance = best_scores[pid]
            max_redundancy = max(
                _cosine_similarity(parent_vectors[pid], parent_vectors[sel_pid])
                for sel_pid in selected
            )
            mmr_score = mmr_lambda * relevance - (1.0 - mmr_lambda) * max_redundancy
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_pid = pid

        selected.append(best_pid)
        remaining.remove(best_pid)

    return selected


class ParentChildRetriever:
    """Searches child chunks in ChromaDB and returns diverse parent Q&A threads."""

    def __init__(
        self,
        index_dir: Path | None = None,
        client: chromadb.ClientAPI | None = None,
        config: RetrievalConfig | None = None,
    ) -> None:
        self.config = config or RetrievalConfig()
        if client is None:
            if index_dir is None:
                raise ValueError("Provide either index_dir or an existing ChromaDB client.")
            client = chromadb.PersistentClient(path=str(index_dir))

        self.client = client
        self.parents_col = client.get_collection(name=self.config.parents_collection)
        self.children_col = client.get_collection(name=self.config.children_collection)

    def _score_chunk(self, chunk_type: str, similarity: float) -> float:
        weight = self.config.chunk_type_weights.get(chunk_type, 1.0)
        return similarity * weight

    def _fetch_parents(self, parent_ids: list[str]) -> dict[str, ParentThread]:
        if not parent_ids:
            return {}

        fetched = self.parents_col.get(ids=parent_ids, include=["metadatas"])
        parents: dict[str, ParentThread] = {}
        for pid, meta in zip(fetched["ids"], fetched["metadatas"] or []):
            if meta is None:
                continue
            parents[pid] = ParentThread(
                parent_id=str(meta["parent_id"]),
                disease=str(meta["disease"]),
                title=str(meta["title"]),
                body=str(meta["body"]),
                score=int(meta["score"]),
                top_answers=deserialize_top_answers(str(meta.get("top_answers_json", ""))),
            )
        return parents

    def search(
        self,
        query: str,
        top_k: int = 10,
        disease: str | None = None,
    ) -> list[SearchResult]:
        """Retrieve top ``top_k`` diverse parent threads for ``query``."""
        total_children = self.children_col.count()
        if top_k <= 0 or total_children == 0:
            return []

        n_results = min(total_children, top_k * self.config.candidate_multiplier)
        where_filter = {"disease": disease} if disease else None

        response = self.children_col.query(
            query_texts=[query],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances", "embeddings"],
        )

        ids = (response.get("ids") or [[]])[0]
        docs = (response.get("documents") or [[]])[0]
        metas = (response.get("metadatas") or [[]])[0]
        distances = (response.get("distances") or [[]])[0]
        embeddings = (response.get("embeddings") or [[]])[0]

        grouped_hits: dict[str, list[MatchedChunk]] = {}
        best_scores: dict[str, float] = {}
        parent_vectors: dict[str, np.ndarray] = {}

        for chunk_id, doc, meta, dist, emb in zip(ids, docs, metas, distances, embeddings):
            if meta is None:
                continue

            parent_id = str(meta["parent_id"])
            chunk_type = str(meta["chunk_type"])
            # ChromaDB cosine space returns distance = 1 - cosine_similarity.
            similarity = 1.0 - float(dist)
            weighted = self._score_chunk(chunk_type, similarity)

            chunk = ChildChunk(
                chunk_id=chunk_id,
                parent_id=parent_id,
                chunk_type=chunk_type,  # type: ignore[arg-type]
                text=doc or "",
                disease=str(meta.get("disease", "")),
                comment_id=str(meta.get("comment_id", "")),
                comment_score=int(meta.get("comment_score", 0)),
            )
            if parent_id not in grouped_hits:
                grouped_hits[parent_id] = []
            grouped_hits[parent_id].append(MatchedChunk(chunk=chunk, similarity=similarity))

            prev = best_scores.get(parent_id)
            if prev is None or weighted > prev:
                best_scores[parent_id] = weighted
                parent_vectors[parent_id] = np.asarray(emb, dtype=np.float32)

        if self.config.use_mmr:
            ranked_parent_ids = _select_parents_mmr(
                best_scores=best_scores,
                parent_vectors=parent_vectors,
                top_k=top_k,
                mmr_lambda=self.config.mmr_lambda,
            )
        else:
            ranked_parent_ids = sorted(
                best_scores,
                key=lambda pid: best_scores[pid],
                reverse=True,
            )[:top_k]

        parents_by_id = self._fetch_parents(ranked_parent_ids)
        results: list[SearchResult] = []
        for pid in ranked_parent_ids:
            parent = parents_by_id.get(pid)
            if parent is None:
                continue
            matches = sorted(
                grouped_hits[pid],
                key=lambda item: item.similarity,
                reverse=True,
            )
            results.append(
                SearchResult(
                    parent=parent,
                    score=best_scores[pid],
                    matched_chunks=matches,
                )
            )
        return results
