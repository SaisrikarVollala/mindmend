"""Knowledge Graph retriever using cached semantic node vectors and n-hop traversal."""

from dataclasses import dataclass
import json
from pathlib import Path
import re

from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
import networkx as nx
import numpy as np

from medical_books.config import BookPipelineConfig

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class CitedTriple:
    """A Knowledge Graph edge along with its source book/section citation."""

    node_head: str
    edge: str
    node_tail: str
    chunk_id: str
    book: str
    section_path: str


@dataclass(frozen=True)
class KGRetrievalResult:
    """Matched nodes, traversed triples, and deduplicated cited chunk IDs."""

    matched_nodes: list[str]
    triples: list[CitedTriple]
    cited_chunk_ids: list[str]


class KnowledgeGraphRetriever:
    """Queries the saved NetworkX Knowledge Graph via cached semantic node vectors."""

    def __init__(
        self,
        kg_path: Path | None = None,
        config: BookPipelineConfig | None = None,
        min_similarity: float = 0.40,
        node_vectors_path: Path | None = None,
    ) -> None:
        self.config = config or BookPipelineConfig()
        self.min_similarity = min_similarity
        target_path = kg_path or self.config.kg_output_path
        data = json.loads(target_path.read_text(encoding="utf-8"))
        self.graph = nx.node_link_graph(data, directed=True, multigraph=True, edges="edges")

        self._embed_fn = DefaultEmbeddingFunction()
        self._node_keys: list[str] = list(self.graph.nodes())
        self._vectors_path = node_vectors_path or target_path.with_name("node_embeddings.npz")
        self._node_matrix = self._load_or_build_node_vectors()

    def _load_or_build_node_vectors(self) -> np.ndarray:
        """Load cached KG node embeddings from disk, or build and save them once."""
        if not self._node_keys:
            return np.empty((0, 0), dtype=np.float32)

        if self._vectors_path.exists():
            cached = np.load(self._vectors_path, allow_pickle=False)
            cached_keys = cached["node_keys"].tolist()
            if cached_keys == self._node_keys:
                return np.asarray(cached["embeddings"], dtype=np.float32)

        node_labels = [
            str(self.graph.nodes[k].get("label", k)) for k in self._node_keys
        ]
        raw_vecs = np.asarray(self._embed_fn(node_labels), dtype=np.float32)
        norms = np.linalg.norm(raw_vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        matrix = raw_vecs / norms

        self._vectors_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            self._vectors_path,
            node_keys=np.asarray(self._node_keys),
            embeddings=matrix,
        )
        return matrix

    def match_nodes(self, query: str, max_matches: int = 6) -> list[str]:
        """Find the most semantically similar graph nodes across each sentence of ``query``."""
        if not self._node_keys:
            return []

        parts = [s.strip() for s in _SENTENCE_SPLIT_RE.split(query) if s.strip()]
        if not parts:
            parts = [query]

        # Embed each sentence separately so multi-topic queries (e.g., ADHD + OCD)
        # don't average out into a single dominant topic.
        q_vecs = np.asarray(self._embed_fn(parts), dtype=np.float32)
        q_norms = np.linalg.norm(q_vecs, axis=1, keepdims=True)
        q_norms[q_norms == 0] = 1.0
        q_vecs = q_vecs / q_norms

        best_per_node: dict[str, float] = {}
        per_sentence = max(2, max_matches // len(parts) + 1)

        for q_vec in q_vecs:
            sims = self._node_matrix @ q_vec
            top_indices = np.argsort(sims)[::-1][:per_sentence]
            for idx in top_indices:
                score = float(sims[int(idx)])
                if score < self.min_similarity:
                    continue
                key = self._node_keys[int(idx)]
                if key not in best_per_node or score > best_per_node[key]:
                    best_per_node[key] = score

        ranked = sorted(best_per_node, key=lambda k: best_per_node[k], reverse=True)
        return ranked[:max_matches]

    def search(
        self,
        query: str,
        hops: int = 2,
        max_triples: int = 40,
    ) -> KGRetrievalResult:
        """Match similar entities in ``query``, traverse ``hops`` neighbors, and return citations."""
        seed_nodes = self.match_nodes(query)
        if not seed_nodes:
            return KGRetrievalResult(matched_nodes=[], triples=[], cited_chunk_ids=[])

        frontier: list[str] = list(seed_nodes)
        visited_nodes = set(seed_nodes)
        triples: list[CitedTriple] = []
        seen_edges: set[tuple[str, str, str, str]] = set()

        for _ in range(max(1, hops)):
            next_frontier: list[str] = []
            seen_next: set[str] = set()
            for node in frontier:
                edges = list(self.graph.out_edges(node, data=True)) + list(
                    self.graph.in_edges(node, data=True)
                )
                for src, dst, attrs in edges:
                    edge_label = str(attrs.get("edge", ""))
                    chunk_id = str(attrs.get("chunk_id", ""))
                    sig = (src, edge_label, dst, chunk_id)
                    if sig in seen_edges:
                        continue
                    seen_edges.add(sig)

                    citation = attrs.get("citation", {})
                    head_label = str(self.graph.nodes[src].get("label", src))
                    tail_label = str(self.graph.nodes[dst].get("label", dst))
                    triples.append(
                        CitedTriple(
                            node_head=head_label,
                            edge=edge_label,
                            node_tail=tail_label,
                            chunk_id=chunk_id,
                            book=str(citation.get("book", "")),
                            section_path=str(citation.get("section_path", "")),
                        )
                    )
                    for neighbor in (src, dst):
                        if neighbor not in visited_nodes and neighbor not in seen_next:
                            seen_next.add(neighbor)
                            next_frontier.append(neighbor)
                    if len(triples) >= max_triples:
                        break
                if len(triples) >= max_triples:
                    break
            visited_nodes |= seen_next
            frontier = next_frontier
            if not frontier or len(triples) >= max_triples:
                break

        cited_ids = list(dict.fromkeys(t.chunk_id for t in triples if t.chunk_id))
        return KGRetrievalResult(
            matched_nodes=seed_nodes,
            triples=triples,
            cited_chunk_ids=cited_ids,
        )
