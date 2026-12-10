"""Knowledge Graph retriever using semantic node matching and n-hop traversal."""

from dataclasses import dataclass
import json
from pathlib import Path

from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
import networkx as nx
import numpy as np

from medical_books.config import BookPipelineConfig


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
    """Queries the saved NetworkX Knowledge Graph via semantic node similarity."""

    def __init__(
        self,
        kg_path: Path | None = None,
        config: BookPipelineConfig | None = None,
        min_similarity: float = 0.40,
    ) -> None:
        self.config = config or BookPipelineConfig()
        self.min_similarity = min_similarity
        target_path = kg_path or self.config.kg_output_path
        data = json.loads(target_path.read_text(encoding="utf-8"))
        self.graph = nx.node_link_graph(data, directed=True, multigraph=True, edges="edges")

        self._embed_fn = DefaultEmbeddingFunction()
        self._node_keys: list[str] = list(self.graph.nodes())
        node_labels = [
            str(self.graph.nodes[k].get("label", k)) for k in self._node_keys
        ]
        if node_labels:
            raw_vecs = np.asarray(self._embed_fn(node_labels), dtype=np.float32)
            norms = np.linalg.norm(raw_vecs, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self._node_matrix = raw_vecs / norms
        else:
            self._node_matrix = np.empty((0, 0), dtype=np.float32)

    def match_nodes(self, query: str, max_matches: int = 5) -> list[str]:
        """Find the most semantically similar graph nodes to ``query``."""
        if not self._node_keys:
            return []

        q_vec = np.asarray(self._embed_fn([query])[0], dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            return []
        q_vec = q_vec / q_norm

        sims = self._node_matrix @ q_vec
        top_indices = np.argsort(sims)[::-1][:max_matches]
        return [
            self._node_keys[int(idx)]
            for idx in top_indices
            if float(sims[int(idx)]) >= self.min_similarity
        ]

    def search(
        self,
        query: str,
        hops: int = 2,
        max_triples: int = 15,
    ) -> KGRetrievalResult:
        """Match similar entities in ``query``, traverse ``hops`` neighbors, and return citations."""
        seed_nodes = self.match_nodes(query)
        if not seed_nodes:
            return KGRetrievalResult(matched_nodes=[], triples=[], cited_chunk_ids=[])

        frontier = set(seed_nodes)
        visited_nodes = set(seed_nodes)
        triples: list[CitedTriple] = []
        seen_edges: set[tuple[str, str, str, str]] = set()

        for _ in range(max(1, hops)):
            next_frontier: set[str] = set()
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
                    next_frontier.update((src, dst))
                    if len(triples) >= max_triples:
                        break
                if len(triples) >= max_triples:
                    break
            frontier = next_frontier - visited_nodes
            visited_nodes |= next_frontier
            if not frontier or len(triples) >= max_triples:
                break

        cited_ids = list(dict.fromkeys(t.chunk_id for t in triples if t.chunk_id))
        return KGRetrievalResult(
            matched_nodes=seed_nodes,
            triples=triples,
            cited_chunk_ids=cited_ids,
        )
