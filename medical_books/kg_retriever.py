"""Knowledge Graph retriever for entity matching, n-hop traversal, and citations."""

from dataclasses import dataclass
import json
from pathlib import Path

import networkx as nx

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
    """Queries the saved NetworkX Knowledge Graph and returns cited triples."""

    def __init__(
        self,
        kg_path: Path | None = None,
        config: BookPipelineConfig | None = None,
    ) -> None:
        self.config = config or BookPipelineConfig()
        target_path = kg_path or self.config.kg_output_path
        data = json.loads(target_path.read_text(encoding="utf-8"))
        self.graph = nx.node_link_graph(data, directed=True, multigraph=True, edges="edges")

    def match_nodes(self, query: str, max_matches: int = 5) -> list[str]:
        """Find graph nodes whose label appears in ``query`` (or shares query keywords)."""
        query_lower = query.lower()
        query_words = {w for w in query_lower.split() if len(w) > 2}

        scored: list[tuple[int, str]] = []
        for node_key, attrs in self.graph.nodes(data=True):
            label = str(attrs.get("label", node_key)).lower()
            if label in query_lower:
                scored.append((100 + len(label), node_key))
                continue
            overlap = len(query_words & set(label.split()))
            if overlap > 0:
                scored.append((overlap, node_key))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [node_key for _, node_key in scored[:max_matches]]

    def search(
        self,
        query: str,
        hops: int = 1,
        max_triples: int = 15,
    ) -> KGRetrievalResult:
        """Match entities in ``query``, traverse ``hops`` neighbors, and return cited triples."""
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
                # Traverse both outgoing and incoming edges so symptoms -> disorder -> treatment works.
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
