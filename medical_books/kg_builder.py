"""Resilient Gemini Knowledge Graph builder with non-clinical filtering and chunk batching."""

import json
from pathlib import Path

import chromadb
from google import genai
import networkx as nx
from pydantic import BaseModel
from tenacity import retry, stop_after_attempt, wait_exponential
from tqdm import tqdm

from medical_books.config import BookPipelineConfig
from medical_books.pdf_chunker import BookChunk

_NON_CLINICAL_KEYWORDS = (
    "table of contents",
    "acknowledgment",
    "acknowledgement",
    "copyright",
    "bibliography",
    "references",
    "about the author",
    "contributors",
    "dedication",
    "index",
)

_BATCH_EXTRACTION_PROMPT = """Extract clinically meaningful Knowledge Graph triples from the medical book chunks below.
Focus on: Disorders/Conditions, Symptoms, Treatments/Therapies, Medications, Diagnostic Criteria, and Risk Factors.
Use concise, canonical entity names and uppercase snake_case edges (e.g., SYMPTOM_OF, TREATED_BY, DIAGNOSED_WITH, RISK_FACTOR_FOR).
For each triple, set `chunk_id` to the exact `chunk_id` of the chunk it came from.
Return an empty list if none of the chunks contain clear clinical relationships.

{chunks_block}
"""


class Triple(BaseModel):
    """A single typed relationship between two clinical entities."""

    chunk_id: str
    node_head: str
    node_head_type: str
    edge: str
    node_tail: str
    node_tail_type: str


class KnowledgeGraphExtraction(BaseModel):
    """Structured output schema returned by Gemini for a batch of chunks."""

    triples: list[Triple] = []


def is_clinical_chunk(chunk: BookChunk, min_chars: int = 100) -> bool:
    """Return False for front/back-matter (TOC, references, copyright) and tiny fragments."""
    if len(chunk.text.strip()) < min_chars:
        return False

    section_lower = chunk.section_path.lower()
    if any(keyword in section_lower for keyword in _NON_CLINICAL_KEYWORDS):
        return False

    return True


def _pack_chunk_batches(chunks: list[BookChunk], max_chars: int) -> list[list[BookChunk]]:
    """Group chunks into batches up to ``max_chars`` per Gemini API call."""
    batches: list[list[BookChunk]] = []
    current_batch: list[BookChunk] = []
    current_chars = 0

    for chunk in chunks:
        chunk_len = len(chunk.text)
        if current_batch and current_chars + chunk_len > max_chars:
            batches.append(current_batch)
            current_batch = []
            current_chars = 0
        current_batch.append(chunk)
        current_chars += chunk_len

    if current_batch:
        batches.append(current_batch)

    return batches


def load_chunks_from_chroma(
    config: BookPipelineConfig,
    client: chromadb.ClientAPI | None = None,
    book: str | None = None,
) -> list[BookChunk]:
    """Load stored section chunks from ChromaDB so KG building is decoupled from PDFs."""
    if client is None:
        client = chromadb.PersistentClient(path=str(config.chroma_dir))

    collection = client.get_collection(name=config.chroma_collection)
    where_filter = {"book": book} if book else None
    result = collection.get(where=where_filter, include=["documents", "metadatas"])

    chunks: list[BookChunk] = []
    for cid, doc, meta in zip(
        result["ids"], result["documents"] or [], result["metadatas"] or []
    ):
        if not doc or not meta:
            continue
        chunks.append(
            BookChunk(
                chunk_id=cid,
                book=str(meta.get("book", "")),
                source_pdf=str(meta.get("source_pdf", "")),
                section_path=str(meta.get("section_path", "")),
                text=doc,
                metadata={k: str(v) for k, v in meta.items()},
            )
        )
    return chunks


class KnowledgeGraphBuilder:
    """Builds and checkpoints a NetworkX Knowledge Graph with chunk-level citations."""

    def __init__(
        self,
        config: BookPipelineConfig | None = None,
        client: genai.Client | None = None,
    ) -> None:
        self.config = config or BookPipelineConfig()
        if client is not None:
            self.client = client
        else:
            if not self.config.gemini_api_key:
                raise ValueError("GEMINI_API_KEY is not set. Add it to your .env file.")
            self.client = genai.Client(api_key=self.config.gemini_api_key)

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(min=2, max=30), reraise=True)
    def extract_triples_batch(self, batch: list[BookChunk]) -> list[Triple]:
        """Extract structured triples from a batch of chunks in one Gemini call."""
        chunks_block = "\n\n".join(
            f"--- CHUNK {c.chunk_id} (Book: {c.book} | Section: {c.section_path}) ---\n{c.text}"
            for c in batch
        )
        prompt = _BATCH_EXTRACTION_PROMPT.format(chunks_block=chunks_block)
        interaction = self.client.interactions.create(
            model=self.config.gemini_model,
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": KnowledgeGraphExtraction.model_json_schema(),
            },
        )
        parsed = KnowledgeGraphExtraction.model_validate_json(interaction.output_text or "{}")
        return parsed.triples

    def _load_existing_graph(
        self,
        path: Path,
        resume: bool,
    ) -> tuple[nx.MultiDiGraph, set[str]]:
        if resume and path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            graph = nx.node_link_graph(data, directed=True, multigraph=True, edges="edges")
            processed = set(graph.graph.get("processed_chunk_ids", []))
            return graph, processed
        return nx.MultiDiGraph(), set()

    def _save_graph(
        self,
        graph: nx.MultiDiGraph,
        processed_ids: set[str],
        path: Path,
    ) -> None:
        graph.graph["processed_chunk_ids"] = sorted(processed_ids)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = nx.node_link_data(graph, edges="edges")
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def build_graph(
        self,
        chunks: list[BookChunk],
        output_path: Path | None = None,
        limit_chunks: int | None = None,
        resume: bool = True,
    ) -> nx.MultiDiGraph:
        """Filter non-clinical chunks, batch them, and extract triples with checkpoints."""
        target_path = output_path or self.config.kg_output_path
        graph, processed_ids = self._load_existing_graph(target_path, resume=resume)

        clinical_chunks = [c for c in chunks if is_clinical_chunk(c)]
        skipped_non_clinical = len(chunks) - len(clinical_chunks)
        if skipped_non_clinical:
            print(f"Skipped {skipped_non_clinical} non-clinical/short chunks.")

        pending = [c for c in clinical_chunks if c.chunk_id not in processed_ids]
        if limit_chunks is not None:
            pending = pending[:limit_chunks]

        batches = _pack_chunk_batches(pending, max_chars=self.config.batch_max_chars)
        print(f"Processing {len(pending)} chunks in {len(batches)} batched API calls...")

        failed_batches = 0
        processed_since_save = 0

        for batch in tqdm(batches, desc="Extracting KG batches", unit="batch"):
            try:
                triples = self.extract_triples_batch(batch)
            except Exception as exc:
                failed_batches += 1
                tqdm.write(f"[WARN] Skipping batch starting at {batch[0].chunk_id}: {exc}")
                continue

            chunk_lookup = {c.chunk_id: c for c in batch}
            for t in triples:
                head_key = t.node_head.strip().lower()
                tail_key = t.node_tail.strip().lower()
                edge_label = t.edge.strip().upper()
                if not head_key or not tail_key or not edge_label:
                    continue

                source_chunk = chunk_lookup.get(t.chunk_id, batch[0])
                citation = {
                    "chunk_id": source_chunk.chunk_id,
                    "book": source_chunk.book,
                    "source_pdf": source_chunk.source_pdf,
                    "section_path": source_chunk.section_path,
                }
                graph.add_node(head_key, label=t.node_head.strip(), entity_type=t.node_head_type)
                graph.add_node(tail_key, label=t.node_tail.strip(), entity_type=t.node_tail_type)
                graph.add_edge(
                    head_key,
                    tail_key,
                    key=edge_label,
                    edge=edge_label,
                    chunk_id=source_chunk.chunk_id,
                    citation=citation,
                )

            for c in batch:
                processed_ids.add(c.chunk_id)
            processed_since_save += len(batch)

            if processed_since_save >= self.config.checkpoint_every:
                self._save_graph(graph, processed_ids, target_path)
                processed_since_save = 0

        self._save_graph(graph, processed_ids, target_path)
        if failed_batches:
            print(f"Completed with {failed_batches} skipped batches (saved progress can be resumed).")
        return graph
