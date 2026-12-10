"""Resilient Knowledge Graph builder supporting Gemini and local Ollama with resume."""

import json
from pathlib import Path
from typing import Iterable

import chromadb
from google import genai
import httpx
import networkx as nx
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential
from tqdm import tqdm

from medical_books.config import BookPipelineConfig
from medical_books.pdf_chunker import BookChunk

_EXTRACTION_PROMPT = """Extract clinically meaningful Knowledge Graph triples from the medical text below.
Focus on: Disorders/Conditions, Symptoms, Treatments/Therapies, Medications, Diagnostic Criteria, and Risk Factors.
Use concise, canonical entity names and uppercase snake_case relations (e.g., SYMPTOM_OF, TREATED_BY, DIAGNOSED_WITH, RISK_FACTOR_FOR).
Return an empty list if the text contains no clear clinical relationships.

Book: {book}
Section: {section_path}

Text:
{text}
"""


class Triple(BaseModel):
    """A single typed relationship between two clinical entities."""

    head: str = Field(description="Canonical source entity name.")
    head_type: str = Field(description="Entity category (e.g., Disorder, Symptom, Therapy).")
    relation: str = Field(description="Uppercase snake_case relationship label.")
    tail: str = Field(description="Canonical target entity name.")
    tail_type: str = Field(description="Entity category (e.g., Disorder, Symptom, Therapy).")


class KnowledgeGraphExtraction(BaseModel):
    """Structured output schema returned by the LLM for one chunk."""

    triples: list[Triple] = Field(default_factory=list)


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
        self.client = client

        if self.client is None and self.config.llm_provider == "gemini":
            if not self.config.gemini_api_key:
                raise ValueError(
                    "GEMINI_API_KEY is not set. Add it to .env or set LLM_PROVIDER=ollama."
                )
            self.client = genai.Client(api_key=self.config.gemini_api_key)

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(min=2, max=30), reraise=True)
    def _call_gemini(self, prompt: str) -> str:
        assert self.client is not None
        interaction = self.client.interactions.create(
            model=self.config.gemini_model,
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": KnowledgeGraphExtraction.model_json_schema(),
            },
        )
        return interaction.output_text or "{}"

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10), reraise=True)
    def _call_ollama(self, prompt: str) -> str:
        url = f"{self.config.ollama_base_url.rstrip('/')}/api/chat"
        response = httpx.post(
            url,
            json={
                "model": self.config.ollama_model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "format": KnowledgeGraphExtraction.model_json_schema(),
            },
            timeout=120.0,
        )
        response.raise_for_status()
        return response.json()["message"]["content"]

    def extract_triples(self, chunk: BookChunk) -> list[Triple]:
        """Extract structured triples from one chunk using Gemini or local Ollama."""
        prompt = _EXTRACTION_PROMPT.format(
            book=chunk.book,
            section_path=chunk.section_path,
            text=chunk.text,
        )
        if self.client is not None or self.config.llm_provider == "gemini":
            raw_json = self._call_gemini(prompt)
        elif self.config.llm_provider == "ollama":
            raw_json = self._call_ollama(prompt)
        else:
            raise ValueError(f"Unsupported LLM_PROVIDER: {self.config.llm_provider}")

        parsed = KnowledgeGraphExtraction.model_validate_json(raw_json)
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
        chunks: Iterable[BookChunk],
        output_path: Path | None = None,
        limit_chunks: int | None = None,
        resume: bool = True,
    ) -> nx.MultiDiGraph:
        """Extract triples across ``chunks``, checkpointing progress to ``output_path``."""
        target_path = output_path or self.config.kg_output_path
        graph, processed_ids = self._load_existing_graph(target_path, resume=resume)

        pending = [c for c in chunks if c.chunk_id not in processed_ids]
        if limit_chunks is not None:
            pending = pending[:limit_chunks]

        failed = 0
        for idx, chunk in enumerate(tqdm(pending, desc="Extracting KG triples", unit="chunks"), start=1):
            try:
                triples = self.extract_triples(chunk)
            except Exception as exc:
                failed += 1
                tqdm.write(f"[WARN] Skipping {chunk.chunk_id} after retries: {exc}")
                continue

            citation = {
                "chunk_id": chunk.chunk_id,
                "book": chunk.book,
                "source_pdf": chunk.source_pdf,
                "section_path": chunk.section_path,
            }
            for t in triples:
                head_key = t.head.strip().lower()
                tail_key = t.tail.strip().lower()
                if not head_key or not tail_key:
                    continue

                graph.add_node(head_key, label=t.head.strip(), entity_type=t.head_type)
                graph.add_node(tail_key, label=t.tail.strip(), entity_type=t.tail_type)
                graph.add_edge(
                    head_key,
                    tail_key,
                    key=t.relation.strip().upper(),
                    relation=t.relation.strip().upper(),
                    chunk_id=chunk.chunk_id,
                    citation=citation,
                )

            processed_ids.add(chunk.chunk_id)
            if idx % self.config.checkpoint_every == 0:
                self._save_graph(graph, processed_ids, target_path)

        self._save_graph(graph, processed_ids, target_path)
        if failed:
            print(f"Completed with {failed} skipped chunks (saved progress can be resumed).")
        return graph
