"""Gemini-powered structured Knowledge Graph extraction and NetworkX persistence."""

import json
from pathlib import Path
from typing import Iterable

from google import genai
import networkx as nx
from pydantic import BaseModel, Field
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
    """Structured output schema returned by Gemini for one chunk."""

    triples: list[Triple] = Field(default_factory=list)


class KnowledgeGraphBuilder:
    """Builds and saves a NetworkX Knowledge Graph with chunk-level citations."""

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
                raise ValueError(
                    "GEMINI_API_KEY is not set. Add it to your .env file before building the KG."
                )
            self.client = genai.Client(api_key=self.config.gemini_api_key)

    def extract_triples(self, chunk: BookChunk) -> list[Triple]:
        """Prompt Gemini with structured output to extract triples from one chunk."""
        prompt = _EXTRACTION_PROMPT.format(
            book=chunk.book,
            section_path=chunk.section_path,
            text=chunk.text,
        )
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

    def build_graph(
        self,
        chunks: Iterable[BookChunk],
        output_path: Path | None = None,
        limit_chunks: int | None = None,
    ) -> nx.MultiDiGraph:
        """Extract triples across ``chunks`` and persist the cited NetworkX graph."""
        graph = nx.MultiDiGraph()
        chunk_list = list(chunks)
        if limit_chunks is not None:
            chunk_list = chunk_list[:limit_chunks]

        for chunk in tqdm(chunk_list, desc="Extracting KG triples", unit="chunks"):
            triples = self.extract_triples(chunk)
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

        target_path = output_path or self.config.kg_output_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        payload = nx.node_link_data(graph, edges="edges")
        target_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return graph
