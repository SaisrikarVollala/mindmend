"""Unit tests for medical_books Markdown chunking, ChromaDB storage, and KG builder."""

import json
from pathlib import Path
from types import SimpleNamespace

import chromadb

from medical_books.config import BookPipelineConfig
from medical_books.kg_builder import KnowledgeGraphBuilder
from medical_books.pdf_chunker import chunk_markdown_file, index_book_chunks


def test_chunk_markdown_file_preserves_section_citations(tmp_path: Path) -> None:
    md_file = tmp_path / "ocd.md"
    md_file.write_text(
        "# Obsessive-Compulsive Disorder\n\n"
        "## Symptoms\n"
        "Compulsive checking is a common symptom of OCD.\n\n"
        "## Treatments\n"
        "Exposure and Response Prevention (ERP) is a first-line CBT therapy.\n",
        encoding="utf-8",
    )
    config = BookPipelineConfig(chunk_size=500, chunk_overlap=50)
    chunks = chunk_markdown_file(md_file, config)

    assert len(chunks) >= 2
    assert chunks[0].book == "ocd"
    assert chunks[0].section_path == "Obsessive-Compulsive Disorder > Symptoms"
    assert chunks[1].section_path == "Obsessive-Compulsive Disorder > Treatments"

    client = chromadb.EphemeralClient()
    stored_count = index_book_chunks(chunks, config, client=client)
    assert stored_count == len(chunks)

    col = client.get_collection(config.chroma_collection)
    fetched = col.get(ids=[chunks[0].chunk_id], include=["metadatas"])
    assert fetched["metadatas"][0]["section_path"] == "Obsessive-Compulsive Disorder > Symptoms"


def test_knowledge_graph_builder_saves_cited_edges(tmp_path: Path) -> None:
    md_file = tmp_path / "ocd.md"
    md_file.write_text(
        "# OCD\n## Treatment\nERP therapy treats compulsive checking in OCD.\n",
        encoding="utf-8",
    )
    config = BookPipelineConfig(kg_output_path=tmp_path / "kg.json")
    chunks = chunk_markdown_file(md_file, config)

    fake_json = json.dumps(
        {
            "triples": [
                {
                    "head": "Compulsive checking",
                    "head_type": "Symptom",
                    "relation": "SYMPTOM_OF",
                    "tail": "OCD",
                    "tail_type": "Disorder",
                },
                {
                    "head": "OCD",
                    "head_type": "Disorder",
                    "relation": "TREATED_BY",
                    "tail": "Exposure and Response Prevention",
                    "tail_type": "Therapy",
                },
            ]
        }
    )

    class _FakeInteractions:
        def create(self, **_: object) -> SimpleNamespace:
            return SimpleNamespace(output_text=fake_json)

    fake_client = SimpleNamespace(interactions=_FakeInteractions())
    builder = KnowledgeGraphBuilder(config=config, client=fake_client)  # type: ignore[arg-type]
    graph = builder.build_graph(chunks)

    assert graph.number_of_nodes() == 3
    assert graph.number_of_edges() == 2
    assert config.kg_output_path.exists()

    saved = json.loads(config.kg_output_path.read_text(encoding="utf-8"))
    assert saved["edges"][0]["citation"]["chunk_id"] == chunks[0].chunk_id
    assert saved["edges"][0]["citation"]["book"] == "ocd"
