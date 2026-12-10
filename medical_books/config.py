"""Environment-driven configuration for medical book chunking and KG generation."""

from dataclasses import dataclass, field
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class BookPipelineConfig:
    """Configurable paths, chunking parameters, and Gemini model settings."""

    books_dir: Path = Path("downloads/medical_books")
    markdown_dir: Path = Path("artifacts/medical_books_md")
    chroma_dir: Path = Path("artifacts/medical_books_chromadb")
    kg_output_path: Path = Path("artifacts/medical_kg/knowledge_graph.json")
    chroma_collection: str = "medical_book_chunks"
    chunk_size: int = 1200
    chunk_overlap: int = 150
    headers_to_split_on: tuple[tuple[str, str], ...] = (
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
    )
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
    )
    gemini_api_key: str = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", "")
    )
