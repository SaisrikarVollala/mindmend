"""Environment-driven configuration for medical book chunking, KG, and Ollama."""

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class BookPipelineConfig:
    """Configurable paths, chunking parameters, and Ollama settings."""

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
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
    checkpoint_every: int = 20
