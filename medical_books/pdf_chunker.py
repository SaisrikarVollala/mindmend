"""Convert medical PDFs to Markdown (PyMuPDF4LLM) and chunk by section structure."""

from dataclasses import dataclass
from pathlib import Path

import chromadb
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
import pymupdf4llm
from tqdm import tqdm

from medical_books.config import BookPipelineConfig


@dataclass(frozen=True)
class BookChunk:
    """A structure-aware Markdown chunk with citation metadata."""

    chunk_id: str
    book: str
    source_pdf: str
    section_path: str
    text: str
    metadata: dict[str, str]


def convert_pdfs_to_markdown(
    books_dir: Path,
    markdown_dir: Path,
    overwrite: bool = False,
) -> list[Path]:
    """Convert every PDF in ``books_dir`` into Markdown using ``pymupdf4llm``."""
    markdown_dir.mkdir(parents=True, exist_ok=True)
    pdf_paths = sorted(books_dir.glob("*.pdf"))
    md_paths: list[Path] = []

    for pdf_path in tqdm(pdf_paths, desc="Converting PDFs to Markdown", unit="book"):
        out_path = markdown_dir / f"{pdf_path.stem}.md"
        if overwrite or not out_path.exists():
            md_text = pymupdf4llm.to_markdown(str(pdf_path))
            out_path.write_text(md_text, encoding="utf-8")
        md_paths.append(out_path)

    return md_paths


def chunk_markdown_file(
    md_path: Path,
    config: BookPipelineConfig,
) -> list[BookChunk]:
    """Split a Markdown file by headings first, then recursively by character budget."""
    md_text = md_path.read_text(encoding="utf-8")
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=list(config.headers_to_split_on),
        strip_headers=False,
    )
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )

    section_docs = header_splitter.split_text(md_text)
    sub_docs = text_splitter.split_documents(section_docs)

    book_name = md_path.stem
    source_pdf = f"{book_name}.pdf"
    chunks: list[BookChunk] = []

    for idx, doc in enumerate(sub_docs):
        headers = [
            str(doc.metadata[key]).strip()
            for _, key in config.headers_to_split_on
            if doc.metadata.get(key)
        ]
        section_path = " > ".join(headers) if headers else "Introduction"
        chunk_id = f"{book_name}__sec_{idx:05d}"

        meta = {
            "chunk_id": chunk_id,
            "book": book_name,
            "source_pdf": source_pdf,
            "section_path": section_path,
            **{k: str(v) for k, v in doc.metadata.items()},
        }
        chunks.append(
            BookChunk(
                chunk_id=chunk_id,
                book=book_name,
                source_pdf=source_pdf,
                section_path=section_path,
                text=doc.page_content,
                metadata=meta,
            )
        )

    return chunks


def index_book_chunks(
    chunks: list[BookChunk],
    config: BookPipelineConfig,
    client: chromadb.ClientAPI | None = None,
    batch_size: int = 128,
) -> int:
    """Store structure-aware book chunks separately in ChromaDB for citation."""
    if not chunks:
        return 0

    if client is None:
        config.chroma_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(config.chroma_dir))

    collection = client.get_or_create_collection(
        name=config.chroma_collection,
        metadata={"hnsw:space": "cosine"},
    )

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        collection.upsert(
            ids=[c.chunk_id for c in batch],
            documents=[c.text for c in batch],
            metadatas=[c.metadata for c in batch],
        )

    return collection.count()
