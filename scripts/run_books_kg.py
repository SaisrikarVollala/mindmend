"""CLI entry point for PDF->Markdown conversion, section chunking, and Gemini KG build."""

import argparse
from pathlib import Path
import sys

# Ensure repository root is importable when invoked as `python scripts/run_books_kg.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medical_books.config import BookPipelineConfig
from medical_books.kg_builder import KnowledgeGraphBuilder
from medical_books.pdf_chunker import (
    BookChunk,
    chunk_markdown_file,
    convert_pdfs_to_markdown,
    index_book_chunks,
)


def _collect_chunks(md_paths: list[Path], config: BookPipelineConfig) -> list[BookChunk]:
    chunks: list[BookChunk] = []
    for md_path in md_paths:
        chunks.extend(chunk_markdown_file(md_path, config))
    return chunks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert medical PDFs to Markdown, store section chunks, and build a Gemini KG."
    )
    parser.add_argument("--books-dir", type=Path, default=Path("downloads/medical_books"))
    parser.add_argument("--markdown-dir", type=Path, default=Path("artifacts/medical_books_md"))
    parser.add_argument("--chroma-dir", type=Path, default=Path("artifacts/medical_books_chromadb"))
    parser.add_argument(
        "--kg-output",
        type=Path,
        default=Path("artifacts/medical_kg/knowledge_graph.json"),
    )
    parser.add_argument("--chunk-size", type=int, default=1200)
    parser.add_argument("--chunk-overlap", type=int, default=150)
    parser.add_argument("--overwrite-md", action="store_true")
    parser.add_argument(
        "--skip-kg",
        action="store_true",
        help="Run PDF->Markdown and ChromaDB chunking only (skip Gemini KG extraction).",
    )
    parser.add_argument(
        "--limit-kg-chunks",
        type=int,
        default=None,
        help="Optional cap on chunks sent to Gemini for KG extraction.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = BookPipelineConfig(
        books_dir=args.books_dir,
        markdown_dir=args.markdown_dir,
        chroma_dir=args.chroma_dir,
        kg_output_path=args.kg_output,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    md_paths = convert_pdfs_to_markdown(
        books_dir=config.books_dir,
        markdown_dir=config.markdown_dir,
        overwrite=args.overwrite_md,
    )
    chunks = _collect_chunks(md_paths, config)
    total_indexed = index_book_chunks(chunks, config)
    print(f"Converted {len(md_paths)} PDFs -> {len(chunks)} section chunks in ChromaDB ({total_indexed} total).")

    if args.skip_kg:
        return

    builder = KnowledgeGraphBuilder(config=config)
    graph = builder.build_graph(chunks, limit_chunks=args.limit_kg_chunks)
    print(
        f"Knowledge Graph saved to {config.kg_output_path} "
        f"({graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges)."
    )


if __name__ == "__main__":
    main()
