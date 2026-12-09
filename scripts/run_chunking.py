"""CLI entry point to build or query the Reddit parent-child ChromaDB store."""

import argparse
from pathlib import Path
import sys

# Ensure the repository root is importable when invoked as `python scripts/run_chunking.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reddit_chunking.config import ChunkingConfig, default_corpus_sources
from reddit_chunking.pipeline import ParentChildIndexer
from reddit_chunking.retriever import ParentChildRetriever


def _build_command(args: argparse.Namespace) -> None:
    sources = default_corpus_sources(args.csv_dir)
    if args.diseases:
        allowed = {d.lower() for d in args.diseases}
        sources = [s for s in sources if s.disease.lower() in allowed]

    config = ChunkingConfig(
        chunk_max_tokens=args.max_tokens,
        chunk_overlap_tokens=args.overlap_tokens,
        top_n_answers_parent=args.top_answers_parent,
        top_n_answers_chunks=args.top_answers_chunks,
    )
    indexer = ParentChildIndexer(config=config)
    parent_count, chunk_count = indexer.build_index(
        sources=sources,
        output_dir=args.output_dir,
        limit_per_source=args.limit_per_source,
    )
    print(f"Indexed {parent_count:,} parent threads into {chunk_count:,} child chunks.")
    print(f"Saved ChromaDB store to: {args.output_dir}")


def _query_command(args: argparse.Namespace) -> None:
    retriever = ParentChildRetriever(index_dir=args.output_dir)
    results = retriever.search(args.query, top_k=args.top_k, disease=args.disease)

    for rank, result in enumerate(results, start=1):
        p = result.parent
        best_match = result.matched_chunks[0]
        print(f"\n[{rank}] score={result.score:.4f} | disease={p.disease} | id={p.parent_id}")
        print(f"Title: {p.title}")
        print(
            f"Matched ({best_match.chunk.chunk_type}, sim={best_match.similarity:.4f}): "
            f"{best_match.chunk.text[:160]}..."
        )
        if p.top_answers:
            top = p.top_answers[0]
            print(f"Top Answer (id={top.comment_id}, score={top.score}): {top.body[:160]}...")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parent-child chunking and ChromaDB retrieval for the MindMend Reddit corpus."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_p = subparsers.add_parser("build", help="Build ChromaDB collections from CSVs.")
    build_p.add_argument(
        "--csv-dir",
        type=Path,
        default=Path("downloads/csv_files"),
        help="Directory containing Reddit submission and comment CSV files.",
    )
    build_p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/reddit_chromadb"),
        help="Directory where ChromaDB will persist collections.",
    )
    build_p.add_argument(
        "--diseases",
        nargs="*",
        help="Optional filter of disease names (e.g. adhd ocd dyslexia schizophrenia).",
    )
    build_p.add_argument(
        "--limit-per-source",
        type=int,
        default=None,
        help="Optional cap on threads indexed per CSV source (useful for testing).",
    )
    build_p.add_argument("--max-tokens", type=int, default=180)
    build_p.add_argument("--overlap-tokens", type=int, default=28)
    build_p.add_argument("--top-answers-parent", type=int, default=5)
    build_p.add_argument("--top-answers-chunks", type=int, default=5)

    query_p = subparsers.add_parser("query", help="Query an existing ChromaDB parent-child store.")
    query_p.add_argument("query", type=str, help="Natural language search query.")
    query_p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/reddit_chromadb"),
        help="Directory containing persisted ChromaDB collections.",
    )
    query_p.add_argument("--top-k", type=int, default=5)
    query_p.add_argument("--disease", type=str, default=None, help="Optional disease filter.")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "build":
        _build_command(args)
    elif args.command == "query":
        _query_command(args)


if __name__ == "__main__":
    main()
