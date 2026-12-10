"""Ask a question using Reddit parent chunks, 2-hop Knowledge Graph, and Book chunks.

Usage:
    python scripts/ask.py "I can't stop checking my door locks every night, what helps?"
"""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rag.qa_pipeline import MindMendRAG


def main() -> None:
    parser = argparse.ArgumentParser(description="Query MindMend RAG + Knowledge Graph.")
    parser.add_argument("query", type=str, help="User question.")
    parser.add_argument("--reddit-top-k", type=int, default=3)
    parser.add_argument("--book-top-k", type=int, default=3)
    parser.add_argument("--kg-hops", type=int, default=2)
    args = parser.parse_args()

    pipeline = MindMendRAG()
    response = pipeline.answer(
        query=args.query,
        reddit_top_k=args.reddit_top_k,
        book_top_k=args.book_top_k,
        kg_hops=args.kg_hops,
    )

    print("\n=== Summary ===")
    print(response.answer)

    print(f"\n=== Citations ({len(response.book_chunks)} book chunks, {len(response.kg_triples)} KG triples, {len(response.reddit_results)} Reddit threads) ===")
    for c in response.book_chunks:
        print(f"- [{c.chunk_id}] {c.book} > {c.section_path}")


if __name__ == "__main__":
    main()
