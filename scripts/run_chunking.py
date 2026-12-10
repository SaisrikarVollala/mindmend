"""Build and test the Reddit parent-child ChromaDB store.

Run from the project root:
    python -m scripts.run_chunking
"""

from pathlib import Path

from reddit_chunking.config import ChunkingConfig, default_corpus_sources
from reddit_chunking.pipeline import ParentChildIndexer
from reddit_chunking.retriever import ParentChildRetriever

CSV_DIR = Path("downloads/csv_files")
OUTPUT_DIR = Path("artifacts/reddit_chromadb")
LIMIT_PER_SOURCE: int | None = None  # Set e.g. 100 for a quick test run
SAMPLE_QUERY = "I can't focus at work and keep procrastinating"
TOP_K = 3


def main() -> None:
    # Step 1: Load default Reddit CSV sources and chunking settings.
    sources = default_corpus_sources(CSV_DIR)
    config = ChunkingConfig()

    # Step 2: Chunk submissions + top-5 comments and store them in ChromaDB.
    indexer = ParentChildIndexer(config=config)
    parent_count, chunk_count = indexer.build_index(
        sources=sources,
        output_dir=OUTPUT_DIR,
        limit_per_source=LIMIT_PER_SOURCE,
    )
    print(f"Indexed {parent_count:,} parent threads into {chunk_count:,} child chunks.")
    print(f"Saved ChromaDB store to: {OUTPUT_DIR}")

    # Step 3: Run a quick sample query to verify retrieval.
    retriever = ParentChildRetriever(index_dir=OUTPUT_DIR)
    results = retriever.search(SAMPLE_QUERY, top_k=TOP_K)
    for rank, result in enumerate(results, start=1):
        p = result.parent
        best_match = result.matched_chunks[0]
        print(f"\n[{rank}] score={result.score:.4f} | disease={p.disease} | id={p.parent_id}")
        print(f"Title: {p.title}")
        print(f"Matched ({best_match.chunk.chunk_type}): {best_match.chunk.text[:160]}...")
        if p.top_answers:
            top = p.top_answers[0]
            print(f"Top Answer (id={top.comment_id}, score={top.score}): {top.body[:160]}...")


if __name__ == "__main__":
    main()
