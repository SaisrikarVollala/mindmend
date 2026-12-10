"""Build the Reddit parent-child ChromaDB store.

Run from the project root:
    python -m scripts.run_chunking
"""

from pathlib import Path

from reddit_chunking.config import ChunkingConfig, default_corpus_sources
from reddit_chunking.pipeline import ParentChildIndexer

CSV_DIR = Path("downloads/csv_files")
OUTPUT_DIR = Path("artifacts/reddit_chromadb")
LIMIT_PER_SOURCE: int | None = 2000  # Set None for full corpus


def main() -> None:
    # Step 1: Load default Reddit CSV sources and chunking settings.
    sources = default_corpus_sources(CSV_DIR)
    config = ChunkingConfig()

    # Step 2: Chunk submissions + top-3 comments and store them in ChromaDB.
    indexer = ParentChildIndexer(config=config)
    parent_count, chunk_count = indexer.build_index(
        sources=sources,
        output_dir=OUTPUT_DIR,
        limit_per_source=LIMIT_PER_SOURCE,
    )
    print(f"Indexed {parent_count:,} parent threads into {chunk_count:,} child chunks.")
    print(f"Saved ChromaDB store to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
