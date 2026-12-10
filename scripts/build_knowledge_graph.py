"""Step 2: Build a cited Knowledge Graph from the medical book chunks in ChromaDB.

Reads `.env` for LLM settings (`LLM_PROVIDER=gemini` or `LLM_PROVIDER=ollama`),
retries failed API calls automatically, and saves checkpoints every 20 chunks.

Run from the project root:
    python -m scripts.build_knowledge_graph
"""

from medical_books.config import BookPipelineConfig
from medical_books.kg_builder import KnowledgeGraphBuilder, load_chunks_from_chroma

BOOK_FILTER: str | None = None  # Set e.g. "adhd" to process a single book
LIMIT_CHUNKS: int | None = None  # Set e.g. 50 to test on a small batch
RESUME = True


def main() -> None:
    # Step 1: Load `.env` settings (`LLM_PROVIDER`, `GEMINI_API_KEY` or `OLLAMA_MODEL`).
    config = BookPipelineConfig()
    print(f"Using LLM provider: {config.llm_provider}")

    # Step 2: Load the already-created book chunks from ChromaDB.
    print(f"Loading chunks from ChromaDB at {config.chroma_dir}...")
    chunks = load_chunks_from_chroma(config=config, book=BOOK_FILTER)
    if not chunks:
        print("No chunks found in ChromaDB. Run `python -m scripts.run_books_kg` first.")
        return
    print(f"Found {len(chunks)} chunks.")

    # Step 3: Call the LLM per chunk (with retries + checkpoints) and build the graph.
    builder = KnowledgeGraphBuilder(config=config)
    graph = builder.build_graph(
        chunks=chunks,
        output_path=config.kg_output_path,
        limit_chunks=LIMIT_CHUNKS,
        resume=RESUME,
    )

    print(
        f"Done! Knowledge Graph saved to {config.kg_output_path} "
        f"({graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges)."
    )


if __name__ == "__main__":
    main()
