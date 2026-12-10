"""Step 1: Chunk existing Markdown books by section and store them in ChromaDB.

Run from the project root:
    python -m scripts.run_books_kg
"""

from medical_books.config import BookPipelineConfig
from medical_books.pdf_chunker import BookChunk, chunk_markdown_file, index_book_chunks


def main() -> None:
    # Step 1: Load default settings (Markdown folder, ChromaDB folder, chunk sizes).
    config = BookPipelineConfig()

    # Step 2: Find all `.md` book files and split them by headings (#, ##, ###).
    markdown_files = sorted(config.markdown_dir.glob("*.md"))
    if not markdown_files:
        print(f"No .md files found in {config.markdown_dir}.")
        return

    print(f"Step 1/2: Splitting {len(markdown_files)} Markdown files into section chunks...")
    all_chunks: list[BookChunk] = []
    for md_file in markdown_files:
        file_chunks = chunk_markdown_file(md_file, config)
        all_chunks.extend(file_chunks)
        print(f"  - {md_file.name}: {len(file_chunks)} chunks")

    # Step 3: Save all chunks (with book & section metadata) into ChromaDB.
    print(f"Step 2/2: Saving {len(all_chunks)} chunks to ChromaDB at {config.chroma_dir}...")
    total_in_db = index_book_chunks(all_chunks, config)

    print(f"Done! ChromaDB collection '{config.chroma_collection}' now has {total_in_db} chunks.")
    print("Next step: run `python -m scripts.build_knowledge_graph` to build the Knowledge Graph.")


if __name__ == "__main__":
    main()
