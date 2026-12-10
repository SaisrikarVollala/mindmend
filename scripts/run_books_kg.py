"""Step 1: Convert medical PDFs into Markdown and store section chunks in ChromaDB.

Run from the project root:
    python -m scripts.run_books_kg
"""

from medical_books.config import BookPipelineConfig
from medical_books.pdf_chunker import (
    BookChunk,
    chunk_markdown_file,
    convert_pdfs_to_markdown,
    index_book_chunks,
)

OVERWRITE_MD = False


def main() -> None:
    # Step 1: Load default settings (folders, chunk sizes, collection name).
    config = BookPipelineConfig()

    # Step 2: Convert every PDF in `downloads/medical_books/` into a `.md` file.
    print(f"Step 1/3: Converting PDFs from {config.books_dir} -> {config.markdown_dir}")
    markdown_files = convert_pdfs_to_markdown(
        books_dir=config.books_dir,
        markdown_dir=config.markdown_dir,
        overwrite=OVERWRITE_MD,
    )

    # Step 3: Split each `.md` file by headings (#, ##, ###) into smaller chunks.
    print(f"Step 2/3: Splitting {len(markdown_files)} Markdown files into section chunks...")
    all_chunks: list[BookChunk] = []
    for md_file in markdown_files:
        file_chunks = chunk_markdown_file(md_file, config)
        all_chunks.extend(file_chunks)
        print(f"  - {md_file.name}: {len(file_chunks)} chunks")

    # Step 4: Save all chunks (with book & section metadata) into ChromaDB.
    print(f"Step 3/3: Saving {len(all_chunks)} chunks to ChromaDB at {config.chroma_dir}...")
    total_in_db = index_book_chunks(all_chunks, config)

    print(f"Done! ChromaDB collection '{config.chroma_collection}' now has {total_in_db} chunks.")
    print("Next step: run `python -m scripts.build_knowledge_graph` to build the Knowledge Graph.")


if __name__ == "__main__":
    main()
