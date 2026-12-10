"""Ask a question using Reddit parent chunks and 2-hop KG-cited Book chunks.

Run from the project root:
    python -m scripts.ask
"""

from rag.qa_pipeline import MindMendRAG

QUERY = "I think i have attention deficincy."
REDDIT_TOP_K = 3
BOOK_TOP_K = 3
KG_HOPS = 2


def main() -> None:
    pipeline = MindMendRAG()
    response = pipeline.answer(
        query=QUERY,
        reddit_top_k=REDDIT_TOP_K,
        book_top_k=BOOK_TOP_K,
        kg_hops=KG_HOPS,
    )

    print("\n=== Answer ===")
    print(response.answer)

    print(f"\n=== Medical Citations ({len(response.book_chunks)} book chunks) ===")
    for chunk in response.book_chunks:
        print(f"- [{chunk.chunk_id}] {chunk.book} > {chunk.section_path}")


if __name__ == "__main__":
    main()
