
from rag.qa_pipeline import MindMendRAG

QUERY = """I often struggle to concentrate on tasks and get distracted, even when they are important.I frequently forget things and jump between activities without finishing them.
At the same time, I keep worrying whether I have done things correctly.
I repeatedly check completed tasks because I feel something might be wrong, even when I know I already checked.
Why do I struggle with both maintaining focus and letting go of recurring doubts?"""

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
