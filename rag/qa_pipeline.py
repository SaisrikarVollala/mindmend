"""Grounded RAG + GraphRAG query pipeline using LangChain and local Ollama."""

from dataclasses import dataclass
from pathlib import Path

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from medical_books.config import BookPipelineConfig
from medical_books.kg_retriever import CitedTriple, KnowledgeGraphRetriever
from medical_books.pdf_chunker import BookChunk
from medical_books.reranker import MedicalChunkReranker
from medical_books.retriever import BookRetriever
from reddit_chunking.models import SearchResult
from reddit_chunking.retriever import ParentChildRetriever

SYSTEM_PROMPT = """You are an empathetic medical assistant that answers and summarizes user questions naturally using provided Reddit discussions and verified medical chunks.Blend patient experiences from Reddit with clinical facts from the medical chunks seamlessly, without mentioning "chunks" or "data sources."Clearly distinguis anecdotal patient stories from medical evidence, and explicitly cite any relevant diagnostic or lab tests mentioned in the medical chunks along with what they check for.Keep your tone warm, conversational, and jargon-free, and remind the user to consult a healthcare professional rather than diagnosing them directly."""

_RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            "Medical Notes (cite these in [brackets]):\n{book_chunks}\n\n"
            "Peer Experiences (for warm, relatable tone only; do not cite):\n{reddit_threads}\n\n"
            "User Question: {query}\n\n"
            "Reply directly to the user using 'you' in a warm, helpful way:",
        ),
    ]
)


@dataclass(frozen=True)
class RAGResponse:
    """Generated summary paired with the exact retrieved sources used."""

    answer: str
    reddit_results: list[SearchResult]
    kg_triples: list[CitedTriple]
    book_chunks: list[BookChunk]


def _format_book_chunks(chunks: list[BookChunk], max_chars: int = 800) -> str:
    if not chunks:
        return "None"
    return "\n\n".join(
        f"[{c.book} > {c.section_path}]\n{c.text[:max_chars]}"
        for c in chunks
    )


def _format_reddit_threads(results: list[SearchResult]) -> str:
    if not results:
        return "None"
    blocks: list[str] = []
    for res in results:
        p = res.parent
        answers = "\n".join(
            f"  - {a.body[:300]}" for a in p.top_answers
        )
        blocks.append(
            f"Post: {p.title}\n"
            f"Story: {p.body[:500]}\n"
            f"Helpful Replies:\n{answers or '  None'}"
        )
    return "\n\n".join(blocks)


class MindMendRAG:
    """Retrieves Reddit parents, 2-hop KG-cited book chunks, and summarizes via LangChain + Ollama."""

    def __init__(
        self,
        reddit_dir: Path = Path("artifacts/reddit_chromadb"),
        book_config: BookPipelineConfig | None = None,
        reddit_retriever: ParentChildRetriever | None = None,
        book_retriever: BookRetriever | None = None,
        kg_retriever: KnowledgeGraphRetriever | None = None,
        reranker: MedicalChunkReranker | None = None,
        llm: object | None = None,
    ) -> None:
        self.config = book_config or BookPipelineConfig()
        self.reddit_retriever = reddit_retriever or ParentChildRetriever(index_dir=reddit_dir)
        self.book_retriever = book_retriever or BookRetriever(config=self.config)
        self.kg_retriever = kg_retriever or KnowledgeGraphRetriever(config=self.config)
        self.reranker = reranker or MedicalChunkReranker()
        self.llm = llm or ChatOllama(
            model=self.config.ollama_model,
            base_url=self.config.ollama_base_url,
            temperature=0.3,
            num_ctx=4096,
        )
        self.chain = _RAG_PROMPT | self.llm | StrOutputParser()

    def answer(
        self,
        query: str,
        reddit_top_k: int = 3,
        book_top_k: int = 3,
        kg_hops: int = 2,
    ) -> RAGResponse:
        """Retrieve Reddit parents + 2-hop KG-cited book chunks, then generate a natural answer."""
        # Step 1: Retrieve diverse Reddit parent threads (MMR enabled by default).
        reddit_results = self.reddit_retriever.search(query, top_k=reddit_top_k)

        # Step 2: Use 2-hop KG to discover medical book chunks, then CrossEncoder-rerank them.
        kg_result = self.kg_retriever.search(query, hops=kg_hops)
        candidate_chunks = self.book_retriever.get_chunks_by_ids(kg_result.cited_chunk_ids)
        book_chunks = self.reranker.rerank(
            query=query,
            chunks=candidate_chunks,
            top_k=max(book_top_k, 5),
        )

        # Step 4: Prompt LangChain + Ollama with medical book chunks + Reddit threads only.
        answer_text = self.chain.invoke(
            {
                "book_chunks": _format_book_chunks(book_chunks),
                "reddit_threads": _format_reddit_threads(reddit_results),
                "query": query,
            }
        ).strip()

        return RAGResponse(
            answer=answer_text,
            reddit_results=reddit_results,
            kg_triples=kg_result.triples,
            book_chunks=book_chunks,
        )
