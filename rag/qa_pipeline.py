"""End-to-end grounded RAG combining Reddit parent threads, 2-hop KG, and Book chunks."""

from dataclasses import dataclass
from pathlib import Path

from google import genai
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from medical_books.config import BookPipelineConfig
from medical_books.kg_retriever import CitedTriple, KnowledgeGraphRetriever
from medical_books.pdf_chunker import BookChunk
from medical_books.retriever import BookRetriever
from reddit_chunking.models import SearchResult
from reddit_chunking.retriever import ParentChildRetriever

SYSTEM_PROMPT = (
    "Summarize using only the following provided information, grounded in the medical text, "
    "in a short and concise manner. Cite the medical book and section for medical facts. "
    "Do not add anything outside the provided context."
)


@dataclass(frozen=True)
class RAGResponse:
    """Generated summary paired with the exact retrieved sources used."""

    answer: str
    reddit_results: list[SearchResult]
    kg_triples: list[CitedTriple]
    book_chunks: list[BookChunk]


def _format_triplets(triples: list[CitedTriple]) -> str:
    if not triples:
        return "None"
    lines = [
        f"- {t.node_head} --[{t.edge}]--> {t.node_tail} "
        f"(cite: {t.book} | {t.section_path} | {t.chunk_id})"
        for t in triples
    ]
    return "\n".join(lines)


def _format_book_chunks(chunks: list[BookChunk]) -> str:
    if not chunks:
        return "None"
    blocks = [
        f"[{c.chunk_id}] ({c.book} | {c.section_path}):\n{c.text}"
        for c in chunks
    ]
    return "\n\n".join(blocks)


def _format_reddit_threads(results: list[SearchResult]) -> str:
    if not results:
        return "None"
    blocks: list[str] = []
    for res in results:
        p = res.parent
        answers = "\n".join(
            f"  - Comment (score={a.score}): {a.body}" for a in p.top_answers
        )
        blocks.append(
            f"[Reddit {p.parent_id} | {p.disease}]\n"
            f"Title: {p.title}\n"
            f"Body: {p.body}\n"
            f"Top Comments:\n{answers or '  None'}"
        )
    return "\n\n".join(blocks)


class MindMendRAG:
    """Retrieves Reddit parents, 2-hop KG triples, and book chunks, then summarizes."""

    def __init__(
        self,
        reddit_dir: Path = Path("artifacts/reddit_chromadb"),
        book_config: BookPipelineConfig | None = None,
        reddit_retriever: ParentChildRetriever | None = None,
        book_retriever: BookRetriever | None = None,
        kg_retriever: KnowledgeGraphRetriever | None = None,
        llm_client: genai.Client | None = None,
    ) -> None:
        self.config = book_config or BookPipelineConfig()
        self.reddit_retriever = reddit_retriever or ParentChildRetriever(index_dir=reddit_dir)
        self.book_retriever = book_retriever or BookRetriever(config=self.config)
        self.kg_retriever = kg_retriever or KnowledgeGraphRetriever(config=self.config)
        self.llm_client = llm_client

        if self.llm_client is None and self.config.llm_provider == "gemini":
            if not self.config.gemini_api_key:
                raise ValueError(
                    "GEMINI_API_KEY is not set. Add it to .env or set LLM_PROVIDER=ollama."
                )
            self.llm_client = genai.Client(api_key=self.config.gemini_api_key)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=20), reraise=True)
    def _generate_gemini(self, user_prompt: str) -> str:
        assert self.llm_client is not None
        interaction = self.llm_client.interactions.create(
            model=self.config.gemini_model,
            system_instruction=SYSTEM_PROMPT,
            input=user_prompt,
        )
        return (interaction.output_text or "").strip()

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10), reraise=True)
    def _generate_ollama(self, user_prompt: str) -> str:
        url = f"{self.config.ollama_base_url.rstrip('/')}/api/chat"
        response = httpx.post(
            url,
            json={
                "model": self.config.ollama_model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
            },
            timeout=120.0,
        )
        response.raise_for_status()
        return response.json()["message"]["content"].strip()

    def _call_llm(self, user_prompt: str) -> str:
        if self.llm_client is not None or self.config.llm_provider == "gemini":
            return self._generate_gemini(user_prompt)
        if self.config.llm_provider == "ollama":
            return self._generate_ollama(user_prompt)
        raise ValueError(f"Unsupported LLM_PROVIDER: {self.config.llm_provider}")

    def answer(
        self,
        query: str,
        reddit_top_k: int = 3,
        book_top_k: int = 3,
        kg_hops: int = 2,
    ) -> RAGResponse:
        """Retrieve Reddit parents, 2-hop KG triples, and book chunks, then summarize."""
        # Step 1: Retrieve diverse Reddit parent threads (MMR enabled by default).
        reddit_results = self.reddit_retriever.search(query, top_k=reddit_top_k)

        # Step 2: Search KG for matching nodes, traverse 2 hops, and collect cited chunks.
        kg_result = self.kg_retriever.search(query, hops=kg_hops)
        kg_chunks = self.book_retriever.get_chunks_by_ids(kg_result.cited_chunk_ids)

        # Step 3: Also fetch top semantic book chunks and merge without duplicates.
        vector_hits = self.book_retriever.search(query, top_k=book_top_k)
        chunks_by_id: dict[str, BookChunk] = {c.chunk_id: c for c in kg_chunks}
        for hit in vector_hits:
            if hit.chunk.chunk_id not in chunks_by_id:
                chunks_by_id[hit.chunk.chunk_id] = hit.chunk
        book_chunks = list(chunks_by_id.values())

        # Step 4: Prompt the LLM with triplets + book chunks + Reddit + user query.
        user_prompt = (
            f"### Knowledge Graph Triplets\n{_format_triplets(kg_result.triples)}\n\n"
            f"### Medical Book Chunks (for citations)\n{_format_book_chunks(book_chunks)}\n\n"
            f"### Reddit Parent Threads\n{_format_reddit_threads(reddit_results)}\n\n"
            f"### User Query\n{query}"
        )
        summary = self._call_llm(user_prompt)

        return RAGResponse(
            answer=summary,
            reddit_results=reddit_results,
            kg_triples=kg_result.triples,
            book_chunks=book_chunks,
        )
