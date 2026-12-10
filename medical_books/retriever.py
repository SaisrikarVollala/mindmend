"""ChromaDB retriever for structure-aware medical book chunks with citations."""

from dataclasses import dataclass
from pathlib import Path

import chromadb

from medical_books.config import BookPipelineConfig
from medical_books.pdf_chunker import BookChunk


@dataclass(frozen=True)
class BookSearchResult:
    """A retrieved medical book chunk paired with its cosine similarity."""

    chunk: BookChunk
    similarity: float


class BookRetriever:
    """Queries medical book chunks in ChromaDB and fetches cited chunks by ID."""

    def __init__(
        self,
        chroma_dir: Path | None = None,
        client: chromadb.ClientAPI | None = None,
        config: BookPipelineConfig | None = None,
    ) -> None:
        self.config = config or BookPipelineConfig()
        if client is None:
            target_dir = chroma_dir or self.config.chroma_dir
            client = chromadb.PersistentClient(path=str(target_dir))
        self.collection = client.get_collection(name=self.config.chroma_collection)

    def _to_book_chunk(self, chunk_id: str, doc: str, meta: dict[str, object]) -> BookChunk:
        return BookChunk(
            chunk_id=chunk_id,
            book=str(meta.get("book", "")),
            source_pdf=str(meta.get("source_pdf", "")),
            section_path=str(meta.get("section_path", "")),
            text=doc,
            metadata={k: str(v) for k, v in meta.items()},
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
        book: str | None = None,
    ) -> list[BookSearchResult]:
        """Search medical book chunks by semantic similarity."""
        total = self.collection.count()
        if top_k <= 0 or total == 0:
            return []

        where_filter = {"book": book} if book else None
        response = self.collection.query(
            query_texts=[query],
            n_results=min(total, top_k),
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        ids = (response.get("ids") or [[]])[0]
        docs = (response.get("documents") or [[]])[0]
        metas = (response.get("metadatas") or [[]])[0]
        distances = (response.get("distances") or [[]])[0]

        results: list[BookSearchResult] = []
        for chunk_id, doc, meta, dist in zip(ids, docs, metas, distances):
            if not doc or not meta:
                continue
            chunk = self._to_book_chunk(chunk_id, doc, meta)
            results.append(BookSearchResult(chunk=chunk, similarity=1.0 - float(dist)))
        return results

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[BookChunk]:
        """Fetch exact book chunks by ``chunk_id`` (e.g. from Knowledge Graph citations)."""
        unique_ids = list(dict.fromkeys(chunk_ids))
        if not unique_ids:
            return []

        fetched = self.collection.get(ids=unique_ids, include=["documents", "metadatas"])
        chunks: list[BookChunk] = []
        for chunk_id, doc, meta in zip(
            fetched["ids"], fetched["documents"] or [], fetched["metadatas"] or []
        ):
            if not doc or not meta:
                continue
            chunks.append(self._to_book_chunk(chunk_id, doc, meta))
        return chunks
