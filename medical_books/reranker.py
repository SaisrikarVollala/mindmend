"""Cross-encoder reranker for medical book chunks."""

from sentence_transformers import CrossEncoder

from medical_books.pdf_chunker import BookChunk

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class MedicalChunkReranker:
    """Reranks retrieved medical book chunks using a CrossEncoder model."""

    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL) -> None:
        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        chunks: list[BookChunk],
        top_k: int = 5,
    ) -> list[BookChunk]:
        """Score ``(query, chunk.text)`` pairs and return the ``top_k`` best chunks."""
        if not chunks or top_k <= 0:
            return []
        if len(chunks) <= top_k:
            return chunks

        pairs = [(query, chunk.text) for chunk in chunks]
        scores = self.model.predict(pairs)
        ranked = sorted(
            zip(scores, chunks),
            key=lambda item: float(item[0]),
            reverse=True,
        )
        return [chunk for _, chunk in ranked[:top_k]]
