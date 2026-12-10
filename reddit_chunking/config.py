"""Configuration models and default Reddit corpus mappings."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CorpusSource:
    """Pairs a disease label with its Reddit submission and optional comment CSVs."""

    disease: str
    submissions_csv: Path
    comments_csv: Path | None = None


@dataclass(frozen=True)
class ChunkingConfig:
    """Parameters controlling parent-child chunking and ChromaDB storage."""

    chunk_max_tokens: int = 180
    chunk_overlap_tokens: int = 28
    top_n_answers_parent: int = 3
    top_n_answers_chunks: int = 3
    min_post_score: int = 5
    min_body_chars: int = 20
    batch_size: int = 128
    parents_collection: str = "reddit_parents"
    children_collection: str = "reddit_children"


class RetrievalConfig:
    """Parameters controlling child search, parent scoring, and MMR diversity."""

    def __init__(
        self,
        candidate_multiplier: int = 5,
        use_mmr: bool = True,
        mmr_lambda: float = 0.7,
        parents_collection: str = "reddit_parents",
        children_collection: str = "reddit_children",
        chunk_type_weights: dict[str, float] | None = None,
    ) -> None:
        self.candidate_multiplier = candidate_multiplier
        self.use_mmr = use_mmr
        self.mmr_lambda = mmr_lambda
        self.parents_collection = parents_collection
        self.children_collection = children_collection
        self.chunk_type_weights: dict[str, float] = chunk_type_weights or {
            "title": 1.05,
            "body": 1.00,
            "answer": 0.90,
        }


def default_corpus_sources(csv_dir: Path) -> list[CorpusSource]:
    """Return the standard Reddit CSV sources under ``csv_dir``."""
    return [
        CorpusSource(
            disease="adhd",
            submissions_csv=csv_dir / "adhdindia_submissions.csv",
            comments_csv=csv_dir / "adhdindia_comments.csv",
        ),
        CorpusSource(
            disease="adhd",
            submissions_csv=csv_dir / "ADHD_submissions.csv",
            comments_csv=csv_dir / "ADHD_comments.csv",
        ),
        CorpusSource(
            disease="dyslexia",
            submissions_csv=csv_dir / "dyslexia_posts.csv",
            comments_csv=csv_dir / "dyslexia_comments.csv",
        ),
        CorpusSource(
            disease="ocd",
            submissions_csv=csv_dir / "OCD_submissions.csv",
            comments_csv=csv_dir / "OCD_comments.csv",
        ),
        CorpusSource(
            disease="schizophrenia",
            submissions_csv=csv_dir / "schizophrenia_submissions.csv",
            comments_csv=None,
        ),
    ]
