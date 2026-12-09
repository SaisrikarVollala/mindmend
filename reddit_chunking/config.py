"""Configuration dataclasses and default Reddit corpus mappings."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping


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
    top_n_answers_parent: int = 5
    top_n_answers_chunks: int = 5
    min_body_chars: int = 20
    batch_size: int = 128
    parents_collection: str = "reddit_parents"
    children_collection: str = "reddit_children"


@dataclass(frozen=True)
class RetrievalConfig:
    """Parameters controlling child search and parent-thread scoring."""

    candidate_multiplier: int = 3
    parents_collection: str = "reddit_parents"
    children_collection: str = "reddit_children"
    # Slight boost for title matches and slight discount for answer matches
    # prevents off-topic comments from outranking direct title/body hits.
    chunk_type_weights: Mapping[str, float] = field(
        default_factory=lambda: {
            "title": 1.05,
            "body": 1.00,
            "answer": 0.90,
        }
    )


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
