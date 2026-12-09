"""Streaming pandas CSV loader that pairs Reddit submissions with top-N comments."""

from collections import defaultdict
from collections.abc import Iterator
import heapq
from pathlib import Path

import pandas as pd

from reddit_chunking.config import CorpusSource
from reddit_chunking.models import AnswerRecord, ParentThread
from reddit_chunking.text_utils import clean_reddit_text

_COMMENT_COLUMNS = frozenset({"id", "body", "score", "link_id"})
_SUBMISSION_COLUMNS = frozenset({"id", "title", "body", "score"})
_DEFAULT_CHUNK_SIZE = 50_000


def _parse_score(raw: str | None) -> int:
    """Parse a Reddit score string (int or float-formatted) safely."""
    if not raw:
        return 0
    try:
        return int(float(raw))
    except ValueError:
        return 0


def _extract_submission_id(link_id: str | None) -> str:
    """Strip Reddit's ``t3_`` fullname prefix from ``link_id``."""
    if not link_id:
        return ""
    value = link_id.strip()
    return value[3:] if value.startswith("t3_") else value


def load_top_comments(
    comments_csv: Path | None,
    top_n: int,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
) -> dict[str, list[AnswerRecord]]:
    """Stream ``comments_csv`` with pandas and keep the ``top_n`` highest-scored comments per post.

    Uses chunked reading and a per-submission min-heap so memory stays bounded
    to ``top_n`` comments per submission even on multi-million-row CSV files.
    """
    if comments_csv is None or not comments_csv.exists() or top_n <= 0:
        return {}

    # Heap entries are (score, tie_breaker, AnswerRecord) so AnswerRecord is never compared.
    heaps: dict[str, list[tuple[int, int, AnswerRecord]]] = defaultdict(list)
    row_counter = 0

    chunks = pd.read_csv(
        comments_csv,
        usecols=lambda col: col in _COMMENT_COLUMNS,
        dtype=str,
        keep_default_na=False,
        chunksize=chunk_size,
        encoding_errors="replace",
    )

    for df in chunks:
        df["clean_body"] = df["body"].map(clean_reddit_text)
        df = df[df["clean_body"] != ""]
        if df.empty:
            continue

        for comment_id, body, score_raw, link_id in zip(
            df["id"], df["clean_body"], df["score"], df["link_id"]
        ):
            sub_id = _extract_submission_id(link_id)
            cid = comment_id.strip()
            if not sub_id or not cid:
                continue

            score = _parse_score(score_raw)
            record = AnswerRecord(comment_id=cid, body=body, score=score)
            heap = heaps[sub_id]
            row_counter += 1

            if len(heap) < top_n:
                heapq.heappush(heap, (score, row_counter, record))
            elif score > heap[0][0]:
                heapq.heapreplace(heap, (score, row_counter, record))

    return {
        sub_id: [entry[2] for entry in sorted(heap, key=lambda item: item[0], reverse=True)]
        for sub_id, heap in heaps.items()
    }


def iter_parent_threads(
    source: CorpusSource,
    top_n_answers: int = 5,
    min_body_chars: int = 20,
    limit: int | None = None,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
) -> Iterator[ParentThread]:
    """Yield cleaned ``ParentThread`` objects from one ``CorpusSource`` using pandas.

    Threads with neither a usable body nor any answers (or with empty titles)
    are skipped so the store is not polluted with link-only or deleted posts.
    """
    if not source.submissions_csv.exists():
        raise FileNotFoundError(f"Submissions CSV not found: {source.submissions_csv}")

    top_comments = load_top_comments(
        source.comments_csv,
        top_n=top_n_answers,
        chunk_size=chunk_size,
    )
    yielded = 0

    chunks = pd.read_csv(
        source.submissions_csv,
        usecols=lambda col: col in _SUBMISSION_COLUMNS,
        dtype=str,
        keep_default_na=False,
        chunksize=chunk_size,
        encoding_errors="replace",
    )

    for df in chunks:
        df["clean_title"] = df["title"].map(clean_reddit_text)
        df["clean_body"] = df["body"].map(clean_reddit_text)
        df = df[df["clean_title"] != ""]

        for sub_id_raw, title, body, score_raw in zip(
            df["id"], df["clean_title"], df["clean_body"], df["score"]
        ):
            if limit is not None and yielded >= limit:
                return

            sub_id = sub_id_raw.strip()
            if not sub_id:
                continue

            answers = top_comments.get(sub_id, [])
            if len(body) < min_body_chars and not answers:
                continue

            yielded += 1
            yield ParentThread(
                parent_id=sub_id,
                disease=source.disease,
                title=title,
                body=body,
                score=_parse_score(score_raw),
                top_answers=answers,
            )
