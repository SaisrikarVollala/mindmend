"""Streaming CSV loader that pairs Reddit submissions with their top-N comments."""

from collections import defaultdict
from collections.abc import Iterator
import csv
import heapq
from pathlib import Path
import sys

from reddit_chunking.config import CorpusSource
from reddit_chunking.models import AnswerRecord, ParentThread
from reddit_chunking.text_utils import clean_reddit_text

# Some Reddit posts contain very long bodies that exceed Python's default 128 KB CSV limit.
csv.field_size_limit(min(sys.maxsize, 10_000_000))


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
) -> dict[str, list[AnswerRecord]]:
    """Stream ``comments_csv`` and retain only the ``top_n`` highest-scored comments per post.

    Uses a per-submission min-heap so memory stays bounded to ``top_n`` comments
    per submission even on multi-million-row comment files.
    """
    if comments_csv is None or not comments_csv.exists() or top_n <= 0:
        return {}

    # Heap entries are (score, tie_breaker, AnswerRecord) so AnswerRecord is never compared.
    heaps: dict[str, list[tuple[int, int, AnswerRecord]]] = defaultdict(list)

    with comments_csv.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader):
            body = clean_reddit_text(row.get("body"))
            if not body:
                continue

            sub_id = _extract_submission_id(row.get("link_id"))
            comment_id = (row.get("id") or "").strip()
            if not sub_id or not comment_id:
                continue

            score = _parse_score(row.get("score"))
            record = AnswerRecord(comment_id=comment_id, body=body, score=score)
            heap = heaps[sub_id]

            if len(heap) < top_n:
                heapq.heappush(heap, (score, idx, record))
            elif score > heap[0][0]:
                heapq.heapreplace(heap, (score, idx, record))

    return {
        sub_id: [entry[2] for entry in sorted(heap, key=lambda item: item[0], reverse=True)]
        for sub_id, heap in heaps.items()
    }


def iter_parent_threads(
    source: CorpusSource,
    top_n_answers: int = 5,
    min_body_chars: int = 20,
    limit: int | None = None,
) -> Iterator[ParentThread]:
    """Yield cleaned ``ParentThread`` objects from one ``CorpusSource``.

    Threads with neither a usable body nor any answers (or with empty titles)
    are skipped so the index is not polluted with link-only or deleted posts.
    """
    if not source.submissions_csv.exists():
        raise FileNotFoundError(f"Submissions CSV not found: {source.submissions_csv}")

    top_comments = load_top_comments(source.comments_csv, top_n=top_n_answers)
    yielded = 0

    with source.submissions_csv.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if limit is not None and yielded >= limit:
                break

            sub_id = (row.get("id") or "").strip()
            title = clean_reddit_text(row.get("title"))
            body = clean_reddit_text(row.get("body"))
            if not sub_id or not title:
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
                score=_parse_score(row.get("score")),
                top_answers=answers,
            )
