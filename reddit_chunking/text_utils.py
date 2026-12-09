"""Text cleaning and sentence-boundary, token-aware chunking utilities."""

from collections.abc import Callable
import html
import re

_DELETED_MARKERS = frozenset({"[deleted]", "[removed]", "nan", "none", ""})
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
_NEWLINES_RE = re.compile(r"\n{3,}")

TokenCounter = Callable[[str], int]


def estimate_token_count(text: str) -> int:
    """Estimate subword token count from whitespace words (~1.3x factor)."""
    words = text.split()
    return max(1, int(round(len(words) * 1.3))) if words else 0


def clean_reddit_text(raw: object) -> str:
    """Normalize Reddit text and drop deleted, removed, or empty placeholders."""
    if raw is None or not isinstance(raw, str):
        return ""

    text = html.unescape(raw).strip()
    if text.lower() in _DELETED_MARKERS:
        return ""

    text = _WHITESPACE_RE.sub(" ", text)
    text = _NEWLINES_RE.sub("\n\n", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    """Split cleaned text into non-empty sentence-like segments."""
    if not text:
        return []
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(text) if part.strip()]


def _split_oversized_sentence(
    sentence: str,
    count_tokens: TokenCounter,
    max_tokens: int,
    overlap_tokens: int,
) -> list[str]:
    """Split a single sentence that exceeds ``max_tokens`` along word boundaries."""
    words = sentence.split()
    if not words:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = start + 1
        while end <= len(words):
            candidate = " ".join(words[start:end])
            if count_tokens(candidate) > max_tokens and end > start + 1:
                end -= 1
                break
            if count_tokens(candidate) > max_tokens:
                break
            end += 1

        # Clamp end when the loop finished all remaining words cleanly.
        end = min(end, len(words))
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break

        # Step back by roughly `overlap_tokens` words (at least 1 word forward).
        overlap_start = max(start + 1, end - max(1, overlap_tokens // 2))
        start = overlap_start

    return chunks


def _trailing_overlap(
    sentences: list[str],
    count_tokens: TokenCounter,
    overlap_tokens: int,
) -> list[str]:
    """Return the suffix of ``sentences`` fitting within ``overlap_tokens``."""
    if overlap_tokens <= 0 or not sentences:
        return []

    kept: list[str] = []
    for sentence in reversed(sentences):
        candidate = [sentence, *kept]
        if count_tokens(" ".join(candidate)) <= overlap_tokens:
            kept = candidate
        else:
            break
    return kept


def chunk_text_by_tokens(
    text: str,
    count_tokens: TokenCounter,
    max_tokens: int = 180,
    overlap_tokens: int = 28,
) -> list[str]:
    """Split ``text`` into chunks of at most ``max_tokens`` on sentence boundaries.

    Consecutive chunks share up to ``overlap_tokens`` of trailing sentences so
    context is preserved across boundaries.
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must satisfy 0 <= overlap_tokens < max_tokens")

    cleaned = clean_reddit_text(text)
    if not cleaned:
        return []

    sentences = split_sentences(cleaned)
    chunks: list[str] = []
    current: list[str] = []

    for sentence in sentences:
        if count_tokens(sentence) > max_tokens:
            if current:
                chunks.append(" ".join(current))
                current = []
            chunks.extend(
                _split_oversized_sentence(sentence, count_tokens, max_tokens, overlap_tokens)
            )
            continue

        candidate = [*current, sentence]
        if current and count_tokens(" ".join(candidate)) > max_tokens:
            chunks.append(" ".join(current))
            overlap = _trailing_overlap(current, count_tokens, overlap_tokens)
            current = [*overlap, sentence]
        else:
            current = candidate

    if current:
        chunks.append(" ".join(current))

    return chunks
