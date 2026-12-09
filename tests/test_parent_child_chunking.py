"""Unit tests for the Reddit parent-child chunking and ChromaDB retrieval package."""

import json
from pathlib import Path

import chromadb

from reddit_chunking.config import ChunkingConfig, CorpusSource, RetrievalConfig
from reddit_chunking.loader import iter_parent_threads
from reddit_chunking.models import AnswerRecord, ParentThread
from reddit_chunking.pipeline import ParentChildIndexer, build_child_chunks
from reddit_chunking.retriever import ParentChildRetriever
from reddit_chunking.text_utils import chunk_text_by_tokens, clean_reddit_text


def _word_counter(text: str) -> int:
    return len(text.split())


def test_clean_reddit_text_filters_deleted_and_unescapes_html() -> None:
    assert clean_reddit_text("[deleted]") == ""
    assert clean_reddit_text("  [REMOVED] ") == ""
    assert clean_reddit_text(None) == ""
    assert clean_reddit_text("ADHD &amp; Law   School") == "ADHD & Law School"


def test_chunk_text_by_tokens_preserves_sentence_boundaries_and_overlap() -> None:
    sentences = [f"Sentence {i} has five words." for i in range(10)]
    text = " ".join(sentences)

    chunks = chunk_text_by_tokens(
        text,
        count_tokens=_word_counter,
        max_tokens=15,
        overlap_tokens=6,
    )

    assert len(chunks) > 1
    assert all(_word_counter(c) <= 15 for c in chunks)
    assert "Sentence 2 has five words." in chunks[0]
    assert "Sentence 2 has five words." in chunks[1]


def test_chunk_text_by_tokens_splits_oversized_sentence() -> None:
    long_sentence = " ".join(f"word{i}" for i in range(40))
    chunks = chunk_text_by_tokens(
        long_sentence,
        count_tokens=_word_counter,
        max_tokens=12,
        overlap_tokens=4,
    )
    assert len(chunks) >= 4
    assert all(_word_counter(c) <= 12 for c in chunks)


def test_iter_parent_threads_pairs_top_n_comments(tmp_path: Path) -> None:
    subs = tmp_path / "subs.csv"
    subs.write_text(
        "id,title,body,score\n"
        "p1,Can't stop checking locks,I check the front door ten times every night.,12\n"
        "p2,Deleted post,[deleted],1\n",
        encoding="utf-8",
    )
    comments = tmp_path / "comments.csv"
    comments.write_text(
        "id,body,score,link_id\n"
        "c1,Low score comment,1,t3_p1\n"
        "c2,[removed],50,t3_p1\n"
        "c3,ERP therapy helped my checking compulsions a lot.,42,t3_p1\n"
        "c4,Talk to an OCD specialist about CBT.,15,t3_p1\n",
        encoding="utf-8",
    )

    source = CorpusSource(disease="ocd", submissions_csv=subs, comments_csv=comments)
    threads = list(iter_parent_threads(source, top_n_answers=2, min_body_chars=10))

    assert len(threads) == 1
    thread = threads[0]
    assert thread.parent_id == "p1"
    assert thread.disease == "ocd"
    assert [a.comment_id for a in thread.top_answers] == ["c3", "c4"]


def test_build_child_chunks_respects_top_answer_limit() -> None:
    thread = ParentThread(
        parent_id="sub1",
        disease="adhd",
        title="Struggling with focus at work",
        body="First sentence of the body. Second sentence of the body.",
        score=10,
        top_answers=[
            AnswerRecord(comment_id="a1", body="Try Pomodoro timers.", score=20),
            AnswerRecord(comment_id="a2", body="Write down one task at a time.", score=10),
            AnswerRecord(comment_id="a3", body="Third answer should be skipped.", score=5),
        ],
    )
    config = ChunkingConfig(chunk_max_tokens=50, chunk_overlap_tokens=10, top_n_answers_chunks=2)

    chunks = build_child_chunks(thread, config, count_tokens=_word_counter)
    types = [c.chunk_type for c in chunks]

    assert types == ["title", "body", "answer", "answer"]
    assert chunks[0].chunk_id == "sub1__title__0"
    assert all(c.parent_id == "sub1" for c in chunks)


def test_chromadb_indexer_and_retriever_end_to_end(tmp_path: Path) -> None:
    ocd_subs = tmp_path / "ocd_subs.csv"
    ocd_subs.write_text(
        "id,title,body,score\n"
        "p1,Checking locks repeatedly,I cannot stop checking my front door locks every night.,15\n",
        encoding="utf-8",
    )
    ocd_comments = tmp_path / "ocd_comments.csv"
    ocd_comments.write_text(
        "id,body,score,link_id\n"
        "c1,Exposure and response prevention (ERP) is the gold standard for checking compulsions.,25,t3_p1\n",
        encoding="utf-8",
    )

    adhd_subs = tmp_path / "adhd_subs.csv"
    adhd_subs.write_text(
        "id,title,body,score\n"
        "p2,Forgetting keys and appointments,I keep misplacing my keys and missing deadlines at work.,9\n",
        encoding="utf-8",
    )

    sources = [
        CorpusSource(disease="ocd", submissions_csv=ocd_subs, comments_csv=ocd_comments),
        CorpusSource(disease="adhd", submissions_csv=adhd_subs, comments_csv=None),
    ]

    client = chromadb.EphemeralClient()
    config = ChunkingConfig(chunk_max_tokens=60, chunk_overlap_tokens=10, top_n_answers_chunks=1)
    indexer = ParentChildIndexer(config=config)
    parent_count, child_count = indexer.build_index(sources=sources, client=client)

    assert parent_count == 2
    assert child_count >= 4

    parents_col = client.get_collection(config.parents_collection)
    stored_p1 = parents_col.get(ids=["p1"], include=["metadatas"])
    assert json.loads(str(stored_p1["metadatas"][0]["top_comment_ids"])) == ["c1"]

    retriever = ParentChildRetriever(client=client, config=RetrievalConfig(candidate_multiplier=3))
    results = retriever.search("can't stop checking door locks", top_k=2)

    assert len(results) == 2
    assert results[0].parent.parent_id == "p1"
    assert results[0].parent.top_answers[0].comment_id == "c1"

    adhd_only = retriever.search("missing deadlines", top_k=2, disease="adhd")
    assert [r.parent.parent_id for r in adhd_only] == ["p2"]
