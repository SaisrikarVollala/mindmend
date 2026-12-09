### How to do Parent-Child Chunking on the Reddit Corpus


With **parent-child chunking**, you separate **what you search** (small child chunks) from **what you return** (the full parent Q&A thread):

1. **Define the Parent (stored in a dict/JSON/SQLite keyed by `parent_id` = submission `id`):**
   - Full `title` + `body`
   - `disease`
   - Full `top_N_answers` list (with scores)

2. **Create Child Chunks (embedded with `all-MiniLM-L6-v2` and indexed in FAISS):**
   Each thread produces multiple child records `{chunk_id, parent_id, chunk_type, text, embedding}`:
   - **Title chunk:** the submission `title` (captures high-level intent).
   - **Body chunks:** split `body` into ~150–200 token chunks (~25–30 token overlap, on sentence boundaries) so long stories aren't truncated.
   - **Answer chunks (optional):** split the top 1–3 high-score answers into ~150–200 token chunks if you also want queries to match specific advice inside comments.

3. **Retrieve & Reconstruct at Query Time:**
   - Search FAISS (`IndexFlatIP`) for top `3 * k` (e.g., 30) **child** chunks.
   - Group results by `parent_id` (scoring each parent by its `max` child similarity, or a weighted score favoring `title`/`body` over comments) and deduplicate.
   - Look up and return the top `k` **full parent Q&A threads** to your reranker / summarizer.

---

### Is it better than the current implementation?

**Yes, for recall and context quality—with a few tradeoffs:**

| Aspect | Current (`title + answer[0][:500]`) | Parent-Child Chunking |
|---|---|---|
| **Long post bodies** | Ignored completely | **Searchable** without hitting the 256-token truncation limit |
| **Symptom / detail matching** | Only matches if it's in the title or first 500 chars of answer #1 | Matches specific symptoms in the post body or advice in other top answers |
| **Embedding dilution** | One vector averages question + answer together | Smaller, focused chunks give sharper cosine similarity |
| **LLM / Reranker context** | Returns full Q&A | Still returns the **full parent Q&A** (no fragmented context) |
| **Index size & noise** | Smallest (~20k vectors) | **3–7x more vectors**; indexing low-relevance comments can introduce topic drift unless weighted or limited to top 1–2 answers |

**Recommendation for this project:** If you switch to parent-child chunking, start by chunking **`title` + `body` (and at most the top 1–2 answers)** with `IndexFlatIP`, and score parents by `max` similarity with a small boost for `title` matches. That captures the missing post-body context without letting off-topic comments pollute retrieval.