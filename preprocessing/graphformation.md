### 1. Can `"checking"` → `"cognitive behavioral therapy"` happen *without* a Knowledge Graph?

**Yes.** There are 4 common ways to bridge layperson symptoms to clinical terms without a graph:

1. **Simple Lookup Maps (what you partly already have):**
   In [book_retriever.py](file:///d:/projects/mental-health-chatbot/backend/retrievers/book_retriever.py#L27-L76), `SYMPTOM_DISEASE_MAP` (`"checking" → "OCD"`) + `DISEASE_GRAPH_TERMS` (`"OCD" → "cognitive_behavioral_therapy"`) already does this with two plain Python dictionaries—no graph traversal required.
2. **HyDE / LLM Query Expansion:**
   Before embedding the query, ask a small/fast LLM to rewrite `"I can't stop checking the lock"` into clinical terms (e.g., *"OCD compulsive checking, exposure and response prevention, CBT"*), then run dense search on that expanded query.
3. **Clinical / Stronger Embedding Models & Cross-Encoder Rerankers:**
   Domain-adapted models (e.g., `BioLORD`, `MedCPT`, or `BGE-large` + a cross-encoder reranker) already encode `"compulsive checking"` closer to `"OCD"` and `"CBT"` in vector space than general-purpose `all-MiniLM-L6-v2`.
4. **Pseudo-Relevance Feedback (2-stage retrieval) or Learned Sparse Search (SPLADE):**
   Run an initial dense search, pull key clinical terms from the top 3 results, and re-query (or use SPLADE, which automatically expands queries with related terms).

---

### 2. Better Ways to Build the Graph (Instead of Word Co-occurrence)

Your current [ingest.py](file:///d:/projects/mental-health-chatbot/backend/retrievers/knowledge_graph/ingest.py) connects *any* two lemmatized words that appear in the same paragraph, which creates a lot of noisy edges. Here are much cleaner ways to build it:

1. **UMLS / SNOMED-CT / DSM-5 Ontology Graph** *(assuming "UML" meant **UMLS** — Unified Medical Language System)*:
   - Use **scispaCy** (with the UMLS entity linker) or **MedCAT** to normalize book text into standardized **UMLS Concept IDs (CUIs)** instead of raw words.
   - **Why it's better:** UMLS already gives you clinically verified, **typed relationships** (`Symptom → Disorder`, `Disorder → Treatment/Therapy`, `Synonym → Abbreviation`), so `"checking"` → `"OCD"` → `"CBT / ERP"` comes from curated medical knowledge rather than noisy paragraph co-occurrence.
2. **LLM-Extracted Typed Triples (GraphRAG / LightRAG style):**
   - Extract structured `(Entity1, Relation, Entity2)` triples from each book section using an LLM—for example:
     - `(Compulsive checking, symptom_of, OCD)`
     - `(OCD, treated_by, Exposure and Response Prevention)`
   - Each entity node points back to the **parent book sections** where it appears, giving you clean semantic hops *and* parent-child section retrieval in one system.
3. **Biomedical NER + Entity-Only Graph (`GLiNER` / `scispaCy`):**
   - Instead of indexing every noun/verb/adjective, run NER to keep **only clinical entities** (Symptoms, Disorders, Therapies, Medications) and only build edges between those entities.
4. **Unified Structural + Concept Graph:**
   - Combine both worlds in one structure: `Book → Chapter → Section (Parent) → Chunk (Child)` as structural edges, plus `Chunk —[mentions]→ Clinical Concept (UMLS/Entity)` as semantic edges.