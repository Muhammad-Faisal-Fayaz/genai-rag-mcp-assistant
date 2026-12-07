# Day 4 — Retrieval

## Delivered

- `src/retrieval.py` — search API on top of Day 3's `VectorStore`:
  `search(store, query, top_k=5, source=None, min_score=0.0,
  keyword_weight=0.3)` returns the best chunks, best first. Each result
  carries the Day 3 fields (`text`, `source`, `chunk_id`, char offsets,
  `distance`) plus `score` (embedding similarity, 0-1, higher is
  better), `keyword_score` (fraction of the query's meaningful words
  present in the chunk) and `hybrid_score` (the blend actually ranked
  on). `Retriever` wraps a store with the same `search`, plus
  `open()` for the persisted index and `count()`.
- Scoring: ChromaDB returns L2 distance on L2-normalised embeddings,
  so `score = 1 - distance / 2`, clamped to [0, 1]. Keyword overlap
  ignores a small stopword list ("what", "is", "the", ...), so "what
  is chunking" counts as one meaningful word, not three.
- Hybrid ranking: `hybrid = 0.7 * score + 0.3 * keyword_score` by
  default (`KEYWORD_WEIGHT` in `src/config.py`). A chunk that uses
  the query's exact words gets a boost even if the embedding alone
  ranks it second. `--no-keyword` ranks by embedding similarity only.
- Filtering: `source="sample-2.md"` keeps only chunks from that file;
  `min_score` drops results below a hybrid-score bar. Extra
  candidates are fetched first (up to 50), so filtering after ranking
  does not throw away a chunk that would have survived the filter.
- `src/retrieval.py` — CLI: `python -m src.retrieval "question"`
  queries the already-built index (it does **not** re-index),
  `--top-k N`, `--source`, `--min-score`, `--no-keyword`,
  `--persist-dir`, `--collection`. An empty index prints a hint to
  run `python -m src.vector_store data/` first and exits 2.
- `src/config.py` — added `DEFAULT_TOP_K` (5) and `KEYWORD_WEIGHT`
  (0.3).
- Tests: 13 new tests in `tests/test_retrieval.py` (score conversion
  and clamping, keyword overlap with stopwords, RAG passage first,
  source filter incl. no-match, min-score filtering, top-k, empty
  query / bad top-k, empty store, keyword weight 0 = pure embedding
  ranking, `Retriever` wrapper, both CLI paths). Tests use an
  in-memory collection, so they never touch `data/chroma_db/`.

## How to run it

```bash
python -m pytest -q
python -m src.vector_store data/   # build the index first (Day 3)
python -m src.retrieval "What is Retrieval-Augmented Generation?"
python -m src.retrieval "deduplication" --source sample-2.md --top-k 2
python -m src.retrieval "MCP" --min-score 0.5 --top-k 2
python -m src.retrieval "MCP" --no-keyword
```

## Verification (this run)

- `python -m pytest -q` — **41 passed** (28 from Days 1–3, 13 new)
- `python -m src.retrieval "What is Retrieval-Augmented Generation?" --top-k 3`
  - Top result: `sample.md::chunk-0`, hybrid 0.743, score 0.633 — the
    "What is RAG?" passage. Second: `sample.md::chunk-1` (0.512),
    third: `sample.md::chunk-2` (0.331).
- `python -m src.retrieval "deduplication" --source sample-2.md --top-k 2`
  - Only `sample-2.md` chunks returned; top is `sample-2.md::chunk-0`
    at hybrid 0.641.
- `python -m src.retrieval "MCP" --min-score 0.5 --top-k 2`
  - Top result: `sample.md::chunk-2` (the MCP passage) at hybrid
    0.668; second `sample.md::chunk-3` at 0.580.

## Not in scope today

No LLM chat (Days 5–6 add `POST /ask` with answers and citations),
no MCP server, no web UI. Day 5 will use this `search` as its
retrieval step.
