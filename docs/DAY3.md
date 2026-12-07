# Day 3 — embeddings + vector store

## Delivered

- `src/embeddings.py` — local embeddings with sentence-transformers
  (`all-MiniLM-L6-v2`, 384-dimensional, L2-normalised). `embed_texts`
  embeds a list, `embed_query` embeds one query (rejects empty input).
  The model is loaded lazily and cached; it also sets
  `HF_HUB_DISABLE_XET=1`, because the XET download path is blocked
  (403) in this environment while plain HTTP downloads work.
- `src/vector_store.py` — ChromaDB vector store. `VectorStore` wraps a
  collection: `add_chunks` embeds and upserts chunks (deduplicated
  first, so re-indexing the same `chunk_id` replaces rather than
  duplicates), `query` returns top-k chunks with `text`, `source`,
  `chunk_id`, char offsets and `distance` (lower is closer), and
  `count` reports the collection size. `index_folder` loads a folder
  with `src.ingest.load_folder`, chunks it with `src.chunk`, and
  indexes it; `--reset` deletes the old collection first.
- `src/vector_store.py` — CLI: `python -m src.vector_store data/`
  builds the index, `--query "..."` runs one sample query afterwards,
  `--top-k N` sets how many results to show, `--persist-dir` picks
  where the collection lives.
- `src/config.py` — added `EMBEDDING_MODEL`,
  `EMBEDDING_DIMENSION` (384) and `COLLECTION_NAME` (`"documents"`).
- Tests: 12 new tests in `tests/test_vector_store.py` (embedding
  shape/dimension/normalisation, determinism, empty-input behaviour,
  indexing + count, deduplication, top-k retrieval with the right
  source and offsets, empty-collection query, folder indexing, and
  both CLI paths). Tests use an in-memory ChromaDB collection with a
  unique name per store, so they never touch `data/chroma_db/`.
- `requirements.txt` — no change: `chromadb` and
  `sentence-transformers` were already listed.
- `.gitignore` — already covered `data/chroma_db/`, so the persisted
  index is not meant for GitHub. Verified, no change needed.

## How to run it

```bash
# Set up once (creates .venv; torch is large, ~6 GB installed)
python -m venv .venv
.venv/bin/pip install -r requirements.txt

python -m pytest -q
python -m src.vector_store data/
python -m src.vector_store data/ --query "What is Retrieval-Augmented Generation?"
python -m src.vector_store data/ --reset   # rebuild from scratch
```

## Verification (this run)

- `python -m pytest -q` — **28 passed** (16 from Days 1–2, 12 new)
- `python -m src.vector_store data/ --query "What is Retrieval-Augmented Generation?" --top-k 3`
  - `sample-2.md: 2 chunk(s)`, `sample.md: 4 chunk(s)`
  - `Indexed 6 chunk(s) from 2 document(s) into collection 'documents' (6 total)`
  - Top result: `sample.md::chunk-0`, distance 0.7349 — the "What is
    RAG?" passage. A second check, `query("What is MCP?")`, returned
    `sample.md::chunk-2` (the MCP passage) at distance 0.8304.
  - Persisted index at `data/chroma_db/` (452 KB); reopening it
    reports 6 chunks, so the index survives a new process.
- Environment notes: the first `pip install` failed with "No space
  left on device" because pip's temp dir (`/tmp`, 512 MB) was too
  small for the 539 MB torch wheel — retrying with `TMPDIR` under the
  home directory fixed it. The first model load failed with a 403 on
  the Hugging Face XET endpoint; `HF_HUB_DISABLE_XET=1` (now set in
  `src/embeddings.py`) fixed it.

## Not in scope today

No retrieval API yet (Day 4 adds search/ranking on top of this store),
no LLM chat, no MCP server, no web UI. Nothing was pushed to GitHub —
Day 2 is still unpushed locally, and Day 3 is local-only too.
