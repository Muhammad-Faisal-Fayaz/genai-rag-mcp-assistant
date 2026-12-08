# Day 8 — Web UI (upload + chat)

## Delivered

- **`GET /ui`** (in `src/api.py`) — a single self-contained HTML page,
  no extra framework, no build step: a file-upload form (PDF / txt /
  md) and a chat box. The page calls the existing `POST /ask` and
  renders the answer with its citations (number, chunk_id, source,
  hybrid score, excerpt). The template lives as a plain string
  constant (`UI_HTML`) in `src/api.py` — no templating dependency,
  and the JavaScript `fetch` calls need no brace-escaping because it
  is not an f-string.
- **`POST /upload`** (in `src/api.py`) — accepts one uploaded file
  (`python-multipart`, already in `requirements.txt`), saves it to
  `data/uploads/` (created if needed; gitignored, so uploads are
  never committed), then runs the same pipeline as the Day 7 MCP
  `ingest` tool: `src.ingest.load_document` → `src.chunk.chunk_text`
  → `retriever.store.add_chunks`. The document is askable
  immediately — the upload indexes into the same vector store
  `POST /ask` searches. Returns JSON with `source`, `name`, `type`,
  `size_bytes`, `chunks_indexed`, and `total_chunks`.
  - Rejects unsupported types with 400 (before saving anything) and
    documents with no indexable text with 400.
  - The saved filename is sanitised with `Path(name).name`, so a
    `../evil.md` filename lands inside `data/uploads/` instead of
    escaping it. Re-uploading the same file upserts by chunk id —
    no duplicates.
  - `create_app()` takes an optional `uploads_dir` (default
    `data/uploads/`); tests point it at a temp dir, so test uploads
    never land in the real `data/` folder.
- **The Day 6 rules still apply in the UI**: the page uses the
  existing extractive provider and citations, and the relevance gate
  (`MIN_ANSWER_SCORE = 0.30`) still refuses weak questions with the
  honest "couldn't find anything" answer instead of a made-up one.
- **Tests: 8 new tests in `tests/test_ui.py`** — page loads (200,
  HTML, upload form + file input + chat input + Ask button +
  `fetch("/upload")` / `fetch("/ask")` wiring), upload a sample .md
  then `POST /ask` finds its content (top citation
  `zorblex.md::chunk-0`), unsupported type → 400, empty document →
  400, missing file → 422, path-traversal filename is contained,
  relevance gate still refuses after an upload, and `GET /` links
  to `/ui`. Uploads use an in-memory store and a temp uploads dir —
  tests never touch `data/chroma_db/` or `data/uploads/`.
- **README** updated: Day 8 status, test count (108), a Web UI
  section (how to open `/ui` and upload), and project structure.

## How to run it

```bash
python -m src.vector_store data/   # build the index first (Day 3)
python -m src.api                  # or: uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/ui in a browser: pick a PDF, `.txt`,
or `.md` file, click Upload, then type a question and click Ask.
The answer appears with one citation per passage actually used.
`GET /` now also lists `"ui": "/ui"`. Uploaded files are saved in
`data/uploads/` (gitignored) and indexed on the spot; no restart
and no re-run of `src.vector_store` is needed.

## Verification (this run)

- `python -m pytest -q` — **108 passed** (100 from Days 1–7, 8 new)
- Live server (`python -m src.api --port 8123`, index built from
  the 2 sample documents, 6 chunks):
  - `GET /health` — 200, `{"status": "ok", "chunks_indexed": 6}`
  - `GET /ui` — 200, `text/html`, 4135 bytes; page contains the
    upload form, file input (`.pdf,.txt,.md`), question input,
    and Ask button
  - `POST /upload` with a sample `quilton.md` (a short made-up text
    about the "Quilton method" of cataloguing river stones) —
    `{"source": "quilton.md", "type": "md", "size_bytes": 333,
    "chunks_indexed": 1, "total_chunks": 7}`
  - `POST /ask` `"What is the Quilton method?"` — answer quotes the
    uploaded document: *"The Quilton method is a made-up way of
    cataloguing river stones by their ripple pattern. Quilton
    collectors sort each stone into one of three ripple classes:
    smooth, banded, or speckled. [1] …"*, top citation
    **`quilton.md::chunk-0` at 0.771** (second citation
    `sample.md::chunk-1` at 0.197 — the extractive provider quotes
    the top 2 passages, as designed)
  - `POST /ask` `"What is the capital of France?"` — refused
    honestly (`"I couldn't find anything relevant…"`, no
    citations): the Day 6 relevance gate holds in the UI flow
  - Re-uploading `quilton.md` returned 200 with the same counts
    (upsert, no duplicate chunks)
- Cleanup after verification: the test upload was deleted from
  `data/uploads/` and the on-disk index was rebuilt from `data/`
  (`python -m src.vector_store data/ --reset`) — back to 6 chunks
  from the 2 sample documents.

## Not in scope today

No evals (Day 9), no real LLM provider — the UI still uses the
local extractive stub, so answers quote the retrieved passages.
No multi-user/auth handling: the upload endpoint trusts whoever
can reach the local server, which is fine for a local tool.
