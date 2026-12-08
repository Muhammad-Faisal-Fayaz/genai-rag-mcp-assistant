# Day 7 — MCP server (search, ingest, list-documents)

## Delivered

- **`src/mcp_server.py`** — the RAG assistant as a Model Context
  Protocol server over stdio, built on the official `mcp` Python
  SDK (v2.3.0, `MCPServer`), not a hand-rolled JSON-RPC layer. The
  package installed cleanly in the project venv
  (`.venv/bin/pip install mcp`), so no minimal fallback was needed;
  it is now a dependency in `requirements.txt`. The server runs as
  `python -m src.mcp_server` and keeps stdout clean — stdout is the
  JSON-RPC channel, so the module prints nothing.
- **Three tools**, all reusing Days 1–6 code (nothing reimplemented):
  - `search(query, top_k=5, source=null, min_score=0.0)` — Day 4
    retrieval (`src.retrieval.Retriever`) over the persisted index.
    Returns the best chunks with text, source, chunk_id, and 0–1
    scores (`score`, `keyword_score`, `hybrid_score`), best first.
    Honest about misses: an empty result list with a message, never
    invented passages. The Day 6 relevance gate applies as a floor
    (`min_score_applied = max(min_score, MIN_ANSWER_SCORE = 0.30)`),
    so a weak best match is dropped even when the caller passed
    `min_score=0` — the same rule as `POST /ask`.
  - `ingest(path=null, text=null, source=null)` — exactly one of a
    file path or inline text. A path is loaded via `src.ingest`
    (PDF/txt/md), chunked via `src.chunk`, and indexed via
    `src.vector_store`; inline text needs a `source` name. Returns
    the document source, type, size, page count, chunks indexed,
    and the collection total. New chunks are searchable immediately.
  - `list-documents` — the documents in `data/` with the per-file
    metadata from `src.ingest.load_folder` (source, type,
    size_bytes, page_count, char_count), plus the total chunk count
    in the index.
- **Tool handlers are plain methods** (`RAGTools` in
  `src/mcp_server.py`), separate from the MCP wiring, so tests call
  them directly against an in-memory store. The server opens the
  persisted index lazily on first use (`get_tools()`), so importing
  the module never touches `data/chroma_db/` or loads the embedding
  model. `set_tools()` lets tests inject an in-memory handler.
- **`mcp_config.example.json`** at the project root — Claude
  Desktop / Cursor config pointing at the project venv python with
  args `["-m", "src.mcp_server"]` and `cwd` set to the project root.
  Adjust the absolute paths to your own checkout.
- Tests: 23 new tests in `tests/test_mcp.py` (search behaviour and
  validation, ingest from path and inline text plus all error
  cases, list-documents metadata, and two full MCP protocol
  round-trips over in-memory streams: initialize → tools/list →
  tools/call, for `search` and `list-documents`).

## How to run / configure it

```bash
python -m src.vector_store data/   # build the index first (Day 3)
python -m src.mcp_server           # stdio MCP server (no HTTP port)
```

Add this to Claude Desktop (`claude_desktop_config.json`) or
Cursor's MCP settings, adjusting the paths to your checkout:

```json
{
  "mcpServers": {
    "genai-rag-mcp-assistant": {
      "command": "/home/hatch/workspace/projects/genai-rag-mcp-assistant/.venv/bin/python",
      "args": ["-m", "src.mcp_server"],
      "cwd": "/home/hatch/workspace/projects/genai-rag-mcp-assistant"
    }
  }
}
```

A ready-to-copy version is in `mcp_config.example.json`. Restart
the client after adding it; the tools then appear as `search`,
`ingest`, and `list-documents`.

## Verification (this run)

- `python -m pytest -q` — **100 passed** (77 from Days 1–6, 23 new)
- Live server over stdio, spawned with the exact command from
  `mcp_config.example.json` (official MCP Python client):
  - `initialize` ok — server `genai-rag-mcp-assistant`, protocol
    version negotiated `2025-11-25` (the SDK 2.3.0 default)
  - `tools/list` — `["search", "ingest", "list-documents"]`
  - `tools/call search` with query `"What is MCP?"` — 2 results,
    top **`sample.md::chunk-2` at hybrid 0.709**, second
    `sample.md::chunk-3` at 0.607 (same ranking as Day 6's
    `POST /ask` for the same question)
  - `tools/call list-documents` — 2 documents, 6 chunks indexed:
    `sample.md` (md, 1755 bytes), `sample-2.md` (md, 672 bytes)
- The in-memory round-trip tests confirm the same protocol flow
  without touching the on-disk index.

## Not in scope today

No web UI (Day 8), no evals (Day 9), no real LLM provider — the
MCP `search` tool returns passages, not generated answers; a
client (or a future `ask` tool) composes the answer from them.
The server is stdio-only; no SSE or streamable-HTTP transport.
