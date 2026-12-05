# 10-day plan — genai-rag-mcp-assistant

Project 1 of a 10-day Generative AI series. One commit per day. After Day 10,
a new repository and a new best project begin.

## Goal

A document Q&A assistant: upload PDFs / text / Markdown, ask questions in
plain language, and get answers grounded in your documents, with citations.
The knowledge base is also exposed through an MCP server so Claude, Cursor,
and other MCP clients can query it.

## Tech stack

Python 3.10+, FastAPI + Uvicorn, ChromaDB, sentence-transformers, pypdf,
pytest. No paid API key required for the core pipeline (local embeddings;
the LLM layer will use a pluggable provider, defaulting to a local/optional
one).

## Day by day

### Day 1 — Project setup, ingestion and chunking (today)
- Repo scaffold, README, requirements, `.gitignore`
- `src/config.py` — paths, chunk size 500, overlap 50
- `src/ingest.py` — load `.pdf` (pypdf), `.txt`, `.md`; clean text
- `src/chunk.py` — overlapping chunks with source, chunk id, char offsets
- Tests for ingestion and chunking (no API key / LLM call)
- Sample document to prove the pipeline end to end

### Day 2 — Ingestion polish
- Batch loading a whole folder, per-file metadata (size, type, page count)
- Small CLI: `python -m src.ingest data/` style entry point
- Deduplication of identical chunks

### Day 3 — Embeddings + vector store
- `sentence-transformers` embeddings, ChromaDB collection
- Index the sample document; persist to `data/chroma_db/`

### Day 4 — Retrieval
- Search API: embed a query, return top-k chunks with scores
- Hybrid tweak: rank by similarity, filter by source
- Retrieval tests on the sample document

### Day 5 — RAG chat API
- FastAPI app: `POST /ask` with question → answer + cited chunks
- Pluggable LLM provider interface (local stub first)

### Day 6 — Citations and answer quality
- Answers cite chunk ids and source files; refusal when nothing relevant
- Prompt template tuning; a few golden Q&A checks

### Day 7 — MCP server
- MCP server exposing `search`, `ingest`, `list-documents`
- Config example for Claude Desktop / Cursor

### Day 8 — Web UI
- Simple upload + chat page (FastAPI templates or a small frontend)
- Upload a PDF in the browser, ask questions about it

### Day 9 — Evals + polish
- Small eval set (questions + expected sources), score retrieval + answers
- Fix the weakest cases; tidy code and tests

### Day 10 — README, demo, final commit
- Final README with screenshots / demo transcript
- Full test run, final commit, project retrospective in `docs/`
