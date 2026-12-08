# Vercel demo — GenAI RAG + MCP Assistant (professional UI)

The live demo of the completed project (all 10 days), deployed at
https://genai-rag-mcp-assistant.vercel.app

- `index.html` — professional search + ask page: hero, Ask / Search
  tabs, example questions, answer with citations, how-it-works and
  the 10-day timeline.
- `api/search.py` — `GET /api/search?q=...&top_k=3` — lightweight
  keyword search over the 6 pre-chunked sample chunks.
- `api/ask.py` — `POST /api/ask {"question": "..."}` — answer with
  citations, mirroring the Day 5/6 chat API: extractive answer from
  the best-matching sentences, citations only for passages used,
  relevance gate (0.30) with an honest refusal when nothing matches.
- `api/chunks.json` — the 6 chunks, generated from `data/sample.md`
  and `data/sample-2.md` with the repo's own chunking (500 chars,
  50 overlap, deduplicated).

## Why lightweight?

The full local pipeline uses `sentence-transformers`
(`all-MiniLM-L6-v2`) + ChromaDB, a FastAPI chat API and a real MCP
server — far too heavy for a Vercel serverless function. That
pipeline stays in the GitHub repo and runs locally (135 tests
passing, 12/12 evals passing). This demo shows the same retrieval
and chat idea, with keyword ranking instead of embeddings.

## Deploy

Vercel project `genai-rag-mcp-assistant`. Deploy this folder as the
project root (or via the Vercel connector with these files inlined).
No build step, no environment variables, no API keys.
