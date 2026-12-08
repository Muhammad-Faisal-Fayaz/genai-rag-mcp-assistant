# Retrospective — GenAI RAG + MCP Assistant (Days 1–10)

Project 1 of the 10-day Generative AI series. Built one day at a time,
one commit per day, local-first, no paid API key for the core pipeline.
Final state: **135 tests passing, 12/12 evals passing**, a live API
server verified, a live Vercel demo, and an MCP server any MCP client
can call.

## What was built, day by day

| Day | What was delivered |
| --- | --- |
| 1 | Project setup, ingestion and chunking — load PDF / `.txt` / `.md`, clean text, split into overlapping chunks (500 chars, 50 overlap) with source metadata; 2 sample documents, 6 chunks. |
| 2 | Ingestion polish — batch-load a whole folder with per-file metadata, a `python -m src.ingest data/` CLI, and deduplication of identical chunks. |
| 3 | Embeddings + vector store — local `all-MiniLM-L6-v2` embeddings (384-dim, L2-normalised) in ChromaDB, persisted under `data/chroma_db/`, with a `python -m src.vector_store data/` CLI. |
| 4 | Retrieval — search API with 0–1 scores, keyword-boosted hybrid ranking (`0.7 × embedding + 0.3 × keyword overlap`), source and min-score filters, and a CLI. |
| 5 | RAG chat API — FastAPI `POST /ask` returning an answer with citations, backed by a pluggable LLM provider interface with a local extractive stub as the default (no API key). |
| 6 | Citations and answer quality — citations only for passages the answer actually cites, a relevance gate (`MIN_ANSWER_SCORE = 0.30`) that refuses questions the documents don't cover, prompt templates for real LLM providers, and 8 golden Q&A checks. |
| 7 | MCP server — the official `mcp` SDK over stdio, exposing `search`, `ingest`, and `list-documents`, with a config example for Claude Desktop / Cursor. |
| 8 | Web UI — `GET /ui` upload + chat page and `POST /upload`; an uploaded document is indexed on the spot and askable immediately, with the same relevance gate. |
| 9 | Evals + polish — a 12-question eval set and runner measuring top-1 accuracy, citation validity, refusal behaviour, and keyword coverage (12/12, 100% on every metric), plus a real fix the evals caught: the extractive provider now quotes the sentence that answers the question instead of each chunk's opening lines. |
| 10 | README, demo, final commit — final README with a real demo transcript, the full test run and evals re-verified, a live-server check, and this retrospective. No new code. |

## What worked well

- **One small, tested day at a time.** Each day's scope was small
  enough to finish and verify in a single session, and the test
  count grew steadily (10 → 135) without a day of untested code.
  Nothing was built on top of unverified work.
- **Local-first, no API key.** Embeddings, retrieval, and the
  extractive stub all run on the machine, so the whole pipeline can
  be run, tested, and demoed for free — and the pluggable provider
  interface (`src/llm.py` + `src/prompt.py`) means a real model can
  replace the stub later without touching the API.
- **Hybrid ranking.** The keyword boost (`0.7 × embedding + 0.3 ×
  keyword overlap`) consistently puts the passage that uses the
  question's own words first — top-1 accuracy is 11/11 on the eval
  set, and the two live-server questions both topped at the exact
  expected chunk (0.743 and 0.709).
- **The relevance gate and citation integrity.** Refusing honestly
  ("capital of France", best match below 0.30) is a feature, not a
  gap — and citations that only cover passages actually used keep
  every answer checkable. Both were verified by tests, golden
  checks, and evals, not just claimed.
- **Evals caught a real bug.** Day 9's runner found that the
  extractive provider quoted chunk openings instead of the
  answering sentence (11/12 → 12/12 after the fix). Writing the
  eval set before trusting the answers was the highest-value day
  after Day 4.
- **MCP from day one of the design.** Because the retrieval and
  ingestion code was written as plain functions, exposing it as an
  MCP server on Day 7 was mostly wiring — no rewrite of the core.

## What was hard / what to improve next time

1. **Embeddings are too heavy for serverless deployment.** The
   full pipeline (sentence-transformers + PyTorch, ~6 GB installed)
   cannot run in a Vercel serverless function, so the live demo is
   only the Day 4 keyword-search version (`vercel-demo/`), not the
   chat API. Next time: plan the deployment target first — either
   host the full API on a small VPS/container, or use a hosted
   embedding API so the serverless function stays light. A demo
   that is a visibly cut-down version of the real thing should be
   labelled as such from the start (it is, in the README).
2. **The extractive stub is not a real answerer.** It quotes
   passages rather than synthesising an answer, so answers can open
   with doubled heading text ("Retrieval-Augmented Generation and
   the Model Context Protocol What is RAG? …"), quote a second
   passage that scored below the relevance gate (e.g. 0.257 for
   "What is chunking?"), and never rephrase. The Day 9 fix (quote
   the answering sentence) helped a lot, but the ceiling is
   quoting, not understanding. Next project: plug in a real LLM
   provider early — even a small local model — and re-run the same
   eval set against it, since the evals currently measure retrieval
   + quoting, not generation.
3. **Character-based chunking cuts sentences.** Chunks are cut at
   500 characters, so a chunk can end mid-sentence and a sentence
   can straddle a boundary. The 50-char overlap mitigates it, and
   Day 9's fix drops trailing fragments from quotes, but the
   underlying chunks still contain fragments. Next time: split on
   sentence boundaries first, then pack sentences into chunks up
   to the size limit, so no chunk ever ends mid-sentence.
4. **The eval set is small and the sample data is tiny.** 12
   questions over 2 short, hand-written documents (6 chunks) cannot
   surface ranking misses that real documents would — e.g. near-
   duplicate passages on different topics, or a question whose
   answer spans two chunks. The eval numbers (100% everywhere)
   should be read as "correct on the sample data", not "correct in
   general". Next time: add a second, messier document set (a real
   PDF, overlapping topics) and grow the eval set with it.
5. **Small polish items left open.** The weak second passage is
   still quoted when it scores below the gate (per-passage filter
   still open since Day 6); heading text is kept after markers are
   stripped, which reads doubled. Both are cosmetic, both are
   documented in `docs/DAY9.md` — but a "polish" day that leaves
   known warts should at least list them, which Day 9 did and this
   file repeats so the next project doesn't repeat them.

## If this were built again

Same architecture, same order — ingest → embed → retrieve → answer
→ MCP → UI → evals — but with sentence-aware chunking from Day 1,
a real (even small) LLM provider by Day 5 so the evals measure
generation, a messier second document set for evals, and the
deployment target chosen before the demo is built, not after.
