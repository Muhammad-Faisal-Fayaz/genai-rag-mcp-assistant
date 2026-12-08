# Day 5 — RAG chat API

## Delivered

- `src/llm.py` — the provider interface the chat API uses:
  `BaseLLMProvider.generate(question, passages)` returns the answer
  text, with citation markers `[1]`, `[2]` … referring to the
  passages by position. `ExtractiveProvider` is the local stub that
  ships first: no model call, no API key — it answers by quoting the
  opening sentences of the top passages (at most 2), each followed by
  its citation marker, trimmed to whole sentences and with Markdown
  heading markers stripped. A real model provider (OpenAI-compatible,
  local llama-server, …) can replace it later without touching the
  API.
- `src/api.py` — FastAPI app (`create_app(retriever=None,
  provider=None)`): `GET /` (service info + chunk count), `GET
  /health` (`{"status": "ok", "chunks_indexed": 6}`), and `POST /ask`
  with `{question, top_k, source, min_score}` → `{question, answer,
  citations, provider}`. Each citation carries `number` (matching
  the `[n]` marker in the answer), `chunk_id`, `source`, hybrid
  `score` (0-1) and a 200-character excerpt. With no results the API
  answers honestly — "I couldn't find anything relevant in your
  documents…" — with empty citations, instead of inventing one.
  Validation is done by Pydantic: empty or whitespace-only
  questions, `top_k` outside 1-20 and `min_score` outside 0-1 are
  rejected with a 422. Run it with `uvicorn src.api:app --host
  127.0.0.1 --port 8000` or `python -m src.api`; interactive docs
  at `/docs`. Tests pass an in-memory retriever, so they never touch
  `data/chroma_db/`.
- `src/config.py` — added `API_HOST` (`127.0.0.1`) and `API_PORT`
  (8000).
- Tests: 15 new tests in `tests/test_api.py` (health / root, answer
  + citations incl. sequential numbering and the RAG passage first,
  source filter, top-k, honest no-results answer via unknown source
  and via a high min-score, 422s for empty question / bad top-k /
  bad min-score, base-provider contract, extractive stub with empty
  passages and with two passages, sentence trimming, heading
  stripping).
- README: badges and live status moved to Day 5, roadmap updated
  (Day 5 done, Day 6 next), project structure and testing counts
  updated, and a new "Ask questions over HTTP" usage section.

## How to run it

```bash
python -m pytest -q
python -m src.vector_store data/   # build the index first (Day 3)
uvicorn src.api:app --host 127.0.0.1 --port 8000
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Retrieval-Augmented Generation?"}'
```

## Verification (this run)

- `python -m pytest -q` — **56 passed** (41 from Days 1–4, 15 new).
  One failure on the first run (whitespace-only question reached
  retrieval and raised instead of a 422) was fixed with a Pydantic
  field validator in `AskRequest`, then all tests passed.
- Live server against the saved index (`data/chroma_db/`, 6 chunks):
  `GET /health` → `{"status": "ok", "chunks_indexed": 6}`.
  `POST /ask` "What is Retrieval-Augmented Generation?" → answer
  quoting the RAG passage first (`sample.md::chunk-0`, hybrid
  0.743) with `[1]`, plus 4 further citations. `POST /ask` "What is
  MCP?" → the MCP passage first (`sample.md::chunk-2`, hybrid
  0.709) with `[1]`.
- Known limits (Day 6's job): the extractive answer quotes the
  opening sentences of a chunk, and a chunk can start mid-section,
  so the quoted sentence is not always the most on-topic one; the
  stub also cannot synthesise across passages the way a real model
  can. The plumbing — retrieval, citations, honest refusal — is what
  Day 5 proves.
