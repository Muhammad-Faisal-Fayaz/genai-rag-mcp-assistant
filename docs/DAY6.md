# Day 6 — Citations and answer quality

## Delivered

- **Citation integrity fix in `src/api.py`** — Day 5 listed *every*
  retrieved passage as a citation, even though the extractive
  provider only quotes the top 2 (`MAX_PASSAGES_IN_ANSWER = 2` in
  `src/llm.py`). Now the API parses the answer's `[n]` markers
  (`cited_numbers`, `citations_for_answer`) and returns citations
  only for the passages the answer actually cites. Every `[n]` in
  the answer maps to exactly one citation (number, chunk_id,
  source), and markers pointing outside the results are ignored,
  not invented. A question that retrieves 3 passages now returns
  2 citations, not 3.
- **Relevance gate in `src/api.py` + `src/config.py`** — new
  `MIN_ANSWER_SCORE = 0.30`. If the best retrieved passage scores
  below it, `POST /ask` returns the honest "couldn't find anything
  relevant" answer with empty citations, even when retrieval
  returned weak results (retrieval always returns *something* —
  the nearest chunk, however far away). The gate applies even when
  the caller set `min_score=0`. Measured on the 6 sample chunks
  before choosing the threshold: real questions score 0.403 ("What
  happens during ingestion?") to 0.743 ("What is
  Retrieval-Augmented Generation?"), while clearly irrelevant
  questions score 0.000 ("What is the capital of France?") to
  0.072 ("Who won the football match last night?"). 0.30 sits
  between the two groups with room on both sides.
- **`src/prompt.py`** — prompt templates for real LLM providers.
  `build_prompt(question, passages)` returns `{"system", "user"}`;
  `build_messages` returns OpenAI-style chat messages. The system
  prompt instructs the model to answer only from the passages, cite
  every claim with `[n]`, and refuse with the API's exact refusal
  wording when no passage is relevant. Passages are formatted as
  `[n] <chunk_id> (source: <file>)` plus text, so the model's
  markers agree with the API's citations. Not used by the
  extractive stub; a real provider will use it later. Empty
  questions raise `ValueError`; empty passages produce a prompt
  that says "No passages were retrieved."
- **Golden Q&A checks in `evals/golden.json`** — 8 questions, each
  with the expected top `chunk_id`, expected source, and keywords
  the answer must contain. `tests/test_golden.py` runs them
  end-to-end through `POST /ask` (TestClient) against an in-memory
  retriever indexed with the real sample documents (6 chunks),
  checking top citation, answer keywords, and that every `[n]`
  marker maps to a citation. Expected tops were measured, not
  guessed — e.g. "How does an MCP server expose tools?" tops at
  `sample.md::chunk-3` (0.661), not chunk-2.
- `src/api.py` — app version bumped to `day-6`.
- Tests: 21 new tests (5 in `tests/test_api.py` for the citation
  fix and the gate, 7 in `tests/test_prompt.py`, 9 in
  `tests/test_golden.py`: 1 file check + 8 golden cases).

## How to run it

```bash
python -m pytest -q
python -m src.vector_store data/   # build the index first (Day 3)
uvicorn src.api:app --host 127.0.0.1 --port 8000
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Retrieval-Augmented Generation?"}'
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the capital of France?"}'
```

## Verification (this run)

- `python -m pytest -q` — **77 passed** (56 from Days 1–5, 21 new)
- Live server against the saved index (`data/chroma_db/`, 6 chunks),
  `GET /health` — `{"status": "ok", "chunks_indexed": 6}`
- `POST /ask` "What is Retrieval-Augmented Generation?"
  - Answer quotes the RAG passage; **2 citations only** (was 3 on
    Day 5): `sample.md::chunk-0` at 0.743 `[1]`,
    `sample.md::chunk-1` at 0.512 `[2]`.
- `POST /ask` "What is MCP?"
  - Top citation: `sample.md::chunk-2` at 0.709, second
    `sample.md::chunk-3` at 0.607.
- `POST /ask` "What is the capital of France?"
  - Refused by the relevance gate: "I couldn't find anything
    relevant in your documents for that question. Try rephrasing
    it, or add a document that covers it." with `citations: []`.
    (Retrieval's best match for that question scored 0.000.)
- Golden checks: all 8 questions pass end-to-end (top citation,
  answer keywords, citation markers).

## Not in scope today

No MCP server (Day 7), no web UI (Day 8), no real LLM provider —
`src/prompt.py` is ready for one, but the extractive stub still
answers. The second passage quoted by the stub is chosen by rank
alone, so a weak second passage (e.g. 0.257 for "What is
chunking?") can still appear in an answer; per-passage filtering
is left for a later polish day.
