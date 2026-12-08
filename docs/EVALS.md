# Evals — answer quality measured

Day 9. `python -m src.evals` runs the 12 questions in
`evals/eval_set.json` end to end through `POST /ask` (FastAPI
TestClient, in-memory index built from `data/` — the same 6 sample
chunks the live server uses, never `data/chroma_db/`) and scores
three things per question, plus keyword coverage:

- **Top-1 accuracy** — the expected chunk comes first.
- **Citation validity** — every `[n]` marker in the answer maps to
  a citation, and every citation is actually cited.
- **Refusal behaviour** — questions the documents do not cover get
  the honest refusal with empty citations, not a quoted passage.
- **Keyword coverage** — the fraction of each case's expected
  keywords that appear in the answer.

`python -m src.evals --live` runs the same set against the
persisted index (`data/chroma_db/`; build it first with
`python -m src.vector_store data/`). Exit code is 0 when every
case passes, 1 otherwise. The runner's scoring logic is unit-tested
in `tests/test_evals.py` with hand-built fixtures (no model, no
index).

## Latest run (after the Day 9 fix)

```
$ python -m src.evals
Passed: 12/12
Top-1 accuracy: 11/11 (100%)
Citation validity: 12/12 (100%)
Keyword coverage: 100%
Refusals: 1/1 passed
```

The same run against the persisted index (`--live`) gives the
identical 12/12 — the in-memory and on-disk indexes hold the same
6 chunks from the same 2 sample documents.

## Per-question results

| # | Question | Top chunk (score) | Keywords | Citations | Result |
| --- | --- | --- | --- | --- | --- |
| 1 | What is Retrieval-Augmented Generation? | sample.md::chunk-0 (0.743) | 2/2 | valid | PASS |
| 2 | What is MCP? | sample.md::chunk-2 (0.709) | 2/2 | valid | PASS |
| 3 | What is chunking? | sample-2.md::chunk-0 (0.594) | 2/2 | valid | PASS |
| 4 | Why does deduplication matter? | sample-2.md::chunk-0 (0.486) | 2/2 | valid | PASS |
| 5 | What are the stages of a RAG pipeline? | sample.md::chunk-1 (0.698) | 3/3 | valid | PASS |
| 6 | Why combine RAG and MCP? | sample.md::chunk-3 (0.671) | 2/2 | valid | PASS |
| 7 | How does an MCP server expose tools? | sample.md::chunk-3 (0.661) | 2/2 | valid | PASS |
| 8 | What happens during ingestion? | sample.md::chunk-1 (0.403) | 2/2 | valid | PASS |
| 9 | How are long documents split so they fit in the embedding model's context window? | sample-2.md::chunk-0 (0.553) | 2/2 | valid | PASS |
| 10 | Why are identical chunks kept only once? | sample-2.md::chunk-1 (0.672) | 2/2 | valid | PASS |
| 11 | What tools does the MCP server expose? | sample.md::chunk-3 (0.667) | 3/3 | valid | PASS |
| 12 | What is the capital of France? | — (refused) | — | valid (none) | PASS |

Questions 1–8 are Day 6's golden set (`evals/golden.json`,
unchanged); 9–11 are new Day 9 questions (chunking phrasing,
deduplication, MCP tools) and 12 is the refusal case. Expected
tops were measured, not guessed — e.g. the deduplication question
tops at `sample-2.md::chunk-1` (0.672), the chunk that actually
says "identical chunks are kept only once", while the looser
"Why does deduplication matter?" tops at `chunk-0`.

## Before the fix (baseline run, same runner, same set)

```
Passed: 11/12
Top-1 accuracy: 11/11 (100%)
Citation validity: 12/12 (100%)
Keyword coverage: 91%
Refusals: 1/1 passed
```

Retrieval and citations were already perfect; the one failure was
question 9 — the answer never said "overlapping" or "context
window" even though the top chunk (correctly retrieved at 0.553)
contains both words. That is the weakest case the evals found, and
it is fixed in `src/llm.py` — see [DAY9.md](DAY9.md) for the
before/after.

## Extra probes (not in the eval set)

Two questions were probed by hand because they test behaviour the
set does not cover:

- **"What is a vector database used for in this project?"** —
  retrieval tops at `sample.md::chunk-1` (0.378), but before the
  fix the answer quoted the chunk's opening sentences and never
  said "vector database" or "ChromaDB", even though the chunk does.
  After the fix the answer quotes *"Each chunk is embedded into a
  vector and stored in a vector database such as ChromaDB. During
  retrieval, the user's question is embedded the same way and the
  nearest chunks are fetched. [1]"* — both terms present. (This
  probe also exposed a second wart — the quote used to end
  mid-sentence on a chunk-boundary fragment, "…the question and
  the retrieved" — fixed by the same change; see
  [DAY9.md](DAY9.md).)
- **"How does the relevance gate decide when to refuse a
  question?"** — refused honestly (best match 0.202, below the
  0.30 gate). Correct behaviour, not a failure: the sample
  documents never describe the relevance gate — only
  `docs/DAY6.md` does, and it is not indexed. If the gate itself
  ever needs to be askable, index the docs.

## What the evals do not cover

- Only 12 questions over 2 short sample documents; real
  documents will surface ranking misses this set cannot see.
- The extractive stub quotes passages, so "answer quality" here
  mostly measures retrieval + quoting, not generation — a real
  LLM provider (Day 6's `src/prompt.py` is ready for one) will
  need its own eval pass.
- The weak second passage from Day 6 is still quoted when it
  scores below the gate (e.g. 0.257 for "What is chunking?"):
  the provider quotes the top 2 passages by rank alone. The
  first passage is always above the gate (the API refuses
  otherwise), but a per-passage filter is still open as polish.
