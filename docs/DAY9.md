# Day 9 — Evals + polish

## Delivered

- **`evals/eval_set.json`** — 12 questions, each with the expected
  top `chunk_id`, expected source, and keywords the answer must
  contain. The 8 Day 6 golden questions are reused verbatim
  (`evals/golden.json` untouched), plus 4 new ones: a chunking
  question phrased differently from the golden one ("How are long
  documents split so they fit in the embedding model's context
  window?"), a deduplication question that tops at the dedup
  passage itself ("Why are identical chunks kept only once?" →
  `sample-2.md::chunk-1`, 0.672), an MCP-tools question ("What
  tools does the MCP server expose?" → `sample.md::chunk-3`,
  0.667), and a refusal case ("What is the capital of France?",
  `"expects_refusal": true`). Expected tops were measured, not
  guessed.
- **`src/evals.py`** — the eval runner. Runs the set end to end
  through `POST /ask` (TestClient) and reports top-1 accuracy,
  citation validity (every `[n]` maps to a citation, every
  citation is actually cited), refusal behaviour (honest refusal
  + empty citations), and keyword coverage, with a per-question
  table and headline summary. `python -m src.evals` builds an
  in-memory index from `data/` (same 6 sample chunks, never
  `data/chroma_db/`); `--live` runs against the persisted index;
  `--json` prints machine-readable results. Exit code 0 when
  every case passes, 1 otherwise, so it doubles as a CI gate.
  Scoring helpers (`check_citations`, `check_refusal`,
  `score_case`, `summarize`, `load_eval_set`) are plain functions
  so they can be tested without a model or an index.
- **`docs/EVALS.md`** — the eval results: per-question table,
  summary numbers, the before/after for the fix below, and two
  extra hand-run probes (a vector-database question and a
  relevance-gate question).
- **The weakest case, found by the evals and fixed** — see below.
- **Tidy-up** — checked the files touched today for unused
  imports with a small AST script (no linter in the venv):
  none found in `src/evals.py`, `src/llm.py`,
  `tests/test_evals.py`, or `tests/test_api.py`. No large
  refactor; the fix reuses the existing keyword scorer from
  `src/retrieval.py` instead of adding a second one.
- **Tests: 27 new** — 21 in `tests/test_evals.py` (scoring logic
  with hand-built fixtures: citation checks in both directions,
  refusal checks, per-case scoring incl. HTTP errors, summary
  aggregation, eval-set validation) and 6 in `tests/test_api.py`
  for the provider fix (see below).
- **README** updated: Day 9 status, test count (135), an Evals
  section, and project structure.

## The fix: quote the sentence that answers the question

**What the evals found.** Baseline run, before any fix:
`11/12` passed — top-1 accuracy `11/11 (100%)`, citation
validity `12/12 (100%)`, refusals `1/1`, keyword coverage `91%`.
Retrieval and citations were already perfect. The one failure was
the new chunking question: retrieval ranked the right chunk first
(`sample-2.md::chunk-0`, 0.553), but the answer never said
"overlapping" or "context window" even though that chunk contains
both words.

**Before** — `POST /ask` "How are long documents split so they fit
in the embedding model's context window?":

> A second sample document This file exists so Day 2's batch
> loader has more than one document to load. It is deliberately
> short: one paragraph about chunking, and one about why
> deduplication matters. [1] …

The extractive provider (`src/llm.py`) quoted each passage's
*opening* sentences (`_first_sentences`), and this chunk opens
with file-intro boilerplate — the sentence that actually answers
the question sits third in the chunk. A hand-run probe showed the
same failure for "What is a vector database used for in this
project?": the answer never said "vector database" or "ChromaDB".

**The fix** (`src/llm.py`, `ExtractiveProvider` only — no change
to retrieval, the API, or the gate): `_best_sentences(text,
question)` scores each sentence by word overlap with the question
— the same `keyword_overlap` retrieval uses — and quotes from the
best-scoring sentence onwards, continuing with the sentences after
it (still trimmed to whole sentences within `MAX_QUOTE_CHARS`).
Ties go to the earliest sentence; when no sentence overlaps the
question at all it falls back to the opening sentences. The
sentence-splitting and trimming code is shared with
`_first_sentences` (`_clean_text`, `_split_sentences`,
`_take_from`), so the old behaviour is preserved, not duplicated.

**After** — same question:

> Chunking Chunking splits a long document into smaller,
> overlapping pieces so each piece fits in an embedding model's
> context window. The overlap keeps a sentence that straddles a
> boundary from being lost. [1] …

Both missing keywords now appear, and the evals go to `12/12`
(top-1 `11/11`, citations `12/12`, keyword coverage `100%`,
refusals `1/1`). The vector-database probe now answers *"Each
chunk is embedded into a vector and stored in a vector database
such as ChromaDB. …"*.

**A second wart the fix surfaced.** Starting quotes mid-chunk
exposed that a chunk can end mid-sentence (character-based
chunking cuts at 500 chars): the vector-database answer used to
end "…During generation, the question and the retrieved [1]".
`_take_from` now drops a trailing sentence that does not end with
terminal punctuation — unless it is the only sentence, in which
case quoting it beats quoting nothing. Covered by
`test_best_sentences_drops_a_trailing_chunk_fragment` and
`test_best_sentences_keeps_a_lone_truncated_sentence`.

## How to run it

```bash
python -m src.evals            # in-memory index (default)
python -m src.evals --live     # persisted index (data/chroma_db/)
python -m src.evals --json     # machine-readable results
python -m pytest -q            # 135 tests
```

## Verification (this run)

- `python -m pytest -q` — **135 passed** (108 from Days 1–8, 27 new)
- `python -m src.evals` — **12/12 passed**, exit 0:
  top-1 accuracy 11/11 (100%), citation validity 12/12 (100%),
  keyword coverage 100%, refusals 1/1. Baseline before the fix
  was 11/12 (keyword coverage 91%).
- `python -m src.evals --live` — identical **12/12** against the
  persisted index (6 chunks), exit 0.
- Extra probes (in-memory, after the fix): "What is a vector
  database used for in this project?" now quotes the ChromaDB
  sentence with clean sentence boundaries; "How does the relevance
  gate decide when to refuse a question?" is refused honestly
  (best match 0.202 < 0.30) — correct, since the sample documents
  never describe the gate.
- No unused imports in the files touched today (AST check); no
  other files changed.

## Not in scope today

- No real LLM provider — the evals measure retrieval + the
  extractive stub's quoting; a real model will need its own eval
  pass (Day 6's `src/prompt.py` is ready for one).
- The weak second passage from Day 6 is still quoted when it
  scores below the gate (e.g. 0.257 for "What is chunking?"):
  the provider quotes the top 2 passages by rank alone. A
  per-passage filter is still open as polish.
- Cosmetic: a heading immediately followed by a sentence starting
  with the same word reads doubled ("Chunking Chunking splits…")
  because heading markers are stripped but heading text is kept.
  That is the existing `_first_sentences` behaviour, kept as-is.
- Eval set is small (12 questions, 2 short sample documents);
  real documents will surface ranking misses it cannot see.
