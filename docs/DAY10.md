# Day 10 — README, demo, final commit

The final day. No new features, no new tests: the project is finished,
so today is about proving it end to end one last time and writing it up
honestly — a final README with a real demo transcript, the evals re-run,
a live-server check, and a retrospective.

## Delivered

- **Final README** — status badges updated to Day 10 complete
  (135 tests passing), a demo transcript with the exact answers from
  the live-server check below, the live Vercel demo and GitHub links,
  a complete project structure listing, and the roadmap marked all
  10 days done. The Vercel demo is described honestly: it is the
  Day 4 keyword-search demo, not the full chat API.
- **`docs/DAY10.md`** — this file: what Day 10 delivered, the full
  test run, the eval re-run, and the live-server check results.
- **`docs/RETROSPECTIVE.md`** — what was built Days 1–10, what
  worked well, and what was hard / what to improve next time.

## Full test run

```bash
$ python -m pytest -q
135 passed in 40.26s
```

All 135 tests pass — the same count as Day 9, because Day 10 added no
code and no tests. The suite covers ingestion, chunking,
deduplication, embeddings, vector-store indexing and retrieval,
hybrid ranking, source/min-score filtering, both CLIs, the chat API
with its citation and validation rules, the Day 6 citation-integrity
and relevance-gate rules, prompt templates, 8 golden Q&A checks run
end to end, the Day 7 MCP tools, the Day 8 web UI, and the Day 9 eval
runner scoring logic plus the extractive provider's question-relevant
quoting.

## Eval re-run

```bash
$ python -m src.evals
Passed: 12/12
Top-1 accuracy: 11/11 (100%)
Citation validity: 12/12 (100%)
Keyword coverage: 100%
Refusals: 1/1 passed
```

Identical to the Day 9 result — no code changed since, so no
regression. Per-question results are in [`EVALS.md`](EVALS.md);
exit code 0.

## Live-server check

Server started with `python -m src.api` (uvicorn on
`http://127.0.0.1:8000`), persisted index, no re-indexing:

```bash
$ curl -s http://127.0.0.1:8000/health
{"status":"ok","chunks_indexed":6}
```

### Question 1 — "What is Retrieval-Augmented Generation?"

```bash
$ curl -X POST http://127.0.0.1:8000/ask \
    -H "Content-Type: application/json" \
    -d '{"question": "What is Retrieval-Augmented Generation?"}'
```

> Retrieval-Augmented Generation and the Model Context Protocol What
> is RAG? Retrieval-Augmented Generation (RAG) is a technique for
> grounding a large language model in your own documents. [1] A
> typical RAG pipeline has three stages: ingestion, retrieval, and
> generation. During ingestion, documents are loaded, cleaned, and
> split into chunks. Each chunk is embedded into a vector and stored
> in a vector database such as ChromaDB. [2]

Citations (provider: `extractive`):

| # | Chunk | Source | Score |
| --- | --- | --- | --- |
| 1 | `sample.md::chunk-0` | sample.md | 0.743 |
| 2 | `sample.md::chunk-1` | sample.md | 0.512 |

Top citation matches the eval set exactly (`sample.md::chunk-0`,
0.743).

### Question 2 — "What is MCP?"

```bash
$ curl -X POST http://127.0.0.1:8000/ask \
    -H "Content-Type: application/json" \
    -d '{"question": "What is MCP?"}'
```

> What is MCP? The Model Context Protocol (MCP) is an open standard
> for connecting AI assistants to external tools and data sources.
> [1] In this project, the MCP server will expose tools to search the
> knowledge base, ingest new documents, and list the documents
> already indexed. Why combine them? RAG gives an assistant
> knowledge. MCP gives that knowledge a standard door that any AI
> assistant can walk through. [2]

Citations (provider: `extractive`):

| # | Chunk | Source | Score |
| --- | --- | --- | --- |
| 1 | `sample.md::chunk-2` | sample.md | 0.709 |
| 2 | `sample.md::chunk-3` | sample.md | 0.607 |

Top citation matches the eval set exactly (`sample.md::chunk-2`,
0.709).

Both answers are correct, grounded, and cited — and both show the
known cosmetic wart from Day 9: heading text is kept after the
`#`/`##` markers are stripped, so an answer can open with a doubled
heading ("Retrieval-Augmented Generation and the Model Context
Protocol What is RAG? …"). The content is right; the phrasing is
the extractive stub quoting headings verbatim. A real LLM provider
would rewrite it; the stub cannot.

## Live Vercel demo check

The deployed demo at
https://genai-rag-mcp-assistant.vercel.app was checked today:
homepage returns HTTP 200, and `GET /api/search?q=What is MCP?`
returns the MCP passage first. This is the Day 4 keyword-search
demo (`vercel-demo/`), not the full chat API — the full pipeline
(embeddings + ChromaDB) is too heavy for a Vercel serverless
function. See [`RETROSPECTIVE.md`](RETROSPECTIVE.md).

## Files changed today

- `README.md` — final version (badges, demo transcript, live demo
  links, full structure, roadmap complete).
- `docs/DAY10.md` — this file.
- `docs/RETROSPECTIVE.md` — new.

No source code, tests, or eval data changed. The commit is local
only; nothing was pushed to GitHub.

## Project status: complete

All 10 days done — 135 tests passing, 12/12 evals passing, live
server verified, demo deployed. Per the plan in
[`PLAN.md`](PLAN.md), the next project starts in a new repository.
