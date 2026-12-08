# GenAI RAG + MCP Assistant

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-135%20passed-brightgreen.svg)](#testing)
[![Status](https://img.shields.io/badge/status-Complete-brightgreen.svg)](#roadmap)

A document Q&A assistant built with **Retrieval-Augmented Generation (RAG)** and exposed through a **Model Context Protocol (MCP)** server — **Project 1 of a 10-day Generative AI series**.

Upload your own documents (PDF, text, Markdown), ask questions in plain language, and get answers grounded in your documents — with citations to the exact passages used. No paid API key is needed for the core pipeline: embeddings and retrieval run fully locally.

> **Live status:** All 10 days are complete and tested — 135 tests passing, 12/12 evals passing. See the [demo transcript](#demo-transcript) and the [retrospective](docs/RETROSPECTIVE.md).

---

## Table of Contents

- [Why this project?](#why-this-project)
- [Features](#features)
- [How it works](#how-it-works)
- [Tech stack](#tech-stack)
- [Quickstart](#quickstart)
- [Usage](#usage)
- [Example output](#example-output)
- [Live demo](#live-demo)
- [Demo transcript](#demo-transcript)
- [Evals](#evals)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

---

## Why this project?

Large language models are powerful, but they hallucinate and they don't know *your* documents. This project fixes both problems:

1. **Grounding** — every answer comes from passages retrieved from your own files.
2. **Citations** — every result points back to its source file and chunk, so you can verify it.
3. **Local-first** — ingestion, embeddings, and retrieval run on your machine, with no API key and no data leaving your computer for Days 1–4.
4. **Open protocol** — the finished assistant is exposed as an MCP server, so Claude, Cursor, and other MCP clients can query your knowledge base directly.

It is built in public, one focused day at a time, so each day's code is small, tested, and easy to follow.

## Features

| Feature | Status | Day |
| --- | --- | --- |
| Load PDF, `.txt`, and `.md` files; clean text; split into overlapping chunks (500 chars, 50 overlap) with source metadata | ✅ Done | 1 |
| Batch-load a whole folder with per-file metadata (size, type, page count), a `python -m src.ingest data/` CLI, and deduplication of identical chunks | ✅ Done | 2 |
| Local embeddings (`all-MiniLM-L6-v2`, 384-dim, L2-normalised) and a ChromaDB vector store, with a `python -m src.vector_store data/` CLI | ✅ Done | 3 |
| Retrieval search API with 0–1 scores, keyword-boosted hybrid ranking, and filtering by source file and minimum score | ✅ Done | 4 |
| RAG chat API — ask a question, get an answer with citations | ✅ Done | 5 |
| Citations and answer quality — citations cover only passages actually used, a relevance gate refuses weak matches, prompt templates for real LLM providers, and 8 golden Q&A checks | ✅ Done | 6 |
| MCP server exposing `search`, `ingest`, and `list-documents` over stdio (official `mcp` SDK), with the Day 6 relevance gate applied to search | ✅ Done | 7 |
| Web UI — upload documents and chat in the browser (`GET /ui`, `POST /upload`) | ✅ Done | 8 |
| Evals — 12-question eval set and runner measuring top-1 accuracy, citation validity, refusal behaviour, and keyword coverage; the extractive provider now quotes the sentence that answers the question, not the chunk's opening lines | ✅ Done | 9 |
| Final README, demo, and retrospective | ✅ Done | 10 |

## How it works

```
Your documents                Your question
  (.pdf / .txt / .md)                │
        │                            ▼
   ┌────▼─────┐              ┌──────────────┐
   │ Ingest   │              │  Retrieval   │
   │ + chunk  │── chunks ──▶ │  (Day 4)     │
   └────┬─────┘              │  hybrid rank │
        │                    └──────┬───────┘
   ┌────▼────────┐                  │
   │ Embeddings  │                  ▼
   │ + ChromaDB  │           Best chunks
   │ (Day 3)     │           + scores
   └─────────────┘                  │
                                    ▼
                        RAG chat + citations
                        (Days 5–6)  •  MCP server
                                     (Day 7)  •  Web UI
                                     (Day 8)
```

1. **Ingest (Days 1–2)** — documents are loaded, cleaned, and split into overlapping chunks, each tagged with its source file, chunk id, and character offsets. Identical chunks are deduplicated.
2. **Embed & index (Day 3)** — each chunk is embedded locally with `all-MiniLM-L6-v2` and stored in ChromaDB, persisted under `data/chroma_db/` (not committed to Git).
3. **Retrieve (Day 4)** — a query is embedded and matched against the index. Results are ranked by a hybrid score — `0.7 × embedding similarity + 0.3 × keyword overlap` — so a chunk using your exact words gets a boost even if the embedding alone ranks it second. Results can be filtered by source file or a minimum score.
4. **Answer (Days 5–6)** — the top chunks are passed to an LLM with a citation-aware prompt, so answers stay grounded in your documents. Citations cover only the passages the answer actually cites, and a relevance gate (`MIN_ANSWER_SCORE = 0.30`) refuses questions the documents don't cover instead of quoting something irrelevant.

## Tech stack

- **Python 3.10+**
- **ChromaDB** — vector store
- **sentence-transformers** (`all-MiniLM-L6-v2`) — local embeddings
- **pypdf** — PDF text extraction
- **FastAPI + Uvicorn** — API server (Days 5+)
- **Model Context Protocol** — official `mcp` Python SDK, stdio server (Day 7)
- **pytest** — tests

## Quickstart

```bash
git clone https://github.com/Muhammad-Faisal-Fayaz/genai-rag-mcp-assistant.git
cd genai-rag-mcp-assistant
python -m venv .venv
source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **Note:** `sentence-transformers` pulls in PyTorch, which is large (~6 GB installed). The first model download also needs internet access. If the Hugging Face XET endpoint is blocked in your environment, the code already sets `HF_HUB_DISABLE_XET=1` in `src/embeddings.py`.

Then run the tests and index the sample documents:

```bash
python -m pytest -q
python -m src.vector_store data/
```

## Usage

### 1. Ingest a folder

```bash
python -m src.ingest data/
python -m src.ingest data/ --recursive
```

Loads every supported document in the folder, chunks it, deduplicates it, and prints a per-file summary. For the two sample documents it reports **2 documents, 6 chunks**.

### 2. Build the vector index

```bash
python -m src.vector_store data/
python -m src.vector_store data/ --query "What is Retrieval-Augmented Generation?"
python -m src.vector_store data/ --reset   # rebuild from scratch
```

Indexes 6 chunks from the 2 sample documents into the `documents` collection.

### 3. Search the index

```bash
python -m src.retrieval "What is Retrieval-Augmented Generation?"
python -m src.retrieval "deduplication" --source sample-2.md --top-k 2
python -m src.retrieval "MCP" --min-score 0.5 --top-k 2
python -m src.retrieval "MCP" --no-keyword   # embedding similarity only
```

Options: `--top-k N` (default 5), `--source <file>`, `--min-score <0–1>`, `--no-keyword`, `--persist-dir`, `--collection`. The search queries the already-built index — it does not re-index.

You can also use the search API from Python:

```python
from src.retrieval import Retriever

retriever = Retriever.open()  # opens data/chroma_db/
results = retriever.search("What is Retrieval-Augmented Generation?", top_k=3)
for r in results:
    print(f"{r['hybrid_score']:.3f}  {r['chunk_id']}  ({r['source']})")
    print(r["text"][:200])
```

Each result includes `text`, `source`, `chunk_id`, character offsets, `distance`, plus `score` (embedding similarity, 0–1), `keyword_score` (word overlap, 0–1), and `hybrid_score` (the blend actually ranked on).

### 4. Ask questions over HTTP

```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Retrieval-Augmented Generation?"}'
```

Returns the answer plus one citation per passage actually used — chunk id, source file, hybrid score and excerpt — so every claim can be checked against its source. Citations are parsed from the answer's `[n]` markers, so a passage the answer never cites gets no citation. If the best retrieved passage scores below the relevance gate (`MIN_ANSWER_SCORE = 0.30` in `src/config.py`), the API refuses honestly instead of quoting an irrelevant passage — even when retrieval returned weak results. `GET /health` reports the indexed chunk count, and interactive docs live at `/docs`. The default provider is a local extractive stub (no API key); a real model provider can replace it later without changing the API, using the prompt templates in `src/prompt.py` — see [`docs/DAY5.md`](docs/DAY5.md) and [`docs/DAY6.md`](docs/DAY6.md).

### 5. Use the web UI (upload + chat)

```bash
python -m src.api   # or: uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/ui in a browser. Pick a PDF, `.txt`, or `.md` file and click **Upload** — the file is saved to `data/uploads/` (gitignored) and indexed on the spot, so you can ask about it right away without restarting the server or rebuilding the index. Then type a question and click **Ask**: the answer appears with one citation per passage actually used (number, chunk id, source file, and hybrid score). The same Day 6 relevance gate applies — a question the documents don't cover is refused honestly instead of answered from an irrelevant passage. See [`docs/DAY8.md`](docs/DAY8.md) for the full verification.

### 6. Use it from Claude Desktop or Cursor (MCP)

```bash
python -m src.mcp_server
```

The MCP server exposes three tools over stdio — `search`, `ingest`, and `list-documents` — so any MCP client can query your knowledge base directly. Add this to your client's MCP config (a copy is in `mcp_config.example.json`; adjust the paths to your checkout):

```json
{
  "mcpServers": {
    "genai-rag-mcp-assistant": {
      "command": "/path/to/project/.venv/bin/python",
      "args": ["-m", "src.mcp_server"],
      "cwd": "/path/to/project"
    }
  }
}
```

- `search` — search the indexed documents; returns the best chunks with text, source, chunk_id, and 0–1 scores. Returns an empty result list (never invented passages) when nothing relevant is found, and the Day 6 relevance gate (0.30) applies as a floor on `min_score`.
- `ingest` — add a document: either a file path (`.pdf` / `.txt` / `.md`) or inline text plus a `source` name. Returns the source and chunk count indexed.
- `list-documents` — list the documents in `data/` with size, type, and page count.

See [`docs/DAY7.md`](docs/DAY7.md) for the full verification (live stdio session: `tools/list` returns all three tools, and `search` for "What is MCP?" tops at `sample.md::chunk-2`, 0.709).

## Example output

```text
$ python -m src.retrieval "What is Retrieval-Augmented Generation?" --top-k 3
1. [0.743] sample.md::chunk-0 (score 0.633)
   What is Retrieval-Augmented Generation? ...
2. [0.512] sample.md::chunk-1 (score 0.445)
   ...
3. [0.331] sample.md::chunk-2 (score 0.330)
   ...
```

The top result is the correct "What is RAG?" passage from `sample.md`, and `--source sample-2.md` returns only chunks from that file.

## Live demo

- **Live demo:** https://genai-rag-mcp-assistant.vercel.app
- **GitHub:** https://github.com/Muhammad-Faisal-Fayaz/genai-rag-mcp-assistant

Try it: open the demo, type "What is MCP?", and the MCP passage comes back first. One honest note — the deployed demo is the **Day 4 keyword-search demo** (`vercel-demo/`), not the full chat API: the full pipeline (local embeddings + ChromaDB) is too heavy for a Vercel serverless function, so the demo ranks the same 6 sample chunks with keyword/TF-IDF search instead. The full pipeline — chat API, relevance gate, MCP server, web UI — runs locally as described in [Usage](#usage). Checked live on Day 10: homepage HTTP 200, `/api/search?q=What is MCP?` returns the MCP passage first.

## Demo transcript

Real answers from the local API server on Day 10 (`python -m src.api`, persisted index, 6 chunks). Full results, including the raw requests, are in [`docs/DAY10.md`](docs/DAY10.md).

**Q: "What is Retrieval-Augmented Generation?"**

> Retrieval-Augmented Generation and the Model Context Protocol What is RAG? Retrieval-Augmented Generation (RAG) is a technique for grounding a large language model in your own documents. [1] A typical RAG pipeline has three stages: ingestion, retrieval, and generation. During ingestion, documents are loaded, cleaned, and split into chunks. Each chunk is embedded into a vector and stored in a vector database such as ChromaDB. [2]

Citations: [1] `sample.md::chunk-0` (0.743) · [2] `sample.md::chunk-1` (0.512)

**Q: "What is MCP?"**

> What is MCP? The Model Context Protocol (MCP) is an open standard for connecting AI assistants to external tools and data sources. [1] In this project, the MCP server will expose tools to search the knowledge base, ingest new documents, and list the documents already indexed. Why combine them? RAG gives an assistant knowledge. MCP gives that knowledge a standard door that any AI assistant can walk through. [2]

Citations: [1] `sample.md::chunk-2` (0.709) · [2] `sample.md::chunk-3` (0.607)

Both top citations match the eval set exactly. The answers quote passages verbatim — the default provider is an extractive stub, not a generative model — so an answer can open with a heading repeated ("Retrieval-Augmented Generation and the Model Context Protocol What is RAG? …"). The content is correct and cited; a real LLM provider (see `src/prompt.py`) would rewrite it.

## Evals

```bash
python -m src.evals            # in-memory index (default)
python -m src.evals --live     # persisted index (data/chroma_db/)
python -m src.evals --json     # machine-readable results
```

The runner (`src/evals.py`) scores the 12 questions in `evals/eval_set.json` — Day 6's 8 golden questions plus 4 new ones (a differently-phrased chunking question, a deduplication question, an MCP-tools question, and a refusal case) — end to end through `POST /ask`, and reports top-1 accuracy, citation validity (every `[n]` maps to a citation, every citation is actually cited), refusal behaviour, and keyword coverage. Exit code is 0 when every case passes. Current results: **12/12 passed** — top-1 accuracy 11/11 (100%), citation validity 12/12 (100%), keyword coverage 100%, refusals 1/1. The evals caught one real weakness: the extractive provider used to quote each chunk's opening sentences, so a question about chunking got an answer of file-intro boilerplate instead of the chunking sentence — fixed in Day 9 by quoting the sentence that best matches the question. Full results, including the before/after, are in [`docs/EVALS.md`](docs/EVALS.md); the day's notes are in [`docs/DAY9.md`](docs/DAY9.md).

## Project structure

```
├── src/
│   ├── __init__.py
│   ├── config.py        # paths, chunk size / overlap, embedding model, ranking weights
│   ├── ingest.py        # load PDF / txt / md, clean text, batch folder loading, CLI
│   ├── chunk.py         # split text into overlapping chunks, deduplicate
│   ├── embeddings.py    # local sentence-transformers embeddings (Day 3)
│   ├── vector_store.py  # ChromaDB store, index_folder, CLI (Day 3)
│   ├── retrieval.py     # search API, hybrid ranking, filters, CLI (Day 4)
│   ├── llm.py           # LLM provider interface + local extractive stub (Day 5; Day 9: quotes the sentence that answers the question)
│   ├── prompt.py        # prompt templates for real LLM providers (Day 6)
│   ├── evals.py         # eval runner: top-1 accuracy, citation validity, refusals, keywords (Day 9)
│   ├── api.py           # FastAPI chat API: POST /ask with citations (Day 5, Day 6 gate + citation fix), web UI + upload (Day 8)
│   └── mcp_server.py    # MCP server: search, ingest, list-documents over stdio (Day 7)
├── tests/
│   ├── test_ingest.py
│   ├── test_chunk.py
│   ├── test_vector_store.py
│   ├── test_retrieval.py
│   ├── test_api.py
│   ├── test_prompt.py   # prompt templates (Day 6)
│   ├── test_golden.py   # golden Q&A checks (Day 6)
│   ├── test_mcp.py      # MCP tools + protocol round-trip (Day 7)
│   ├── test_ui.py       # web UI page + upload endpoint (Day 8)
│   └── test_evals.py    # eval runner scoring logic (Day 9)
├── evals/
│   ├── golden.json      # 8 golden questions with expected top chunk + keywords (Day 6)
│   └── eval_set.json    # 12 eval questions: golden 8 + 4 new (Day 9)
├── data/
│   ├── sample.md        # sample document about RAG and MCP
│   └── sample-2.md      # second sample document (batch loading)
├── docs/
│   ├── PLAN.md          # the 10-day plan
│   ├── DAY1.md
│   ├── DAY2.md
│   ├── DAY3.md
│   ├── DAY4.md
│   ├── DAY5.md
│   ├── DAY6.md          # what Day 6 delivered, with verification
│   ├── DAY7.md          # what Day 7 delivered, with verification
│   ├── DAY8.md          # what Day 8 delivered, with verification
│   ├── DAY9.md          # what Day 9 delivered, with verification
│   ├── DAY10.md         # what Day 10 delivered, with verification
│   ├── RETROSPECTIVE.md # what was built Days 1–10, what worked, what to improve
│   └── EVALS.md         # eval results: per-question table, summary, before/after (Day 9)
├── vercel-demo/         # lightweight keyword-search demo deployed to Vercel (Day 4 demo, not the full chat API)
│   ├── index.html
│   ├── vercel.json
│   └── api/search.py
├── mcp_config.example.json  # Claude Desktop / Cursor config for the MCP server (Day 7)
├── requirements.txt
└── README.md
```

The persisted ChromaDB index (`data/chroma_db/`) and virtual environment are gitignored — they are rebuilt locally, not committed.

## Testing

```bash
python -m pytest -q
```

**135 tests passing** (Days 1–10; Day 10 added no new tests — it is a documentation day), covering ingestion, chunking, deduplication, embeddings, vector-store indexing and retrieval, hybrid ranking, source/min-score filtering, both CLIs, the chat API with its citation and validation rules, the Day 6 citation-integrity and relevance-gate rules, prompt templates, 8 golden Q&A checks run end-to-end, the Day 7 MCP tools (handler behaviour, validation and error cases, plus full protocol round-trips over in-memory streams), the Day 8 web UI (page load, upload + immediate askability, upload validation and filename sanitisation, and the relevance gate after upload), and the Day 9 eval runner (scoring logic with hand-built fixtures) plus the extractive provider's question-relevant quoting. Retrieval, API, golden, MCP, and UI tests use an in-memory ChromaDB collection, so they never touch `data/chroma_db/`; UI tests also point uploads at a temp dir, so they never touch `data/uploads/`.

See [`docs/DAY10.md`](docs/DAY10.md) for the final day's verification, [`docs/RETROSPECTIVE.md`](docs/RETROSPECTIVE.md) for the full retrospective, and [`docs/PLAN.md`](docs/PLAN.md) for the full 10-day plan.

## Roadmap

| Day | Focus | Status |
| --- | --- | --- |
| 1 | Project setup, ingestion and chunking | ✅ Done |
| 2 | Ingestion polish: batch loading, metadata, CLI | ✅ Done |
| 3 | Embeddings + ChromaDB vector store | ✅ Done |
| 4 | Retrieval: search, ranking, top-k | ✅ Done |
| 5 | RAG chat API (FastAPI) | ✅ Done |
| 6 | Citations and answer quality | ✅ Done |
| 7 | MCP server (`search`, `ingest`, `list-documents`) | ✅ Done |
| 8 | Web UI | ✅ Done |
| 9 | Evals + polish | ✅ Done |
| 10 | README, demo, final commit | ✅ Done |

All 10 days are complete — 135 tests passing, 12/12 evals passing, live server verified, demo deployed. Per the plan, the next project starts in a new repository.

## Contributing

This is a learning project built one day at a time. Suggestions and small improvements are welcome — please open an issue or a pull request, and keep changes focused and tested (`python -m pytest -q`).

## License

MIT — see [LICENSE](LICENSE).

---

*Built by [Muhammad Faisal Fayaz](https://github.com/Muhammad-Faisal-Fayaz) as Project 1 of a 10-day Generative AI series.*
