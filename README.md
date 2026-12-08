# GenAI RAG + MCP Assistant

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-56%20passed-brightgreen.svg)](#testing)
[![Status](https://img.shields.io/badge/status-Day%205%20of%2010-orange.svg)](#roadmap)

A document Q&A assistant built with **Retrieval-Augmented Generation (RAG)** and exposed through a **Model Context Protocol (MCP)** server — **Project 1 of a 10-day Generative AI series**.

Upload your own documents (PDF, text, Markdown), ask questions in plain language, and get answers grounded in your documents — with citations to the exact passages used. No paid API key is needed for the core pipeline: embeddings and retrieval run fully locally.

> **Live status:** Days 1–5 are complete and tested. Day 6 (citations and answer quality) is next.

---

## Table of Contents

- [Why this project?](#why-this-project)
- [Features](#features)
- [How it works](#how-it-works)
- [Tech stack](#tech-stack)
- [Quickstart](#quickstart)
- [Usage](#usage)
- [Example output](#example-output)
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
| RAG chat API — ask a question, get an answer with citations | 🔜 Planned | 5–6 |
| MCP server exposing `search`, `ingest`, and `list-documents` | 🔜 Planned | 7 |
| Web UI — upload documents and chat in the browser | 🔜 Planned | 8 |
| Evals — measure answer quality against a small question set | 🔜 Planned | 9 |
| Final README, demo, and retrospective | 🔜 Planned | 10 |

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
                                     (Day 7)
```

1. **Ingest (Days 1–2)** — documents are loaded, cleaned, and split into overlapping chunks, each tagged with its source file, chunk id, and character offsets. Identical chunks are deduplicated.
2. **Embed & index (Day 3)** — each chunk is embedded locally with `all-MiniLM-L6-v2` and stored in ChromaDB, persisted under `data/chroma_db/` (not committed to Git).
3. **Retrieve (Day 4)** — a query is embedded and matched against the index. Results are ranked by a hybrid score — `0.7 × embedding similarity + 0.3 × keyword overlap` — so a chunk using your exact words gets a boost even if the embedding alone ranks it second. Results can be filtered by source file or a minimum score.
4. **Answer (Days 5–6)** — the top chunks will be passed to an LLM with a citation-aware prompt, so answers stay grounded in your documents.

## Tech stack

- **Python 3.10+**
- **ChromaDB** — vector store
- **sentence-transformers** (`all-MiniLM-L6-v2`) — local embeddings
- **pypdf** — PDF text extraction
- **FastAPI + Uvicorn** — API server (Days 5+)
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

Returns the answer plus one citation per passage used — chunk id, source file, hybrid score and excerpt — so every claim can be checked against its source. `GET /health` reports the indexed chunk count, and interactive docs live at `/docs`. With no results the API says so honestly instead of inventing an answer. The default provider is a local extractive stub (no API key); a real model provider can replace it later without changing the API — see [`docs/DAY5.md`](docs/DAY5.md).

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
│   ├── llm.py           # LLM provider interface + local extractive stub (Day 5)
│   └── api.py           # FastAPI chat API: POST /ask with citations (Day 5)
├── tests/
│   ├── test_ingest.py
│   ├── test_chunk.py
│   ├── test_vector_store.py
│   ├── test_retrieval.py
│   └── test_api.py
├── data/
│   ├── sample.md        # sample document about RAG and MCP
│   └── sample-2.md      # second sample document (batch loading)
├── docs/
│   ├── PLAN.md          # the 10-day plan
│   ├── DAY1.md
│   ├── DAY2.md
│   ├── DAY3.md
│   ├── DAY4.md
│   └── DAY5.md          # what Day 5 delivered, with verification
├── requirements.txt
└── README.md
```

The persisted ChromaDB index (`data/chroma_db/`) and virtual environment are gitignored — they are rebuilt locally, not committed.

## Testing

```bash
python -m pytest -q
```

**56 tests passing** (Days 1–5), covering ingestion, chunking, deduplication, embeddings, vector-store indexing and retrieval, hybrid ranking, source/min-score filtering, both CLIs, and the chat API with its citation and validation rules. Retrieval and API tests use an in-memory ChromaDB collection, so they never touch `data/chroma_db/`.

See [`docs/DAY5.md`](docs/DAY5.md) for the latest day's verification, and [`docs/PLAN.md`](docs/PLAN.md) for the full 10-day plan.

## Roadmap

| Day | Focus | Status |
| --- | --- | --- |
| 1 | Project setup, ingestion and chunking | ✅ Done |
| 2 | Ingestion polish: batch loading, metadata, CLI | ✅ Done |
| 3 | Embeddings + ChromaDB vector store | ✅ Done |
| 4 | Retrieval: search, ranking, top-k | ✅ Done |
| 5 | RAG chat API (FastAPI) | ✅ Done |
| 6 | Citations and answer quality | Next |
| 7 | MCP server (`search`, `ingest`, `list-documents`) | Planned |
| 8 | Web UI | Planned |
| 9 | Evals + polish | Planned |
| 10 | README, demo, final commit | Planned |

After Day 10, a new repository and a new best project begin.

## Contributing

This is a learning project built one day at a time. Suggestions and small improvements are welcome — please open an issue or a pull request, and keep changes focused and tested (`python -m pytest -q`).

## License

MIT — see [LICENSE](LICENSE).

---

*Built by [Muhammad Faisal Fayaz](https://github.com/Muhammad-Faisal-Fayaz) as Project 1 of a 10-day Generative AI series.*
