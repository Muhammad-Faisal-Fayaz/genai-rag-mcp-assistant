# genai-rag-mcp-assistant

A document Q&A assistant built with **Retrieval-Augmented Generation (RAG)** and
exposed through a **Model Context Protocol (MCP)** server — Project 1 of a
10-day Generative AI series.

Upload your own documents (PDF, text, Markdown), ask questions in plain
language, and get answers grounded in your documents, with citations to the
exact passages used.

## Features (planned)

- **Ingestion** — load PDF, `.txt`, and `.md` files, clean the text, and split
  it into overlapping chunks with source metadata. *(Day 1 — done)*
- **Retrieval** — embed chunks and search them with a vector store
  (ChromaDB) so only the most relevant passages reach the model. *(Days 3–4)*
- **RAG chat** — ask questions and get answers with citations to the source
  chunks. *(Days 5–6)*
- **MCP server** — expose `search`, `ingest`, and `list-documents` tools so
  Claude, Cursor, and other MCP clients can query your knowledge base.
  *(Day 7)*
- **Web UI** — upload documents and chat with them in the browser. *(Day 8)*
- **Evals** — measure answer quality against a small question set. *(Day 9)*

## Tech stack

- **Python 3.10+**
- **FastAPI + Uvicorn** — API server (Days 5+)
- **ChromaDB** — vector store (Days 3+)
- **sentence-transformers** — local embeddings (Days 3+)
- **pypdf** — PDF text extraction (Day 1)
- **pytest** — tests

## Setup

```bash
git clone https://github.com/Muhammad-Faisal-Fayaz/genai-rag-mcp-assistant.git
cd genai-rag-mcp-assistant
python -m venv .venv
source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

No API key is needed for Day 1 — ingestion and chunking run fully locally.

## Usage (Day 1)

Run the tests:

```bash
python -m pytest -q
```

Try ingestion on the sample document:

```bash
python -c "from src.ingest import load_document; from src.chunk import chunk_text; \
doc = load_document('data/sample.md'); \
chunks = chunk_text(doc['text'], doc['source']); \
print(f'{len(chunks)} chunks from {doc[\"source\"]}'); \
print(chunks[0]['text'][:200])"
```

## Project structure

```
├── src/
│   ├── __init__.py
│   ├── config.py      # paths, chunk size / overlap, data directory
│   ├── ingest.py      # load PDF / txt / md documents, clean text
│   └── chunk.py       # split text into overlapping chunks with metadata
├── tests/
│   ├── test_ingest.py
│   └── test_chunk.py
├── data/
│   └── sample.md      # sample document for testing ingestion
└── docs/
    ├── PLAN.md        # the 10-day plan
    └── DAY1.md        # what Day 1 delivered
```

## 10-day plan

| Day | Focus |
|-----|-------|
| 1 | Project setup, ingestion and chunking |
| 2 | Ingestion polish: batch loading, metadata, CLI |
| 3 | Embeddings + ChromaDB vector store |
| 4 | Retrieval: search, ranking, top-k |
| 5 | RAG chat API (FastAPI) |
| 6 | Citations and answer quality |
| 7 | MCP server (`search`, `ingest`, `list-documents`) |
| 8 | Web UI |
| 9 | Evals + polish |
| 10 | README, demo, final commit |

After Day 10, a new repository and a new best project begin.

## License

MIT
