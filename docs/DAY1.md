# Day 1 — project setup, ingestion and chunking

## Delivered

- Project scaffold: `README.md`, `requirements.txt`, `.gitignore`
- `src/config.py` — project/data paths, `CHUNK_SIZE = 500`,
  `CHUNK_OVERLAP = 50`, supported extensions (`.pdf`, `.txt`, `.md`)
- `src/ingest.py` — loads PDF files via pypdf and `.txt` / `.md` as text;
  `clean_text` normalises whitespace; raises `FileNotFoundError` for a
  missing file and `ValueError` for an unsupported type
- `src/chunk.py` — splits cleaned text into overlapping chunks; each chunk
  has `text`, `source`, `chunk_id`, `start_char`, `end_char`
- `tests/test_ingest.py` and `tests/test_chunk.py` — 10 tests, all runnable
  with no API key and no LLM call
- `data/sample.md` — a short document about RAG and MCP used to prove the
  pipeline
- `docs/PLAN.md` — the full 10-day plan

## How to run it

```bash
pip install -r requirements.txt
python -m pytest -q
python -c "from src.ingest import load_document; from src.chunk import chunk_text; \
doc = load_document('data/sample.md'); \
chunks = chunk_text(doc['text'], doc['source']); \
print(f'{len(chunks)} chunks from {doc[\"source\"]}')"
```

## Verification (this run)

- `python -m pytest -q` — see test output in the Day 1 report
- Ingestion of `data/sample.md` — chunk count and first-chunk preview
  reported in the Day 1 report

## Not in scope today

No vector database, no embeddings, no LLM chat, no MCP server, no web UI.
Those arrive on Days 3–8.
