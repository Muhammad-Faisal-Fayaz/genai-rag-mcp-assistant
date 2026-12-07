# Day 2 — ingestion polish

## Delivered

- `src/ingest.py` — `load_document` now returns per-file metadata:
  `type`, `size_bytes`, `page_count` (PDF pages, `None` for text files),
  and `char_count`, alongside `source` and `text`.
- `src/ingest.py` — `load_folder(path, recursive=False)` loads every
  supported document in a folder, sorted by file name. Unsupported files
  are skipped, not errors. Raises `FileNotFoundError` for a missing
  folder and `NotADirectoryError` for a file.
- `src/chunk.py` — `deduplicate_chunks(chunks)` removes chunks with
  identical text (after normalising whitespace), keeping the first
  occurrence and preserving order, even across different files.
- `src/ingest.py` — small CLI: `python -m src.ingest data/` loads a
  folder, chunks it, deduplicates, and prints a per-file and total
  summary. `--recursive` / `-r` also loads subfolders.
- `data/sample-2.md` — a second sample document so batch loading has
  more than one file to load.
- Tests: 6 new tests (metadata, folder loading, folder errors, CLI
  counts including a duplicate removed, deduplication across files).

## How to run it

```bash
python -m pytest -q
python -m src.ingest data/
python -m src.ingest data/ --recursive
```

## Verification (this run)

- `python -m pytest -q` — **16 passed** (10 from Day 1, 6 new)
- `python -m src.ingest data/` — 2 documents, 6 chunks, 6 unique
  chunks (0 duplicates removed); sample.md: 4 chunks, sample-2.md:
  2 chunks. A CLI test with two identical files reports 1 unique
  chunk and 1 duplicate removed.

## Not in scope today

No embeddings, no vector store, no LLM chat, no MCP server, no web UI.
Those arrive on Days 3–8.
