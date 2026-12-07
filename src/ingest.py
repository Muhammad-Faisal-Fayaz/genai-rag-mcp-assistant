"""Document ingestion: load PDF, text, and Markdown files as clean text.

Day 2 adds: per-file metadata (size, type, page count), batch loading of
a whole folder, and a small CLI (``python -m src.ingest data/``).
No embeddings, no vector store, no LLM calls.
"""

from pathlib import Path

from src.config import SUPPORTED_EXTENSIONS


def clean_text(text: str) -> str:
    """Normalise whitespace: collapse runs of whitespace to single spaces.

    Keeps paragraph breaks (blank lines) so chunk boundaries stay readable.
    """
    lines = [line.strip() for line in text.splitlines()]
    cleaned_lines = []
    for line in lines:
        if line:
            cleaned_lines.append(" ".join(line.split()))
        elif cleaned_lines and cleaned_lines[-1] != "":
            cleaned_lines.append("")
    return "\n".join(cleaned_lines).strip()


def _load_pdf(path: Path) -> tuple[str, int]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages), len(reader.pages)


def _load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load_document(path: str | Path) -> dict:
    """Load one document and return its text plus metadata.

    Returns ``{"source", "text", "type", "size_bytes", "page_count",
    "char_count"}``. ``source`` is the file name, ``type`` is the
    lower-case extension without the dot (``"pdf"``, ``"txt"``, ``"md"``).
    ``page_count`` is the number of PDF pages, or ``None`` for text files.

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if the extension is not supported.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {ext!r}. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    if ext == ".pdf":
        raw, page_count = _load_pdf(path)
    else:
        raw, page_count = _load_text(path), None
    text = clean_text(raw)
    return {
        "source": path.name,
        "text": text,
        "type": ext.lstrip("."),
        "size_bytes": path.stat().st_size,
        "page_count": page_count,
        "char_count": len(text),
    }


def load_folder(path: str | Path, recursive: bool = False) -> list[dict]:
    """Load every supported document in a folder, sorted by file name.

    Unsupported files are skipped, not errors — a folder may hold images
    or other files next to the documents. Raises FileNotFoundError if
    the folder does not exist, and NotADirectoryError if it is a file.
    """
    folder = Path(path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a folder: {folder}")
    pattern = "**/*" if recursive else "*"
    docs = []
    for file_path in sorted(folder.glob(pattern)):
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            docs.append(load_document(file_path))
    return docs


def main(argv: list[str] | None = None) -> int:
    """CLI: ``python -m src.ingest data/`` — load a folder, chunk it,
    deduplicate, and print a short summary. Returns 0 on success.
    """
    import argparse

    from src.chunk import chunk_text, deduplicate_chunks

    parser = argparse.ArgumentParser(
        prog="python -m src.ingest",
        description="Load a folder of documents, chunk them, and report counts.",
    )
    parser.add_argument("folder", help="Folder of .pdf / .txt / .md files")
    parser.add_argument(
        "--recursive", "-r", action="store_true", help="Also load subfolders"
    )
    args = parser.parse_args(argv)

    docs = load_folder(args.folder, recursive=args.recursive)
    total_chunks = 0
    all_chunks: list[dict] = []
    for doc in docs:
        chunks = chunk_text(doc["text"], doc["source"])
        all_chunks.extend(chunks)
        total_chunks += len(chunks)
        pages = f", {doc['page_count']} pages" if doc["page_count"] is not None else ""
        print(
            f"{doc['source']}: {doc['type']}, {doc['size_bytes']} bytes"
            f"{pages}, {doc['char_count']} chars, {len(chunks)} chunks"
        )
    unique = deduplicate_chunks(all_chunks)
    print(
        f"\n{len(docs)} document(s), {total_chunks} chunks, "
        f"{len(unique)} unique chunks "
        f"({total_chunks - len(unique)} duplicate(s) removed)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
