"""Document ingestion: load PDF, text, and Markdown files as clean text.

Day 1 scope only — no embeddings, no vector store, no LLM calls.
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


def _load_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages)


def _load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load_document(path: str | Path) -> dict:
    """Load one document and return ``{"source", "text", "type"}``.

    ``source`` is the file name, ``type`` is the lower-case extension
    without the dot (``"pdf"``, ``"txt"``, ``"md"``).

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
        raw = _load_pdf(path)
    else:
        raw = _load_text(path)
    return {"source": path.name, "text": clean_text(raw), "type": ext.lstrip(".")}
