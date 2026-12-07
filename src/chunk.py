"""Text chunking: split a document into overlapping chunks with metadata.

Each chunk carries the text, its source file, a stable chunk id, and the
character offsets of the chunk within the cleaned document text, so a later
RAG answer can cite exactly where a passage came from.
"""

from src.config import CHUNK_OVERLAP, CHUNK_SIZE


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """Split ``text`` into overlapping chunks.

    Returns a list of dicts with keys: ``text``, ``source``, ``chunk_id``,
    ``start_char``, ``end_char``. Empty / whitespace-only input returns [].
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    index = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(
            {
                "text": text[start:end],
                "source": source,
                "chunk_id": f"{source}::chunk-{index}",
                "start_char": start,
                "end_char": end,
            }
        )
        index += 1
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def deduplicate_chunks(chunks: list[dict]) -> list[dict]:
    """Remove chunks with identical text, keeping the first occurrence.

    Two chunks count as duplicates when their text matches after
    normalising whitespace, even if they came from different files —
    the same paragraph pasted into two documents should only be indexed
    once. Order is preserved, and the first chunk's metadata wins.
    """
    seen: set[str] = set()
    unique: list[dict] = []
    for chunk in chunks:
        key = " ".join(chunk["text"].split())
        if key not in seen:
            seen.add(key)
            unique.append(chunk)
    return unique
