"""Retrieval: search the vector store and rank the best chunks.

Day 4 builds on Day 3's ``VectorStore``. It adds what a RAG chat
actually needs before generation (Days 5-6):

* a 0-1 **score** (higher is better) derived from ChromaDB's distance,
* a **keyword score** from word overlap with the query, blended with
  the embedding score into a **hybrid score** — so a chunk that uses
  the query's exact words gets a boost even if the embedding alone
  ranks it second,
* filtering by **source** file and by a minimum hybrid score,
* a CLI that queries the already-built index without re-indexing it.

Usage:
    python -m src.retrieval "What is Retrieval-Augmented Generation?"
    python -m src.retrieval "chunking" --source sample-2.md --top-k 3
    python -m src.retrieval "MCP" --min-score 0.5 --no-keyword

Build the index first with ``python -m src.vector_store data/``.
No LLM call.
"""

from __future__ import annotations

import argparse
import re

from src.config import (
    CHROMA_DB_DIR,
    COLLECTION_NAME,
    DEFAULT_TOP_K,
    KEYWORD_WEIGHT,
)
from src.vector_store import VectorStore

# Words too common to count as keyword evidence. Kept small on purpose:
# retrieval over short chunks should not need a full stopword list.
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "how", "why",
    "when", "where", "who", "which", "that", "this", "it", "its", "in",
    "on", "of", "to", "for", "and", "or", "with", "by", "from", "as",
    "do", "does", "did", "can", "could", "should", "would", "i", "you",
    "me", "my", "we", "our", "your", "about", "tell", "give", "show",
}


def distance_to_score(distance: float) -> float:
    """Convert a ChromaDB L2 distance to a 0-1 similarity score.

    Embeddings are L2-normalised (Day 3), so squared L2 distance runs
    0 (identical) to 4 (opposite) and cosine similarity is ``1 - d/2``.
    The result is clamped to [0, 1]; higher is more similar.
    """
    return max(0.0, min(1.0, 1.0 - float(distance) / 2.0))


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower())) - STOPWORDS


def keyword_overlap(query: str, text: str) -> float:
    """Fraction of the query's meaningful words that appear in ``text``.

    1.0 means every meaningful query word is present, 0.0 means none
    is. A query made only of stopwords scores 0.0.
    """
    query_words = _tokens(query)
    if not query_words:
        return 0.0
    return len(query_words & _tokens(text)) / len(query_words)


def search(
    store: VectorStore,
    query: str,
    top_k: int = DEFAULT_TOP_K,
    source: str | None = None,
    min_score: float = 0.0,
    keyword_weight: float = KEYWORD_WEIGHT,
) -> list[dict]:
    """Search the store and return the best chunks, best first.

    Each result is a ``VectorStore.query`` result plus ``score``
    (embedding similarity, 0-1), ``keyword_score`` (word overlap,
    0-1) and ``hybrid_score`` (the blend actually ranked on, 0-1).

    ``source`` keeps only chunks from that file (e.g. ``"sample.md"``).
    ``min_score`` drops results whose hybrid score is below it.
    ``keyword_weight`` (0-1) is how much the keyword score counts;
    0 means pure embedding ranking. Raises ``ValueError`` for an
    empty query or a non-positive ``top_k``.
    """
    if not query or not query.strip():
        raise ValueError("query must not be empty")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if not 0.0 <= keyword_weight <= 1.0:
        raise ValueError("keyword_weight must be between 0 and 1")
    if store.count() == 0:
        return []

    # Fetch extra candidates: source / score filtering happens after
    # ranking, so asking for exactly top_k could throw away a chunk
    # that survives the filter while a discarded one does not.
    fetch_n = min(store.count(), max(top_k * 5, 50))
    candidates = store.query(query, top_k=fetch_n)

    results = []
    for cand in candidates:
        if source is not None and cand["source"] != source:
            continue
        score = distance_to_score(cand["distance"])
        kw = keyword_overlap(query, cand["text"])
        hybrid = (1.0 - keyword_weight) * score + keyword_weight * kw
        if hybrid < min_score:
            continue
        results.append({**cand, "score": score, "keyword_score": kw, "hybrid_score": hybrid})

    results.sort(key=lambda r: r["hybrid_score"], reverse=True)
    return results[:top_k]


class Retriever:
    """A ``VectorStore`` plus the Day 4 ranking on top of it."""

    def __init__(self, store: VectorStore):
        self.store = store

    @classmethod
    def open(cls, persist_dir=CHROMA_DB_DIR, collection_name: str = COLLECTION_NAME):
        """Open the persisted index (built by ``src.vector_store``)."""
        return cls(VectorStore(persist_dir=persist_dir, collection_name=collection_name))

    def search(self, query: str, **kwargs) -> list[dict]:
        """Search this retriever's store; see :func:`search`."""
        return search(self.store, query, **kwargs)

    def count(self) -> int:
        """Number of chunks in the index."""
        return self.store.count()


def main(argv: list[str] | None = None) -> int:
    """CLI: ``python -m src.retrieval "question" [--top-k N]``.

    Queries the existing index; it does not rebuild it. Returns 0 on
    success, 2 when the index is empty (run ``src.vector_store`` first).
    """
    parser = argparse.ArgumentParser(
        prog="python -m src.retrieval",
        description="Search the indexed documents and show the best chunks.",
    )
    parser.add_argument("query", help="Question or keywords to search for")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Results to show (default: 5)")
    parser.add_argument("--source", default=None, help="Only return chunks from this file")
    parser.add_argument("--min-score", type=float, default=0.0, help="Drop results below this hybrid score (0-1)")
    parser.add_argument("--no-keyword", action="store_true", help="Rank by embedding similarity only")
    parser.add_argument("--persist-dir", default=str(CHROMA_DB_DIR), help="Where the ChromaDB collection lives")
    parser.add_argument("--collection", default=COLLECTION_NAME, help="Collection name")
    args = parser.parse_args(argv)

    retriever = Retriever.open(persist_dir=args.persist_dir, collection_name=args.collection)
    if retriever.count() == 0:
        print("The index is empty. Build it first with: python -m src.vector_store data/")
        return 2

    weight = 0.0 if args.no_keyword else KEYWORD_WEIGHT
    results = retriever.search(
        args.query, top_k=args.top_k, source=args.source, min_score=args.min_score, keyword_weight=weight
    )
    if not results:
        print("No matching chunks found.")
        return 0
    for i, r in enumerate(results, 1):
        print(f"{i}. [{r['hybrid_score']:.3f}] {r['chunk_id']} (score {r['score']:.3f})")
        print(f"   {r['text'][:200]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
