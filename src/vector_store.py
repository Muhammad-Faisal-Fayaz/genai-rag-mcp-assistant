"""Vector store: index document chunks in ChromaDB and query them.

Day 3: embeddings + vector store. Reuses ``src.ingest`` (loading),
``src.chunk`` (chunking + deduplication) and ``src.embeddings``
(local sentence-transformers model). No LLM call.

Usage:
    python -m src.vector_store data/                 # build the index
    python -m src.vector_store data/ --query "What is RAG?"
    python -m src.vector_store data/ --reset         # rebuild from scratch
"""

from __future__ import annotations

from pathlib import Path

from src.chunk import chunk_text, deduplicate_chunks
from src.config import CHROMA_DB_DIR, COLLECTION_NAME, DATA_DIR
from src.embeddings import DEFAULT_MODEL_NAME, embed_query, embed_texts
from src.ingest import load_folder


def get_client(persist_dir: str | Path | None = None):
    """Return a ChromaDB client.

    With a ``persist_dir`` the collection is stored on disk (the
    default, ``data/chroma_db/``); with ``None`` it is an in-memory
    client, which is what the tests use.
    """
    import chromadb

    if persist_dir is None:
        return chromadb.EphemeralClient()
    return chromadb.PersistentClient(path=str(persist_dir))


def get_collection(client, name: str = COLLECTION_NAME):
    """Get or create a collection by name."""
    return client.get_or_create_collection(name=name)


class VectorStore:
    """A ChromaDB collection plus the embedding model that feeds it."""

    def __init__(
        self,
        persist_dir: str | Path | None = CHROMA_DB_DIR,
        collection_name: str = COLLECTION_NAME,
        model_name: str = DEFAULT_MODEL_NAME,
    ):
        self.persist_dir = Path(persist_dir) if persist_dir is not None else None
        self.collection_name = collection_name
        self.model_name = model_name
        self.client = get_client(self.persist_dir)
        self.collection = get_collection(self.client, collection_name)

    def add_chunks(self, chunks: list[dict]) -> int:
        """Embed and upsert chunks. Returns the number indexed.

        Each chunk needs ``text``, ``source`` and ``chunk_id`` (as
        produced by ``src.chunk.chunk_text``); ``start_char`` /
        ``end_char`` are stored as metadata when present. Indexing the
        same ``chunk_id`` twice replaces the old entry, it does not
        duplicate it.
        """
        chunks = deduplicate_chunks(chunks)
        if not chunks:
            return 0
        texts = [c["text"] for c in chunks]
        embeddings = embed_texts(texts, model_name=self.model_name)
        self.collection.upsert(
            ids=[c["chunk_id"] for c in chunks],
            documents=texts,
            embeddings=embeddings,
            metadatas=[
                {
                    "source": c["source"],
                    "chunk_id": c["chunk_id"],
                    "start_char": int(c.get("start_char", 0)),
                    "end_char": int(c.get("end_char", 0)),
                }
                for c in chunks
            ],
        )
        return len(chunks)

    def query(self, query_text: str, top_k: int = 5) -> list[dict]:
        """Return the top-k most similar chunks for a query.

        Each result has ``text``, ``source``, ``chunk_id``,
        ``start_char``, ``end_char`` and ``distance`` (lower is closer).
        An empty collection returns ``[]``.
        """
        if self.count() == 0:
            return []
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        vector = embed_query(query_text, model_name=self.model_name)
        results = self.collection.query(
            query_embeddings=[vector],
            n_results=min(top_k, self.count()),
            include=["documents", "metadatas", "distances"],
        )
        out = []
        for doc, meta, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            out.append(
                {
                    "text": doc,
                    "source": meta["source"],
                    "chunk_id": meta["chunk_id"],
                    "start_char": meta["start_char"],
                    "end_char": meta["end_char"],
                    "distance": float(distance),
                }
            )
        return out

    def count(self) -> int:
        """Number of chunks currently in the collection."""
        return self.collection.count()


def index_folder(
    folder: str | Path = DATA_DIR,
    persist_dir: str | Path | None = CHROMA_DB_DIR,
    collection_name: str = COLLECTION_NAME,
    model_name: str = DEFAULT_MODEL_NAME,
    reset: bool = False,
) -> dict:
    """Load a folder, chunk it, and index it. Returns a summary dict.

    With ``reset=True`` an existing persisted collection is deleted
    first, so a rebuild starts empty instead of adding to old chunks.
    """
    if reset and persist_dir is not None:
        client = get_client(persist_dir)
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass  # collection did not exist yet — nothing to delete

    docs = load_folder(folder)
    all_chunks: list[dict] = []
    per_file: dict[str, int] = {}
    for doc in docs:
        chunks = chunk_text(doc["text"], doc["source"])
        per_file[doc["source"]] = len(chunks)
        all_chunks.extend(chunks)

    store = VectorStore(
        persist_dir=persist_dir,
        collection_name=collection_name,
        model_name=model_name,
    )
    indexed = store.add_chunks(all_chunks)
    return {
        "documents": len(docs),
        "chunks": len(all_chunks),
        "indexed": indexed,
        "duplicates_removed": len(all_chunks) - indexed,
        "per_file": per_file,
        "collection": collection_name,
        "persist_dir": str(persist_dir) if persist_dir is not None else None,
        "total_in_collection": store.count(),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI: ``python -m src.vector_store data/ [--query "..."]``.

    Builds (or rebuilds, with ``--reset``) the index from a folder of
    documents, prints a summary, and optionally runs one sample query
    against the freshly built index. Returns 0 on success.
    """
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m src.vector_store",
        description="Index a folder of documents into ChromaDB and optionally query it.",
    )
    parser.add_argument(
        "folder", nargs="?", default=str(DATA_DIR), help="Folder of documents (default: data/)"
    )
    parser.add_argument(
        "--persist-dir",
        default=str(CHROMA_DB_DIR),
        help="Where to store the ChromaDB collection (default: data/chroma_db/)",
    )
    parser.add_argument(
        "--collection", default=COLLECTION_NAME, help="Collection name"
    )
    parser.add_argument(
        "--reset", action="store_true", help="Delete the existing collection first"
    )
    parser.add_argument("--query", default=None, help="Sample query to run after indexing")
    parser.add_argument("--top-k", type=int, default=3, help="Results for --query (default: 3)")
    args = parser.parse_args(argv)

    summary = index_folder(
        args.folder,
        persist_dir=args.persist_dir,
        collection_name=args.collection,
        reset=args.reset,
    )
    for source, n in summary["per_file"].items():
        print(f"{source}: {n} chunk(s)")
    print(
        f"\nIndexed {summary['indexed']} chunk(s) from "
        f"{summary['documents']} document(s) into collection "
        f"'{summary['collection']}' ({summary['total_in_collection']} total)"
    )
    if summary["duplicates_removed"]:
        print(f"({summary['duplicates_removed']} duplicate chunk(s) removed)")

    if args.query:
        store = VectorStore(
            persist_dir=args.persist_dir, collection_name=args.collection
        )
        results = store.query(args.query, top_k=args.top_k)
        print(f"\nQuery: {args.query!r}")
        if not results:
            print("No results.")
        for i, r in enumerate(results, 1):
            print(
                f"{i}. [{r['source']} | {r['chunk_id']}] "
                f"distance={r['distance']:.4f}\n   {r['text'][:200]}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
