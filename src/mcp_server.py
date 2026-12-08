"""MCP server: expose the RAG assistant as Model Context Protocol tools.

Day 7 turns Days 1-6 into a server that any MCP client (Claude
Desktop, Cursor, ...) can call — no HTTP API in between. It uses the
official ``mcp`` Python SDK (v2.x, ``MCPServer``) over stdio, the
transport MCP clients expect for a local server.

Tools (all reuse the existing Days 1-6 code, nothing reimplemented):

* ``search`` — Day 4 retrieval (``src.retrieval.Retriever``) over the
  persisted index; returns the best chunks with text, source,
  chunk_id and 0-1 scores.
* ``ingest`` — load a document file (``src.ingest``), chunk it
  (``src.chunk``) and index it (``src.vector_store``); accepts
  either a file path or inline text plus a source name.
* ``list-documents`` — list the documents in ``data/`` with the
  per-file metadata from ``src.ingest.load_folder``.

Honesty rules (carried over from Day 6): ``search`` never invents
results — when nothing relevant is found it returns an empty result
list with a message, and the Day 6 relevance gate
(``MIN_ANSWER_SCORE`` in ``src.config``) applies, so a weak best
match is dropped even when the caller passed ``min_score=0``.

Usage:
    python -m src.mcp_server

Configure a client with ``mcp_config.example.json`` at the project
root (adjust the paths to your checkout). Build the index first
with ``python -m src.vector_store data/``.

An MCP server must keep stdout clean — it is the JSON-RPC channel —
so this module prints nothing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from src.chunk import chunk_text
from src.config import (
    CHROMA_DB_DIR,
    COLLECTION_NAME,
    DATA_DIR,
    DEFAULT_TOP_K,
    MIN_ANSWER_SCORE,
)
from src.ingest import load_document, load_folder
from src.retrieval import Retriever
from src.vector_store import VectorStore

SERVER_NAME = "genai-rag-mcp-assistant"
SERVER_INSTRUCTIONS = (
    "Search, ingest, and list the user's documents. "
    "Use 'search' to answer questions from the documents, "
    "'ingest' to add a new document to the index, and "
    "'list-documents' to see what is indexed."
)

NO_RESULTS_MESSAGE = (
    "No relevant chunks found in the indexed documents. "
    "Try rephrasing the query, or ingest a document that covers it."
)


class RAGTools:
    """The three MCP tools as plain methods over a retriever/store.

    Kept separate from the MCP wiring so tests can call the handlers
    directly against an in-memory store, without a live server or
    the on-disk index.
    """

    def __init__(
        self,
        retriever: Retriever,
        store: VectorStore,
        data_dir: str | Path = DATA_DIR,
    ):
        self.retriever = retriever
        self.store = store
        self.data_dir = Path(data_dir)

    @classmethod
    def create_default(cls) -> "RAGTools":
        """Open the persisted index (``data/chroma_db/``)."""
        retriever = Retriever.open(persist_dir=CHROMA_DB_DIR, collection_name=COLLECTION_NAME)
        return cls(retriever, retriever.store, DATA_DIR)

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        source: str | None = None,
        min_score: float = 0.0,
    ) -> dict:
        """Search the indexed documents; see the ``search`` tool.

        The relevance gate is a floor: ``min_score`` can only raise
        the bar, never lower it below ``MIN_ANSWER_SCORE``.
        """
        if not query or not query.strip():
            raise ValueError("query must not be empty")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be between 0 and 1")

        effective_min = max(min_score, MIN_ANSWER_SCORE)
        results = self.retriever.search(
            query, top_k=top_k, source=source, min_score=effective_min
        )
        out = {
            "query": query,
            "results": [
                {
                    "text": r["text"],
                    "source": r["source"],
                    "chunk_id": r["chunk_id"],
                    "score": round(r["score"], 3),
                    "keyword_score": round(r["keyword_score"], 3),
                    "hybrid_score": round(r["hybrid_score"], 3),
                }
                for r in results
            ],
            "count": len(results),
            "min_score_applied": effective_min,
        }
        if not results:
            out["message"] = NO_RESULTS_MESSAGE
        return out

    def ingest(
        self,
        path: str | None = None,
        text: str | None = None,
        source: str | None = None,
    ) -> dict:
        """Index one document, from a file path or from inline text."""
        if (path is None) == (text is None):
            raise ValueError("ingest needs exactly one of 'path' or 'text'")
        if path is not None:
            if source is not None:
                raise ValueError("'source' is only used with 'text', not with 'path'")
            doc = load_document(path)
            chunks = chunk_text(doc["text"], doc["source"])
            indexed = self.store.add_chunks(chunks)
            return {
                "source": doc["source"],
                "type": doc["type"],
                "size_bytes": doc["size_bytes"],
                "page_count": doc["page_count"],
                "chunks_indexed": indexed,
                "total_in_collection": self.store.count(),
            }
        # Inline text: the caller names the document.
        if not source or not source.strip():
            raise ValueError("'source' is required when ingesting inline text")
        if not text.strip():
            raise ValueError("text must not be empty")
        chunks = chunk_text(text, source.strip())
        indexed = self.store.add_chunks(chunks)
        return {
            "source": source.strip(),
            "type": "text",
            "size_bytes": len(text.encode("utf-8")),
            "page_count": None,
            "chunks_indexed": indexed,
            "total_in_collection": self.store.count(),
        }

    def list_documents(self) -> dict:
        """List the documents in ``data/`` with their metadata."""
        docs = load_folder(self.data_dir)
        return {
            "data_dir": str(self.data_dir),
            "documents": [
                {
                    "source": d["source"],
                    "type": d["type"],
                    "size_bytes": d["size_bytes"],
                    "page_count": d["page_count"],
                    "char_count": d["char_count"],
                }
                for d in docs
            ],
            "count": len(docs),
            "chunks_indexed": self.store.count(),
        }


# --- MCP wiring -------------------------------------------------------

_tools: RAGTools | None = None


def get_tools() -> RAGTools:
    """The tool handler, opened lazily on first use.

    Lazy so importing this module (e.g. in tests) does not open the
    on-disk index or load the embedding model.
    """
    global _tools
    if _tools is None:
        _tools = RAGTools.create_default()
    return _tools


def set_tools(tools: RAGTools | None) -> None:
    """Replace the handler — tests inject an in-memory one."""
    global _tools
    _tools = tools


server = MCPServer(name=SERVER_NAME, instructions=SERVER_INSTRUCTIONS)


@server.tool()
def search(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    source: str | None = None,
    min_score: float = 0.0,
) -> str:
    """Search the indexed documents and return the best matching chunks.

    Each result has text, source file, chunk_id, and 0-1 scores
    (embedding score, keyword_score, hybrid_score). Returns an empty
    result list — never invented passages — when nothing relevant is
    found; results below the relevance gate (0.30) are dropped.
    """
    return json.dumps(get_tools().search(query, top_k, source, min_score), indent=2)


@server.tool()
def ingest(
    path: str | None = None,
    text: str | None = None,
    source: str | None = None,
) -> str:
    """Add a document to the index.

    Give exactly one of 'path' (a .pdf/.txt/.md file to load) or
    'text' (inline document text — then 'source' names the document,
    e.g. 'notes.md'). Returns the document source and chunk count.
    """
    return json.dumps(get_tools().ingest(path, text, source), indent=2)


@server.tool(name="list-documents")
def list_documents() -> str:
    """List the documents in data/ with size, type, and page count."""
    return json.dumps(get_tools().list_documents(), indent=2)


def main(argv: list[str] | None = None) -> int:
    """Run the MCP server on stdio: ``python -m src.mcp_server``."""
    parser = argparse.ArgumentParser(
        prog="python -m src.mcp_server",
        description="Serve the RAG assistant as an MCP server over stdio.",
    )
    parser.add_argument(
        "--data-dir",
        default=str(DATA_DIR),
        help="Folder of documents for list-documents (default: data/)",
    )
    parser.add_argument(
        "--persist-dir",
        default=str(CHROMA_DB_DIR),
        help="Where the ChromaDB collection lives (default: data/chroma_db/)",
    )
    parser.add_argument(
        "--collection", default=COLLECTION_NAME, help="Collection name"
    )
    args = parser.parse_args(argv)

    retriever = Retriever.open(persist_dir=args.persist_dir, collection_name=args.collection)
    set_tools(RAGTools(retriever, retriever.store, args.data_dir))
    server.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
