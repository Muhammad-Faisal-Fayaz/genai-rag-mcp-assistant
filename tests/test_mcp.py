"""Tests for Day 7 — MCP server (search, ingest, list-documents).

The tool handlers are tested directly against an in-memory ChromaDB
store, like the Day 5-6 API tests, so no test touches
``data/chroma_db/``. A final round-trip test runs the real MCP
protocol (initialize, tools/list, tools/call) over in-memory
streams against the same in-memory store — no live server process,
no on-disk index.
"""

import json
import uuid

import anyio
import pytest
from mcp.client.session import ClientSession
from mcp.shared.memory import create_client_server_memory_streams

from src.config import MIN_ANSWER_SCORE
from src.mcp_server import RAGTools, get_tools, server, set_tools
from src.retrieval import Retriever
from src.vector_store import VectorStore

CHUNKS = [
    {
        "text": "Retrieval-Augmented Generation grounds a language model in your own documents.",
        "source": "sample.md",
        "chunk_id": "sample.md::chunk-0",
        "start_char": 0,
        "end_char": 80,
    },
    {
        "text": "The Model Context Protocol connects AI assistants to external tools and data sources.",
        "source": "sample.md",
        "chunk_id": "sample.md::chunk-1",
        "start_char": 80,
        "end_char": 170,
    },
    {
        "text": "Chunking splits a long document into smaller overlapping pieces. Deduplication removes identical chunks.",
        "source": "sample-2.md",
        "chunk_id": "sample-2.md::chunk-0",
        "start_char": 0,
        "end_char": 65,
    },
]


@pytest.fixture()
def tools(tmp_path):
    """In-memory tools over 3 chunks, with 2 documents on disk."""
    (tmp_path / "sample.md").write_text(
        "# Sample\n\nRetrieval-Augmented Generation grounds a language model.\n"
    )
    (tmp_path / "sample-2.md").write_text("Chunking splits a long document.\n")
    (tmp_path / "notes.txt").write_text("A plain text note about chunking.\n")
    store = VectorStore(persist_dir=None, collection_name=f"test-mcp-{uuid.uuid4().hex[:8]}")
    store.add_chunks(CHUNKS)
    return RAGTools(Retriever(store), store, tmp_path)


# --- search -----------------------------------------------------------


def test_search_returns_top_chunk_with_scores(tools):
    result = tools.search("What is Retrieval-Augmented Generation?")
    assert result["query"] == "What is Retrieval-Augmented Generation?"
    assert result["count"] >= 1
    top = result["results"][0]
    assert top["chunk_id"] == "sample.md::chunk-0"
    assert top["source"] == "sample.md"
    assert "Retrieval-Augmented Generation" in top["text"]
    assert 0.0 <= top["score"] <= 1.0
    assert 0.0 <= top["hybrid_score"] <= 1.0
    assert 0.0 <= top["keyword_score"] <= 1.0
    assert result["results"] == sorted(
        result["results"], key=lambda r: r["hybrid_score"], reverse=True
    )


def test_search_respects_source_filter(tools):
    result = tools.search("chunking deduplication", source="sample-2.md")
    assert result["count"] >= 1
    assert all(r["source"] == "sample-2.md" for r in result["results"])
    assert result["results"][0]["chunk_id"] == "sample-2.md::chunk-0"


def test_search_respects_top_k(tools):
    result = tools.search("documents", top_k=1)
    assert result["count"] == 1
    assert len(result["results"]) == 1


def test_search_min_score_can_empty_results(tools):
    result = tools.search("Retrieval-Augmented Generation", min_score=0.99)
    assert result["count"] == 0
    assert result["results"] == []
    assert "message" in result


def test_search_irrelevant_query_returns_honest_empty_result(tools):
    # Day 6 relevance gate: "capital of France" scores ~0, far below
    # MIN_ANSWER_SCORE — search must return empty, not invent a match.
    assert 0.0 < MIN_ANSWER_SCORE < 0.4
    result = tools.search("What is the capital of France?")
    assert result["count"] == 0
    assert result["results"] == []
    assert result["min_score_applied"] == MIN_ANSWER_SCORE
    assert "No relevant chunks" in result["message"]


def test_search_rejects_empty_query(tools):
    with pytest.raises(ValueError):
        tools.search("   ")


def test_search_rejects_bad_top_k(tools):
    with pytest.raises(ValueError):
        tools.search("x", top_k=0)


def test_search_rejects_bad_min_score(tools):
    with pytest.raises(ValueError):
        tools.search("x", min_score=1.5)


# --- ingest -----------------------------------------------------------


def test_ingest_file_path(tools, tmp_path):
    new_doc = tmp_path / "new.md"
    new_doc.write_text(
        "Embeddings turn text into vectors that capture meaning.\n"
    )
    result = tools.ingest(path=str(new_doc))
    assert result["source"] == "new.md"
    assert result["type"] == "md"
    assert result["chunks_indexed"] == 1
    assert result["total_in_collection"] == 4
    # The new chunk is searchable right away.
    found = tools.search("Embeddings turn text into vectors")
    assert found["results"][0]["chunk_id"] == "new.md::chunk-0"


def test_ingest_file_path_reports_metadata(tools, tmp_path):
    doc = tmp_path / "note.txt"
    doc.write_text("hello world\n")
    result = tools.ingest(path=str(doc))
    assert result["size_bytes"] == len("hello world\n")
    assert result["page_count"] is None  # text files have no pages


def test_ingest_inline_text(tools):
    result = tools.ingest(text="MCP servers expose tools over stdio.", source="inline.md")
    assert result["source"] == "inline.md"
    assert result["chunks_indexed"] == 1
    assert result["total_in_collection"] == 4
    found = tools.search("MCP servers expose tools")
    assert found["results"][0]["chunk_id"] == "inline.md::chunk-0"


def test_ingest_rejects_both_path_and_text(tools):
    with pytest.raises(ValueError):
        tools.ingest(path="a.md", text="hello", source="a.md")


def test_ingest_rejects_neither_path_nor_text(tools):
    with pytest.raises(ValueError):
        tools.ingest()


def test_ingest_rejects_missing_file(tools):
    with pytest.raises(FileNotFoundError):
        tools.ingest(path="/no/such/file.md")


def test_ingest_rejects_unsupported_extension(tools, tmp_path):
    bad = tmp_path / "data.json"
    bad.write_text("{}")
    with pytest.raises(ValueError):
        tools.ingest(path=str(bad))


def test_ingest_rejects_empty_text(tools):
    with pytest.raises(ValueError):
        tools.ingest(text="   ", source="empty.md")


def test_ingest_rejects_text_without_source(tools):
    with pytest.raises(ValueError):
        tools.ingest(text="some text")


def test_ingest_rejects_source_with_path(tools, tmp_path):
    doc = tmp_path / "a.md"
    doc.write_text("text\n")
    with pytest.raises(ValueError):
        tools.ingest(path=str(doc), source="other.md")


# --- list-documents ---------------------------------------------------


def test_list_documents_reports_metadata(tools):
    result = tools.list_documents()
    assert result["count"] == 3
    assert result["chunks_indexed"] == 3
    by_source = {d["source"]: d for d in result["documents"]}
    assert by_source["sample.md"]["type"] == "md"
    assert by_source["notes.txt"]["type"] == "txt"
    assert by_source["notes.txt"]["page_count"] is None
    assert all(d["size_bytes"] > 0 for d in result["documents"])
    assert all(d["char_count"] > 0 for d in result["documents"])
    # Sorted by file name, like load_folder.
    assert [d["source"] for d in result["documents"]] == sorted(by_source)


def test_list_documents_empty_folder(tmp_path):
    store = VectorStore(persist_dir=None, collection_name=f"test-mcp-{uuid.uuid4().hex[:8]}")
    empty = RAGTools(Retriever(store), store, tmp_path)
    result = empty.list_documents()
    assert result["count"] == 0
    assert result["documents"] == []


# --- MCP protocol round-trip (in-memory streams) ----------------------


async def _with_client(tools, use_session):
    """Run ``use_session(session)`` against the MCP server over
    in-memory streams, with ``tools`` injected as the handler.

    The server runs as a task-group child; the client session closes
    first (which closes the streams and ends the server task), and
    the scope is cancelled only afterwards as a safety net.
    """
    set_tools(tools)
    try:
        async with create_client_server_memory_streams() as (
            client_streams,
            server_streams,
        ):
            init_options = server._lowlevel_server.create_initialization_options()

            async def run_server():
                await server._lowlevel_server.run(
                    server_streams[0], server_streams[1], init_options
                )

            async with anyio.create_task_group() as tg:
                tg.start_soon(run_server)
                async with ClientSession(
                    client_streams[0], client_streams[1]
                ) as session:
                    await session.initialize()
                    result = await use_session(session)
                tg.cancel_scope.cancel()
            return result
    finally:
        set_tools(None)


def test_mcp_round_trip_lists_tools_and_calls_search(tools):
    async def use_session(session):
        listed = await session.list_tools()
        called = await session.call_tool(
            "search", {"query": "What is Retrieval-Augmented Generation?"}
        )
        return [t.name for t in listed.tools], called

    names, called = anyio.run(_with_client, tools, use_session)
    assert names == ["search", "ingest", "list-documents"]
    assert not called.is_error
    payload = json.loads(called.content[0].text)
    assert payload["count"] >= 1
    assert payload["results"][0]["chunk_id"] == "sample.md::chunk-0"


def test_mcp_round_trip_call_list_documents(tools):
    async def use_session(session):
        return await session.call_tool("list-documents", {})

    called = anyio.run(_with_client, tools, use_session)
    assert not called.is_error
    payload = json.loads(called.content[0].text)
    assert payload["count"] == 3
    assert payload["documents"][0]["source"] == "notes.txt"


def test_get_tools_is_lazy_and_settable(tools):
    set_tools(tools)
    try:
        assert get_tools() is tools
    finally:
        set_tools(None)
