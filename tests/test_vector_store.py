"""Tests for Day 3 — embeddings and the ChromaDB vector store.

Uses an in-memory (ephemeral) ChromaDB collection, so tests never touch
data/chroma_db/. The small all-MiniLM-L6-v2 model is loaded once and
reused across tests in this module; the first run downloads it (~90 MB).
No API key or LLM call.
"""

import math
import uuid

import pytest

from src.embeddings import EMBEDDING_DIMENSION, embed_query, embed_texts
from src.vector_store import VectorStore, index_folder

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
        "text": "Chunking splits a long document into smaller overlapping pieces.",
        "source": "sample-2.md",
        "chunk_id": "sample-2.md::chunk-0",
        "start_char": 0,
        "end_char": 65,
    },
]


def _store():
    # Unique name per store: ChromaDB ephemeral clients in one process
    # share collections by name, so reusing a name leaks earlier tests'
    # chunks into later ones.
    return VectorStore(persist_dir=None, collection_name=f"test-docs-{uuid.uuid4().hex[:8]}")


def test_embed_texts_shape_and_dimension():
    vectors = embed_texts(["hello world", "retrieval augmented generation"])
    assert len(vectors) == 2
    for vec in vectors:
        assert len(vec) == EMBEDDING_DIMENSION
        assert all(isinstance(v, float) for v in vec)
        # Normalised: length should be ~1.
        assert math.isclose(math.sqrt(sum(v * v for v in vec)), 1.0, rel_tol=1e-3)


def test_embed_texts_is_deterministic():
    first = embed_texts(["same text twice"])[0]
    second = embed_texts(["same text twice"])[0]
    assert first == pytest.approx(second)


def test_embed_empty_input_returns_empty_without_loading_model():
    assert embed_texts([]) == []


def test_embed_query_rejects_empty():
    with pytest.raises(ValueError):
        embed_query("   ")


def test_add_chunks_and_count():
    store = _store()
    assert store.count() == 0
    assert store.add_chunks(CHUNKS) == 3
    assert store.count() == 3


def test_add_chunks_deduplicates_identical_text():
    store = _store()
    dup = dict(CHUNKS[0], chunk_id="other.md::chunk-9", source="other.md")
    assert store.add_chunks([CHUNKS[0], dup]) == 1
    assert store.count() == 1


def test_query_returns_top_chunk_about_rag():
    store = _store()
    store.add_chunks(CHUNKS)
    results = store.query("What is Retrieval-Augmented Generation?", top_k=2)
    assert len(results) == 2
    assert results[0]["source"] == "sample.md"
    assert "Retrieval-Augmented Generation" in results[0]["text"]
    assert results[0]["chunk_id"] == "sample.md::chunk-0"
    # Distances come back closest-first.
    assert results[0]["distance"] <= results[1]["distance"]


def test_query_returns_source_and_offsets():
    store = _store()
    store.add_chunks(CHUNKS)
    result = store.query("What is MCP?", top_k=1)[0]
    assert result["source"] == "sample.md"
    assert "Model Context Protocol" in result["text"]
    assert result["start_char"] == 80
    assert result["end_char"] == 170


def test_query_empty_collection_returns_empty():
    assert _store().query("anything", top_k=3) == []


def test_index_folder_ephemeral(tmp_path):
    (tmp_path / "a.md").write_text(
        "Retrieval-Augmented Generation grounds a language model.", encoding="utf-8"
    )
    (tmp_path / "b.md").write_text(
        "The Model Context Protocol connects AI assistants to tools.", encoding="utf-8"
    )
    summary = index_folder(tmp_path, persist_dir=None, collection_name="test-index")
    assert summary["documents"] == 2
    assert summary["indexed"] == 2
    assert summary["total_in_collection"] == 2


def test_cli_builds_index_in_tmp_dir(tmp_path, capsys):
    from src.vector_store import main

    (tmp_path / "a.md").write_text("hello world chunking", encoding="utf-8")
    db_dir = tmp_path / "db"
    assert main([str(tmp_path), "--persist-dir", str(db_dir)]) == 0
    out = capsys.readouterr().out
    assert "Indexed 1 chunk(s)" in out
    assert (db_dir).exists()


def test_cli_query_prints_results(tmp_path, capsys):
    from src.vector_store import main

    (tmp_path / "a.md").write_text(
        "Retrieval-Augmented Generation grounds a language model in documents.",
        encoding="utf-8",
    )
    db_dir = tmp_path / "db"
    assert (
        main(
            [str(tmp_path), "--persist-dir", str(db_dir), "--query", "What is RAG?"]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "Query: 'What is RAG?'" in out
    assert "Retrieval-Augmented Generation" in out
