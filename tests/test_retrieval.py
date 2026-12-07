"""Tests for Day 4 — retrieval: scoring, hybrid ranking, filtering.

Uses the same in-memory ChromaDB setup as Day 3's tests, so tests
never touch data/chroma_db/. The embedding model is loaded once and
reused; no API key or LLM call.
"""

import uuid

import pytest

from src.retrieval import Retriever, distance_to_score, keyword_overlap, main, search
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
        "text": "Chunking splits a long document into smaller overlapping pieces. Deduplication removes identical chunks.",
        "source": "sample-2.md",
        "chunk_id": "sample-2.md::chunk-0",
        "start_char": 0,
        "end_char": 65,
    },
]


def _store():
    store = VectorStore(persist_dir=None, collection_name=f"test-docs-{uuid.uuid4().hex[:8]}")
    store.add_chunks(CHUNKS)
    return store


def test_distance_to_score_converts_and_clamps():
    assert distance_to_score(0.0) == pytest.approx(1.0)
    assert distance_to_score(2.0) == pytest.approx(0.0)
    assert distance_to_score(1.0) == pytest.approx(0.5)
    assert distance_to_score(10.0) == pytest.approx(0.0)  # clamped, never negative
    assert distance_to_score(-1.0) == pytest.approx(1.0)  # clamped, never above 1


def test_keyword_overlap_counts_meaningful_words():
    assert keyword_overlap("chunking deduplication", CHUNKS[2]["text"]) == pytest.approx(1.0)
    assert keyword_overlap("chunking missingword", CHUNKS[2]["text"]) == pytest.approx(0.5)
    assert keyword_overlap("what is chunking", CHUNKS[2]["text"]) == pytest.approx(1.0)  # stopwords ignored
    assert keyword_overlap("nothing matches here", CHUNKS[2]["text"]) == pytest.approx(0.0)


def test_search_returns_rag_passage_first():
    results = search(_store(), "What is Retrieval-Augmented Generation?", top_k=2)
    assert len(results) == 2
    assert results[0]["chunk_id"] == "sample.md::chunk-0"
    assert "Retrieval-Augmented Generation" in results[0]["text"]
    # Best first, and every result carries all three scores in [0, 1].
    assert results[0]["hybrid_score"] >= results[1]["hybrid_score"]
    for r in results:
        assert 0.0 <= r["score"] <= 1.0
        assert 0.0 <= r["keyword_score"] <= 1.0
        assert 0.0 <= r["hybrid_score"] <= 1.0


def test_search_source_filter_keeps_only_that_file():
    results = search(_store(), "chunking", top_k=5, source="sample-2.md")
    assert results
    assert all(r["source"] == "sample-2.md" for r in results)
    assert results[0]["chunk_id"] == "sample-2.md::chunk-0"


def test_search_source_filter_with_no_match_returns_empty():
    assert search(_store(), "chunking", source="no-such-file.md") == []


def test_search_min_score_filters_weak_results():
    # A very high bar keeps nothing; a zero bar keeps the top result.
    assert search(_store(), "What is Retrieval-Augmented Generation?", min_score=0.99) == []
    assert search(_store(), "What is Retrieval-Augmented Generation?", min_score=0.0)


def test_search_top_k_is_respected():
    assert len(search(_store(), "documents tools", top_k=1)) == 1
    assert len(search(_store(), "documents tools", top_k=3)) == 3


def test_search_empty_query_and_bad_top_k_raise():
    store = _store()
    with pytest.raises(ValueError):
        search(store, "   ")
    with pytest.raises(ValueError):
        search(store, "hello", top_k=0)


def test_search_empty_store_returns_empty():
    empty = VectorStore(persist_dir=None, collection_name=f"test-empty-{uuid.uuid4().hex[:8]}")
    assert search(empty, "anything") == []


def test_keyword_weight_zero_is_pure_embedding_ranking():
    store = _store()
    results = search(store, "What is MCP?", top_k=1, keyword_weight=0.0)
    assert results[0]["chunk_id"] == "sample.md::chunk-1"
    # "MCP" never appears literally in the chunk, so the keyword score
    # is 0 — but with weight 0 the hybrid score equals the embedding
    # score exactly, i.e. ranking used embeddings only.
    assert results[0]["keyword_score"] == pytest.approx(0.0)
    assert results[0]["hybrid_score"] == pytest.approx(results[0]["score"])


def test_retriever_class_wraps_a_store(tmp_path):
    retriever = Retriever(_store())
    assert retriever.count() == 3
    results = retriever.search("What is MCP?", top_k=1)
    assert results[0]["chunk_id"] == "sample.md::chunk-1"


def test_cli_queries_existing_index(tmp_path, capsys):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.md").write_text(
        "Retrieval-Augmented Generation grounds a language model.", encoding="utf-8"
    )
    persist = tmp_path / "chroma"
    index_folder(folder, persist_dir=persist, collection_name="cli-docs")
    assert main(["What is Retrieval-Augmented Generation?", "--persist-dir", str(persist),
                 "--collection", "cli-docs", "--top-k", "1"]) == 0
    out = capsys.readouterr().out
    assert "Retrieval-Augmented Generation" in out
    assert "a.md::chunk-0" in out


def test_cli_empty_index_reports_and_returns_2(tmp_path, capsys):
    assert main(["anything", "--persist-dir", str(tmp_path / "empty-chroma")]) == 2
    assert "Build it first" in capsys.readouterr().out
