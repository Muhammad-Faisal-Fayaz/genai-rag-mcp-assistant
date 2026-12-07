"""Tests for src.chunk — no API key or LLM call needed."""

import pytest

from src.chunk import chunk_text


def test_short_text_is_one_chunk():
    chunks = chunk_text("hello world", "doc.md")
    assert len(chunks) == 1
    assert chunks[0]["text"] == "hello world"
    assert chunks[0]["source"] == "doc.md"
    assert chunks[0]["chunk_id"] == "doc.md::chunk-0"
    assert chunks[0]["start_char"] == 0
    assert chunks[0]["end_char"] == 11


def test_long_text_splits_with_overlap():
    text = "a" * 1200
    chunks = chunk_text(text, "doc.md", chunk_size=500, overlap=50)
    assert len(chunks) == 3
    # Overlap: each chunk after the first starts 50 chars before the
    # previous chunk ended.
    assert chunks[1]["start_char"] == 450
    assert chunks[2]["start_char"] == 900
    # Chunks cover the whole document.
    assert chunks[-1]["end_char"] == 1200
    # Chunk ids are unique.
    assert len({c["chunk_id"] for c in chunks}) == 3


def test_empty_text_returns_no_chunks():
    assert chunk_text("", "doc.md") == []
    assert chunk_text("   \n  ", "doc.md") == []


def test_invalid_arguments_raise():
    with pytest.raises(ValueError):
        chunk_text("abc", "doc.md", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("abc", "doc.md", chunk_size=100, overlap=100)
    with pytest.raises(ValueError):
        chunk_text("abc", "doc.md", chunk_size=100, overlap=-1)


def test_chunk_text_round_trip_offsets():
    text = "The quick brown fox jumps over the lazy dog. " * 20
    chunks = chunk_text(text.strip(), "doc.md", chunk_size=100, overlap=10)
    for chunk in chunks:
        assert text[chunk["start_char"]:chunk["end_char"]] == chunk["text"]


def test_deduplicate_chunks_removes_identical_text():
    from src.chunk import deduplicate_chunks

    chunks = chunk_text("hello world", "a.md") + chunk_text(
        "hello world", "b.md"
    ) + chunk_text("something else", "b.md")
    unique = deduplicate_chunks(chunks)
    assert len(unique) == 2
    assert unique[0]["source"] == "a.md"  # first occurrence wins
    assert unique[1]["text"] == "something else"


def test_deduplicate_chunks_keeps_order_and_empty():
    from src.chunk import deduplicate_chunks

    assert deduplicate_chunks([]) == []
    chunks = chunk_text("one two three", "a.md")
    assert deduplicate_chunks(chunks) == chunks
