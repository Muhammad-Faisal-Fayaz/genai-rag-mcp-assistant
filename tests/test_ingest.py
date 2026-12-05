"""Tests for src.ingest — no API key or LLM call needed."""

from pathlib import Path

import pytest

from src.ingest import clean_text, load_document

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample.md"


def test_load_sample_markdown():
    doc = load_document(SAMPLE)
    assert doc["source"] == "sample.md"
    assert doc["type"] == "md"
    assert "Retrieval-Augmented Generation" in doc["text"]
    assert len(doc["text"]) > 200


def test_load_txt(tmp_path):
    path = tmp_path / "note.txt"
    path.write_text("  hello   world  \n\nsecond line  ", encoding="utf-8")
    doc = load_document(path)
    assert doc["type"] == "txt"
    assert doc["text"] == "hello world\n\nsecond line"


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_document("does-not-exist.md")


def test_unsupported_extension_raises(tmp_path):
    path = tmp_path / "photo.png"
    path.write_bytes(b"\x89PNG")
    with pytest.raises(ValueError):
        load_document(path)


def test_clean_text_collapses_whitespace():
    assert clean_text("a   b\t\tc") == "a b c"
    assert clean_text("  padded  ") == "padded"
    assert clean_text("") == ""
