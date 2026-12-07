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


def test_load_document_metadata(tmp_path):
    from src.ingest import load_document

    path = tmp_path / "note.txt"
    path.write_text("hello world", encoding="utf-8")
    doc = load_document(path)
    assert doc["type"] == "txt"
    assert doc["size_bytes"] == path.stat().st_size == 11
    assert doc["page_count"] is None
    assert doc["char_count"] == 11


def test_load_folder_loads_all_supported_and_skips_others(tmp_path):
    from src.ingest import load_folder

    (tmp_path / "a.md").write_text("# A\n\nhello", encoding="utf-8")
    (tmp_path / "b.txt").write_text("world", encoding="utf-8")
    (tmp_path / "photo.png").write_bytes(b"\x89PNG")
    docs = load_folder(tmp_path)
    assert [d["source"] for d in docs] == ["a.md", "b.txt"]


def test_load_folder_missing_and_not_a_folder(tmp_path):
    from src.ingest import load_folder

    with pytest.raises(FileNotFoundError):
        load_folder(tmp_path / "nope")
    file_path = tmp_path / "a.md"
    file_path.write_text("hello", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        load_folder(file_path)


def test_cli_loads_folder_and_reports_counts(tmp_path, capsys):
    from src.ingest import main

    (tmp_path / "a.md").write_text("hello world", encoding="utf-8")
    (tmp_path / "b.md").write_text("hello world", encoding="utf-8")
    assert main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "2 document(s)" in out
    assert "1 unique chunks" in out
    assert "1 duplicate(s) removed" in out
