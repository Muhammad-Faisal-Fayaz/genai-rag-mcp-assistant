"""Tests for Day 8 — Web UI (GET /ui) and file upload (POST /upload).

Uses the same in-memory ChromaDB setup as Days 5-7, so tests never
touch data/chroma_db/. Uploads go to a temp dir (passed as
``uploads_dir``), so tests never write into the real data/uploads/
either — the temp dir is removed by pytest after the test.
"""

import uuid

import pytest
from fastapi.testclient import TestClient

from src.api import NO_RESULTS_ANSWER, create_app
from src.llm import ExtractiveProvider
from src.retrieval import Retriever
from src.vector_store import VectorStore

SEED_CHUNKS = [
    {
        "text": "Retrieval-Augmented Generation grounds a language model in your own documents.",
        "source": "sample.md",
        "chunk_id": "sample.md::chunk-0",
        "start_char": 0,
        "end_char": 80,
    },
]

# A made-up topic, so the test can prove an uploaded document — and
# only that document — answers the question. Distinctive words
# ("Zorblex", "protocol") appear several times, so retrieval scores
# it well above the Day 6 relevance gate.
ZORBLEX_MD = """# The Zorblex Protocol

The Zorblex protocol is a made-up data format for exchanging
structured notes between field sensors. Zorblex messages carry a
header, a payload, and a checksum, and the Zorblex protocol was
invented to make sensor logs readable without special software.
"""


@pytest.fixture()
def client(tmp_path):
    store = VectorStore(persist_dir=None, collection_name=f"test-ui-{uuid.uuid4().hex[:8]}")
    store.add_chunks(SEED_CHUNKS)
    app = create_app(
        retriever=Retriever(store),
        provider=ExtractiveProvider(),
        uploads_dir=tmp_path / "uploads",
    )
    return TestClient(app), tmp_path / "uploads"


def test_ui_page_loads_with_upload_and_chat(client):
    test_client, _ = client
    response = test_client.get("/ui")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    html = response.text
    # Upload form: file picker for PDF/txt/md, posts to /upload.
    assert '<form id="upload-form"' in html
    assert 'type="file"' in html
    assert 'accept=".pdf,.txt,.md"' in html
    assert 'fetch("/upload"' in html
    # Chat box: question input + Ask button, calls /ask.
    assert 'id="question"' in html
    assert 'id="ask-button"' in html
    assert 'fetch("/ask"' in html
    # Answer + citations area.
    assert 'id="answer"' in html
    assert 'id="citations"' in html


def test_upload_md_indexes_it_and_ask_finds_it(client):
    test_client, uploads_dir = client
    response = test_client.post(
        "/upload",
        files={"file": ("zorblex.md", ZORBLEX_MD.encode(), "text/markdown")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["source"] == "zorblex.md"
    assert body["name"] == "zorblex.md"
    assert body["type"] == "md"
    assert body["size_bytes"] == len(ZORBLEX_MD.encode())
    assert body["chunks_indexed"] == 1
    assert body["total_chunks"] == 2  # 1 seed chunk + 1 uploaded
    # The file itself was saved to the uploads dir.
    assert (uploads_dir / "zorblex.md").exists()

    # POST /ask can now find the uploaded document's content.
    ask = test_client.post("/ask", json={"question": "What is the Zorblex protocol?"})
    assert ask.status_code == 200
    answer = ask.json()
    assert "Zorblex" in answer["answer"]
    assert answer["citations"], "the answer must cite the uploaded document"
    top = answer["citations"][0]
    assert top["number"] == 1
    assert top["chunk_id"] == "zorblex.md::chunk-0"
    assert top["source"] == "zorblex.md"
    assert 0.0 < top["score"] <= 1.0


def test_upload_rejects_unsupported_type(client):
    test_client, uploads_dir = client
    response = test_client.post(
        "/upload",
        files={"file": ("notes.exe", b"not a document", "application/octet-stream")},
    )
    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]
    assert not (uploads_dir / "notes.exe").exists()


def test_upload_rejects_empty_document(client):
    test_client, _ = client
    response = test_client.post(
        "/upload",
        files={"file": ("empty.md", b"   \n\n", "text/markdown")},
    )
    assert response.status_code == 400
    assert "no indexable text" in response.json()["detail"]


def test_upload_rejects_missing_file(client):
    test_client, _ = client
    response = test_client.post("/upload", files={})
    assert response.status_code == 422  # FastAPI: required file field missing


def test_upload_sanitises_path_traversal_filename(client):
    test_client, uploads_dir = client
    response = test_client.post(
        "/upload",
        files={"file": ("../evil.md", ZORBLEX_MD.encode(), "text/markdown")},
    )
    assert response.status_code == 200
    assert response.json()["source"] == "evil.md"
    assert (uploads_dir / "evil.md").exists()
    # Nothing escaped the uploads dir.
    assert not (uploads_dir.parent / "evil.md").exists()


def test_relevance_gate_still_applies_after_upload(client):
    # Day 6: an irrelevant question must be refused honestly, even
    # after a document has been uploaded — the UI must not invent
    # answers for questions the documents don't cover.
    test_client, _ = client
    test_client.post(
        "/upload",
        files={"file": ("zorblex.md", ZORBLEX_MD.encode(), "text/markdown")},
    )
    response = test_client.post("/ask", json={"question": "What is the capital of France?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == NO_RESULTS_ANSWER
    assert body["citations"] == []


def test_root_links_to_ui(client):
    test_client, _ = client
    response = test_client.get("/")
    assert response.status_code == 200
    assert response.json()["ui"] == "/ui"
