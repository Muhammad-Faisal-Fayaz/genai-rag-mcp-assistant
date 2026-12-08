"""Tests for Day 5 — RAG chat API and the LLM provider interface.

Uses the same in-memory ChromaDB setup as Days 3-4, so tests never
touch data/chroma_db/. The embedding model is loaded once and reused;
no API key or LLM call.
"""

import uuid

import pytest
from fastapi.testclient import TestClient

from src.api import NO_RESULTS_ANSWER, create_app
from src.llm import BaseLLMProvider, ExtractiveProvider, _first_sentences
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
def client():
    store = VectorStore(persist_dir=None, collection_name=f"test-api-{uuid.uuid4().hex[:8]}")
    store.add_chunks(CHUNKS)
    app = create_app(retriever=Retriever(store), provider=ExtractiveProvider())
    return TestClient(app)


def test_health_reports_chunk_count(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "chunks_indexed": 3}


def test_root_describes_service(client):
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["service"] == "genai-rag-mcp-assistant"
    assert body["provider"] == "extractive"
    assert body["chunks_indexed"] == 3


def test_ask_returns_answer_with_citations(client):
    response = client.post("/ask", json={"question": "What is Retrieval-Augmented Generation?"})
    assert response.status_code == 200
    body = response.json()
    assert body["question"] == "What is Retrieval-Augmented Generation?"
    assert "Retrieval-Augmented Generation" in body["answer"]
    assert "[1]" in body["answer"]  # citation marker for the top passage
    assert body["provider"] == "extractive"
    assert body["citations"], "an answer must carry its citations"
    first = body["citations"][0]
    assert first["number"] == 1
    assert first["chunk_id"] == "sample.md::chunk-0"
    assert first["source"] == "sample.md"
    assert 0.0 <= first["score"] <= 1.0
    assert first["excerpt"].startswith("Retrieval-Augmented Generation")
    numbers = [c["number"] for c in body["citations"]]
    assert numbers == list(range(1, len(numbers) + 1))  # 1, 2, 3, ...


def test_ask_respects_source_filter(client):
    response = client.post(
        "/ask", json={"question": "chunking deduplication", "source": "sample-2.md"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["citations"]
    assert all(c["source"] == "sample-2.md" for c in body["citations"])
    assert "Chunking" in body["answer"]


def test_ask_respects_top_k(client):
    response = client.post("/ask", json={"question": "documents", "top_k": 1})
    assert response.status_code == 200
    assert len(response.json()["citations"]) == 1


def test_ask_no_results_gives_honest_answer(client):
    response = client.post("/ask", json={"question": "anything at all", "source": "no-such-file.md"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == NO_RESULTS_ANSWER
    assert body["citations"] == []


def test_ask_min_score_can_empty_the_results(client):
    response = client.post(
        "/ask", json={"question": "quantum banana stand", "min_score": 0.95}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == NO_RESULTS_ANSWER
    assert body["citations"] == []


def test_ask_rejects_empty_question(client):
    response = client.post("/ask", json={"question": "   "})
    assert response.status_code == 422


def test_ask_rejects_bad_top_k(client):
    assert client.post("/ask", json={"question": "x", "top_k": 0}).status_code == 422
    assert client.post("/ask", json={"question": "x", "top_k": 99}).status_code == 422


def test_ask_rejects_bad_min_score(client):
    assert client.post("/ask", json={"question": "x", "min_score": 1.5}).status_code == 422


def test_base_provider_must_implement_generate():
    with pytest.raises(NotImplementedError):
        BaseLLMProvider().generate("question?", [])


def test_extractive_provider_empty_passages():
    assert ExtractiveProvider().generate("question?", []) == ""


def test_extractive_provider_cites_each_passage_used():
    provider = ExtractiveProvider()
    answer = provider.generate("What is MCP?", [CHUNKS[1], CHUNKS[0]])
    assert "[1]" in answer and "[2]" in answer
    assert "Model Context Protocol" in answer


def test_first_sentences_never_cuts_mid_sentence():
    long_text = "First sentence here. " + "word " * 200 + "Second sentence here."
    trimmed = _first_sentences(long_text, max_chars=60)
    assert trimmed.startswith("First sentence here.")
    assert "word word" not in trimmed  # stopped before the run-on sentence


def test_first_sentences_strips_markdown_headings():
    assert _first_sentences("# Title\n\n## What is RAG?\n\nSome text here.") == (
        "Title What is RAG? Some text here."
    )
