"""Tests for Day 5 — RAG chat API and the LLM provider interface.

Uses the same in-memory ChromaDB setup as Days 3-4, so tests never
touch data/chroma_db/. The embedding model is loaded once and reused;
no API key or LLM call.
"""

import uuid

import pytest
from fastapi.testclient import TestClient

from src.api import NO_RESULTS_ANSWER, cited_numbers, citations_for_answer, create_app
from src.config import MIN_ANSWER_SCORE
from src.llm import BaseLLMProvider, ExtractiveProvider, _best_sentences, _first_sentences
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


def test_ask_citations_cover_only_passages_used(client):
    # Day 6: retrieval returns all 3 chunks, but the extractive
    # provider only quotes the top 2 — so only 2 citations, and
    # every [n] in the answer maps to exactly one of them.
    response = client.post("/ask", json={"question": "What is Retrieval-Augmented Generation?"})
    assert response.status_code == 200
    body = response.json()
    assert len(body["citations"]) == 2
    assert [c["number"] for c in body["citations"]] == [1, 2]
    assert [c["chunk_id"] for c in body["citations"]] == [
        "sample.md::chunk-0",
        "sample.md::chunk-1",
    ]
    assert cited_numbers(body["answer"]) == [1, 2]


def test_cited_numbers_deduplicates_and_sorts():
    assert cited_numbers("Claim [2] and again [2], then [1].") == [1, 2]
    assert cited_numbers("No markers here.") == []


def test_citations_for_answer_ignores_out_of_range_markers():
    results = [{"chunk_id": "a::chunk-0", "source": "a", "hybrid_score": 0.9, "text": "A."}]
    citations = citations_for_answer("Quoted [1] and invented [9].", results)
    assert len(citations) == 1
    assert citations[0].chunk_id == "a::chunk-0"
    assert citations[0].number == 1
    assert citations_for_answer("No markers.", results) == []


def test_ask_refuses_irrelevant_question_even_with_results(client):
    # Day 6 relevance gate: retrieval always returns a nearest chunk,
    # however weak — "quantum banana stand" scores ~0.04, far below
    # MIN_ANSWER_SCORE, so the API must refuse, not quote it.
    assert 0.0 < MIN_ANSWER_SCORE < 0.4  # gate sits between irrelevant and real scores
    response = client.post("/ask", json={"question": "quantum banana stand"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == NO_RESULTS_ANSWER
    assert body["citations"] == []


def test_ask_gate_applies_even_with_low_min_score(client):
    # A caller setting min_score=0 must not be able to talk the API
    # into answering an irrelevant question.
    response = client.post(
        "/ask", json={"question": "What is the capital of France?", "min_score": 0.0}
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


def test_best_sentences_quotes_the_sentence_that_answers_the_question():
    # Day 9: a chunk that opens with file-intro boilerplate. The
    # question is about chunking, so the quote must start at the
    # chunking sentence, not at "A second sample document …".
    text = (
        "A second sample document. "
        "It is deliberately short: one paragraph about chunking, and one about why deduplication matters. "
        "Chunking splits a long document into smaller, overlapping pieces so each "
        "piece fits in an embedding model's context window. "
        "The overlap keeps a sentence that straddles a boundary from being lost."
    )
    quote = _best_sentences(
        text, "How are long documents split so they fit in the embedding model's context window?"
    )
    assert quote.startswith("Chunking splits a long document")
    assert "overlapping" in quote
    assert "context window" in quote
    assert "A second sample document" not in quote


def test_best_sentences_falls_back_to_first_sentences_without_overlap():
    # No sentence shares a word with the question: quote the opening
    # sentences, as before.
    text = "First sentence here. Second sentence here. Third sentence here."
    assert _best_sentences(text, "quantum banana stand") == _first_sentences(text)


def test_best_sentences_never_cuts_mid_sentence():
    text = "Intro sentence here. The key sentence about chunking is here. " + "word " * 200 + "Trailing sentence here."
    quote = _best_sentences(text, "chunking", max_chars=60)
    assert quote.startswith("The key sentence about chunking is here.")
    assert "word word" not in quote


def test_best_sentences_drops_a_trailing_chunk_fragment():
    # Chunks are cut at a character limit, so a chunk can end
    # mid-sentence; the quote must not end mid-thought.
    text = (
        "Each chunk is embedded into a vector and stored in a vector database such as ChromaDB. "
        "During retrieval, the user's question is embedded the same way and the nearest chunks are fetched. "
        "During generation, the question and the retrieved"
    )
    quote = _best_sentences(text, "What is a vector database used for?")
    assert quote.endswith("fetched.")
    assert "During generation" not in quote
    assert "vector database" in quote


def test_best_sentences_keeps_a_lone_truncated_sentence():
    # A fragment is dropped only when a whole sentence remains;
    # quoting the only sentence beats quoting nothing.
    text = "During generation, the question and the retrieved"
    assert _best_sentences(text, "generation") == text


def test_extractive_provider_quotes_relevant_sentence_not_boilerplate():
    # Day 9 end to end: the provider's answer to the chunking
    # question must say what chunking does, not quote the file intro.
    provider = ExtractiveProvider()
    passage = {
        "text": (
            "# A second sample document\n\nThis file exists so Day 2's batch loader has more than one "
            "document to load. It is deliberately short: one paragraph about chunking, and one about "
            "why deduplication matters.\n\n## Chunking\n\nChunking splits a long document into smaller, "
            "overlapping pieces so each piece fits in an embedding model's context window. The overlap "
            "keeps a sentence that straddles a boundary from being lost."
        ),
        "source": "sample-2.md",
        "chunk_id": "sample-2.md::chunk-0",
    }
    answer = provider.generate(
        "How are long documents split so they fit in the embedding model's context window?",
        [passage],
    )
    assert "overlapping" in answer
    assert "context window" in answer
    assert "[1]" in answer
