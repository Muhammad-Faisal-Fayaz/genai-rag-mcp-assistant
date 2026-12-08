"""Day 6 — golden Q&A checks (evals/golden.json).

Runs each golden question end-to-end through the real API
(``POST /ask`` via TestClient) against an in-memory retriever
indexed with the actual sample documents — the same 6 chunks the
live server uses — so the checks cover retrieval, the relevance
gate, the extractive answer, and citation integrity together.
Tests never touch ``data/chroma_db/``.
"""

import json
import re
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from src.chunk import chunk_text, deduplicate_chunks
from src.ingest import load_folder
from src.llm import ExtractiveProvider
from src.retrieval import Retriever
from src.vector_store import VectorStore

GOLDEN_PATH = Path(__file__).resolve().parent.parent / "evals" / "golden.json"


def load_golden() -> list[dict]:
    """The golden set: each case has a question, the chunk that must
    come first, its source file, and keywords the answer must contain."""
    cases = json.loads(GOLDEN_PATH.read_text())
    assert isinstance(cases, list) and cases, "golden.json must be a non-empty list"
    for case in cases:
        assert {"question", "expected_top_chunk_id", "expected_source", "expected_keywords"} <= set(case)
    return cases


@pytest.fixture(scope="module")
def client():
    chunks = []
    for doc in load_folder("data/"):
        chunks.extend(chunk_text(doc["text"], doc["source"]))
    chunks = deduplicate_chunks(chunks)
    assert len(chunks) == 6, "golden checks run over the 6 sample chunks"
    store = VectorStore(persist_dir=None, collection_name=f"test-golden-{uuid.uuid4().hex[:8]}")
    store.add_chunks(chunks)
    return TestClient(create_app(retriever=Retriever(store), provider=ExtractiveProvider()))


def test_golden_file_is_well_formed():
    cases = load_golden()
    assert len(cases) == 8
    questions = [c["question"] for c in cases]
    assert len(set(questions)) == len(questions), "no duplicate questions"


@pytest.mark.parametrize("case", load_golden(), ids=lambda c: c["question"])
def test_golden_case(client, case):
    response = client.post("/ask", json={"question": case["question"]})
    assert response.status_code == 200
    body = response.json()

    # Top citation: the right passage must win.
    assert body["citations"], f"no citations for {case['question']!r}"
    top = body["citations"][0]
    assert top["chunk_id"] == case["expected_top_chunk_id"]
    assert top["source"] == case["expected_source"]
    assert top["number"] == 1

    # Answer keywords: the answer must actually say the expected thing.
    answer = body["answer"].lower()
    for keyword in case["expected_keywords"]:
        assert keyword.lower() in answer, (
            f"answer to {case['question']!r} is missing keyword {keyword!r}: {body['answer']!r}"
        )

    # Citation integrity: every [n] in the answer maps to a citation,
    # and citations cover only passages the answer cites.
    markers = sorted({int(n) for n in re.findall(r"\[(\d+)\]", body["answer"])})
    assert markers, "answer must carry citation markers"
    assert [c["number"] for c in body["citations"]] == markers
