"""Tests for Day 6 — prompt templates for real LLM providers."""

import pytest

from src.api import NO_RESULTS_ANSWER
from src.prompt import (
    REFUSAL_ANSWER,
    SYSTEM_PROMPT,
    build_messages,
    build_prompt,
    format_passages,
)

PASSAGES = [
    {
        "text": "Retrieval-Augmented Generation grounds a language model in your own documents.",
        "source": "sample.md",
        "chunk_id": "sample.md::chunk-0",
    },
    {
        "text": "The Model Context Protocol connects AI assistants to external tools.",
        "source": "sample.md",
        "chunk_id": "sample.md::chunk-1",
    },
]


def test_build_prompt_has_system_and_user():
    prompt = build_prompt("What is RAG?", PASSAGES)
    assert set(prompt) == {"system", "user"}
    assert "What is RAG?" in prompt["user"]
    assert "[1] sample.md::chunk-0 (source: sample.md)" in prompt["user"]
    assert "[2] sample.md::chunk-1 (source: sample.md)" in prompt["user"]
    assert "Retrieval-Augmented Generation grounds" in prompt["user"]
    assert "Model Context Protocol connects" in prompt["user"]


def test_system_prompt_grounds_and_requires_citations():
    assert "ONLY the passages" in SYSTEM_PROMPT
    assert "cite every claim" in SYSTEM_PROMPT.lower()
    assert "[n]" in SYSTEM_PROMPT
    assert "Do not use knowledge from outside" in SYSTEM_PROMPT


def test_system_prompt_refusal_matches_api_answer():
    assert REFUSAL_ANSWER == NO_RESULTS_ANSWER
    assert NO_RESULTS_ANSWER in SYSTEM_PROMPT


def test_build_prompt_empty_question_rejected():
    with pytest.raises(ValueError):
        build_prompt("   ", PASSAGES)


def test_format_passages_empty_says_so():
    assert format_passages([]) == "No passages were retrieved."
    prompt = build_prompt("What is RAG?", [])
    assert "No passages were retrieved." in prompt["user"]
    # With no context the model is still told to refuse, not invent.
    assert NO_RESULTS_ANSWER in prompt["system"]


def test_build_messages_returns_chat_roles():
    messages = build_messages("What is MCP?", PASSAGES)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == SYSTEM_PROMPT
    assert "What is MCP?" in messages[1]["content"]
    assert "[1]" in messages[1]["content"]


def test_prompt_passage_order_defines_citation_numbers():
    # Swapping the passages swaps which one [1] refers to — the
    # numbers must follow the order the API passes in, best first.
    swapped = build_prompt("What is MCP?", [PASSAGES[1], PASSAGES[0]])
    assert "[1] sample.md::chunk-1" in swapped["user"]
    assert "[2] sample.md::chunk-0" in swapped["user"]
