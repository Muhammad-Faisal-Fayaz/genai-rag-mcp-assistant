"""LLM providers: turn retrieved passages into an answer.

Day 5 introduces the provider interface the chat API (``src.api``)
uses. The core pipeline needs no paid API key, so the first provider
is a local, honest stub: it does not invent an answer, it composes
one from the passages retrieval actually found, and it cites each
passage it used. A real model provider (OpenAI-compatible, local
llama-server, ...) can replace it later without touching the API —
that is the point of the interface.

Usage:
    provider = ExtractiveProvider()
    answer = provider.generate("What is RAG?", results)
"""

from __future__ import annotations

import re

# How many of the top passages the stub answer may draw on, and how
# long a quoted passage may be before it is trimmed to full sentences.
MAX_PASSAGES_IN_ANSWER = 2
MAX_QUOTE_CHARS = 300


class BaseLLMProvider:
    """Interface for anything that writes an answer from passages.

    ``generate`` receives the question and the retrieval results
    (``src.retrieval.search`` dicts, best first) and returns the
    answer text. Citation markers like ``[1]`` refer to the passages
    by their position in that list, so the API can attach the matching
    citation objects.
    """

    name = "base"

    def generate(self, question: str, passages: list[dict]) -> str:
        """Write an answer to ``question`` from ``passages``."""
        raise NotImplementedError


def _first_sentences(text: str, max_chars: int = MAX_QUOTE_CHARS) -> str:
    """The opening sentence(s) of ``text``, trimmed to whole sentences.

    Keeps at least the first sentence even when it is long, and never
    cuts a sentence in half — a citation should quote, not truncate
    mid-thought.
    """
    text = " ".join(text.split())
    # Headings are markdown noise inside a quoted answer ("# Title").
    text = re.sub(r"#+\s*", "", text)
    if len(text) <= max_chars:
        return text
    sentences = re.split(r"(?<=[.!?])\s+", text)
    kept = []
    length = 0
    for sentence in sentences:
        if kept and length + len(sentence) + 1 > max_chars:
            break
        kept.append(sentence)
        length += len(sentence) + 1
    return " ".join(kept) if kept else text[:max_chars].rstrip() + "…"


class ExtractiveProvider(BaseLLMProvider):
    """Local stub provider: answer by quoting the retrieved passages.

    No model call, no API key. The answer is the opening sentences of
    the top passages, each followed by its citation marker — ``[1]``
    for the best passage, ``[2]`` for the next — so every claim in
    the answer points at the passage it came from. An empty passage
    list produces an empty answer; the API answers that case itself
    with a "couldn't find anything" message (Day 6 refines refusal).
    """

    name = "extractive"

    def generate(self, question: str, passages: list[dict]) -> str:
        if not passages:
            return ""
        parts = []
        for i, passage in enumerate(passages[:MAX_PASSAGES_IN_ANSWER], 1):
            quote = _first_sentences(passage["text"])
            parts.append(f"{quote} [{i}]")
        return " ".join(parts)
