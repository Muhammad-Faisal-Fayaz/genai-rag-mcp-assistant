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

from src.retrieval import keyword_overlap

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


def _clean_text(text: str) -> str:
    """Collapse whitespace and strip markdown headings (``# Title``).

    A quoted answer should read as prose, not carry the chunk's
    markdown noise.
    """
    text = " ".join(text.split())
    return re.sub(r"#+\s*", "", text)


def _split_sentences(text: str) -> list[str]:
    """``text`` split into sentences, after cleaning."""
    return re.split(r"(?<=[.!?])\s+", _clean_text(text))


def _take_from(sentences: list[str], start: int, max_chars: int) -> str:
    """Sentences from ``start`` onwards, trimmed to whole sentences.

    Keeps at least the first sentence even when it is long, and
    never cuts a sentence in half — a citation should quote, not
    truncate mid-thought. One exception it still guards against:
    a chunk is cut at a character limit, so its last sentence can
    itself end mid-thought ("…the question and the retrieved").
    A trailing fragment like that is dropped — unless it is the
    only sentence, in which case quoting it beats quoting nothing.
    """
    kept = []
    length = 0
    for sentence in sentences[start:]:
        if kept and length + len(sentence) + 1 > max_chars:
            break
        kept.append(sentence)
        length += len(sentence) + 1
    if len(kept) > 1 and not re.search(r"[.!?]$", kept[-1]):
        kept.pop()
    return " ".join(kept)


def _first_sentences(text: str, max_chars: int = MAX_QUOTE_CHARS) -> str:
    """The opening sentence(s) of ``text``, trimmed to whole sentences.

    Keeps at least the first sentence even when it is long, and never
    cuts a sentence in half — a citation should quote, not truncate
    mid-thought.
    """
    text = _clean_text(text)
    if len(text) <= max_chars:
        return text
    sentences = _split_sentences(text)
    return _take_from(sentences, 0, max_chars) or text[:max_chars].rstrip() + "…"


def _best_sentences(text: str, question: str, max_chars: int = MAX_QUOTE_CHARS) -> str:
    """The sentence(s) of ``text`` that best answer ``question``.

    Day 9. Quoting the opening sentences (``_first_sentences``) is
    the wrong choice when a chunk opens with file-intro boilerplate:
    the top chunk for "How are long documents split …?" is the
    chunking passage, but its first sentences are "A second sample
    document … It is deliberately short …" — the answer never said
    "overlapping" or "context window" even though the passage does.
    So each sentence is scored by word overlap with the question
    (the same keyword score retrieval uses, ``keyword_overlap``)
    and the quote starts at the best-scoring sentence, continuing
    with the sentences after it. Ties go to the earliest sentence.
    When no sentence overlaps the question at all, this falls back
    to the opening sentences.
    """
    sentences = _split_sentences(text)
    if len(sentences) <= 1:
        return _first_sentences(text, max_chars=max_chars)
    scores = [keyword_overlap(question, sentence) for sentence in sentences]
    best = max(range(len(sentences)), key=lambda i: scores[i])
    if scores[best] == 0:
        return _first_sentences(text, max_chars=max_chars)
    return _take_from(sentences, best, max_chars) or _first_sentences(text, max_chars=max_chars)


class ExtractiveProvider(BaseLLMProvider):
    """Local stub provider: answer by quoting the retrieved passages.

    No model call, no API key. The answer quotes the sentence(s) of
    each top passage that best match the question (``_best_sentences``,
    Day 9 — not always the opening sentences, which for a chunk that
    starts mid-document are often file-intro boilerplate), each
    followed by its citation marker — ``[1]`` for the best passage,
    ``[2]`` for the next — so every claim in the answer points at
    the passage it came from. An empty passage list produces an
    empty answer; the API answers that case itself with a "couldn't
    find anything" message (Day 6 refines refusal).
    """

    name = "extractive"

    def generate(self, question: str, passages: list[dict]) -> str:
        if not passages:
            return ""
        parts = []
        for i, passage in enumerate(passages[:MAX_PASSAGES_IN_ANSWER], 1):
            quote = _best_sentences(passage["text"], question)
            parts.append(f"{quote} [{i}]")
        return " ".join(parts)
