"""Prompt templates for real LLM providers.

Day 6. The extractive stub (``src.llm``) does not need a prompt —
it quotes passages directly — but a real model provider will. This
module builds the prompt that provider should send: a system prompt
with the grounding rules, and a user message with the question plus
the retrieved passages formatted as numbered, citable context.

The rules in the system prompt are the same ones the API already
enforces for the stub: answer only from the passages, cite every
claim with ``[n]``, and refuse honestly when nothing is relevant.
Keeping them in the prompt means a real model behaves the same way
the stub does, instead of answering from its own training data.
"""

from __future__ import annotations

# Kept in sync with ``src.api.NO_RESULTS_ANSWER``: the exact refusal
# a real provider is told to give when no passage is relevant.
REFUSAL_ANSWER = (
    "I couldn't find anything relevant in your documents for that "
    "question. Try rephrasing it, or add a document that covers it."
)

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using ONLY the "
    "passages provided in the context below. "
    "Rules:\n"
    "1. Answer only from the passages. Do not use knowledge from outside "
    "the passages, and do not invent facts, names, or numbers.\n"
    "2. Cite every claim with the passage number that supports it, "
    "written as [n] — for example, \"RAG grounds a model in its own "
    "documents [1].\" Every [n] must refer to a passage in the context.\n"
    "3. If none of the passages is relevant to the question, reply "
    "exactly with: \"" + REFUSAL_ANSWER + "\"\n"
    "4. If the passages only partly answer the question, say what they "
    "cover and do not fill in the rest."
)


def format_passages(passages: list[dict]) -> str:
    """Format retrieved passages as numbered, citable context.

    Each passage is ``[n] <chunk_id> (source: <file>)`` followed by
    its text, so the model can cite it as ``[n]`` and the reader can
    check it against the file. An empty list says so plainly instead
    of leaving the context blank.
    """
    if not passages:
        return "No passages were retrieved."
    lines = []
    for i, passage in enumerate(passages, 1):
        lines.append(f"[{i}] {passage['chunk_id']} (source: {passage['source']})")
        lines.append(passage["text"])
    return "\n".join(lines)


def build_prompt(question: str, passages: list[dict]) -> dict:
    """Build the ``{"system": ..., "user": ...}`` prompt for a question.

    ``passages`` are retrieval results (``src.retrieval.search``
    dicts, best first); their order defines the ``[n]`` numbers, so
    the API's citations and the model's markers agree. Raises
    ``ValueError`` for an empty question.
    """
    if not question or not question.strip():
        raise ValueError("question must not be empty")
    question = question.strip()
    user = (
        f"Question: {question}\n\n"
        f"Context:\n{format_passages(passages)}\n\n"
        "Answer the question using only the context above, citing "
        "every claim with [n]."
    )
    return {"system": SYSTEM_PROMPT, "user": user}


def build_messages(question: str, passages: list[dict]) -> list[dict]:
    """The same prompt as OpenAI-style ``messages`` for a chat model."""
    prompt = build_prompt(question, passages)
    return [
        {"role": "system", "content": prompt["system"]},
        {"role": "user", "content": prompt["user"]},
    ]
