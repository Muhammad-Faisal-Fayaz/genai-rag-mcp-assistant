"""RAG chat API: ask a question, get an answer with citations.

Day 5 turns Days 1-4 into a service. ``POST /ask`` runs retrieval
(Day 4) over the persisted index (Day 3), hands the best passages to
an LLM provider (Day 5, ``src.llm`` — a local extractive stub by
default, no API key), and returns the answer with one citation per
passage used, so every claim can be checked against its source.

Usage:
    uvicorn src.api:app --host 127.0.0.1 --port 8000
    curl -X POST http://127.0.0.1:8000/ask \\
      -H "Content-Type: application/json" \\
      -d '{"question": "What is Retrieval-Augmented Generation?"}'

    # or: python -m src.api   (same server, default host/port)

Build the index first with ``python -m src.vector_store data/``.
"""

from __future__ import annotations

import argparse

from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from src.config import API_HOST, API_PORT, CHROMA_DB_DIR, COLLECTION_NAME, DEFAULT_TOP_K
from src.llm import BaseLLMProvider, ExtractiveProvider
from src.retrieval import Retriever

NO_RESULTS_ANSWER = (
    "I couldn't find anything relevant in your documents for that "
    "question. Try rephrasing it, or add a document that covers it."
)


class AskRequest(BaseModel):
    """What ``POST /ask`` accepts."""

    question: str = Field(..., min_length=1, description="Question in plain language")
    top_k: int = Field(DEFAULT_TOP_K, ge=1, le=20, description="Passages to retrieve (1-20)")
    source: str | None = Field(None, description="Only search chunks from this file")
    min_score: float = Field(0.0, ge=0.0, le=1.0, description="Drop passages below this hybrid score")

    @field_validator("question")
    @classmethod
    def _strip_question(cls, value: str) -> str:
        """A question of only spaces is empty — reject it with a 422
        instead of letting retrieval fail on it later."""
        value = value.strip()
        if not value:
            raise ValueError("question must not be empty")
        return value


class Citation(BaseModel):
    """One passage the answer is grounded in."""

    number: int = Field(..., description="Matches the [n] marker in the answer")
    chunk_id: str
    source: str
    score: float = Field(..., description="Hybrid score, 0-1")
    excerpt: str = Field(..., description="First 200 characters of the passage")


class AskResponse(BaseModel):
    """What ``POST /ask`` returns."""

    question: str
    answer: str
    citations: list[Citation]
    provider: str = Field(..., description="LLM provider that wrote the answer")


def create_app(
    retriever: Retriever | None = None,
    provider: BaseLLMProvider | None = None,
) -> FastAPI:
    """Build the FastAPI app.

    With no ``retriever`` given, the persisted index is opened
    (``data/chroma_db/``). Tests pass an in-memory retriever instead,
    so they never touch the on-disk index.
    """
    retriever = retriever or Retriever.open(persist_dir=CHROMA_DB_DIR, collection_name=COLLECTION_NAME)
    provider = provider or ExtractiveProvider()

    app = FastAPI(
        title="GenAI RAG + MCP Assistant",
        description="Ask questions about your documents; answers cite the passages they use.",
        version="day-5",
    )

    @app.get("/")
    def root() -> dict:
        return {
            "service": "genai-rag-mcp-assistant",
            "version": "day-5",
            "provider": provider.name,
            "chunks_indexed": retriever.count(),
            "docs": "/docs",
        }

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "chunks_indexed": retriever.count()}

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        results = retriever.search(
            request.question,
            top_k=request.top_k,
            source=request.source,
            min_score=request.min_score,
        )
        if not results:
            return AskResponse(
                question=request.question,
                answer=NO_RESULTS_ANSWER,
                citations=[],
                provider=provider.name,
            )
        answer = provider.generate(request.question, results)
        citations = [
            Citation(
                number=i,
                chunk_id=r["chunk_id"],
                source=r["source"],
                score=round(r["hybrid_score"], 3),
                excerpt=r["text"][:200],
            )
            for i, r in enumerate(results, 1)
        ]
        return AskResponse(
            question=request.question,
            answer=answer,
            citations=citations,
            provider=provider.name,
        )

    return app


app = create_app()


def main(argv: list[str] | None = None) -> int:
    """Run the API server: ``python -m src.api [--host H] [--port P]``."""
    parser = argparse.ArgumentParser(
        prog="python -m src.api",
        description="Serve the RAG chat API.",
    )
    parser.add_argument("--host", default=API_HOST, help=f"Host to bind (default: {API_HOST})")
    parser.add_argument("--port", type=int, default=API_PORT, help=f"Port to listen on (default: {API_PORT})")
    args = parser.parse_args(argv)

    import uvicorn

    print(f"RAG chat API on http://{args.host}:{args.port} (docs at /docs)")
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
