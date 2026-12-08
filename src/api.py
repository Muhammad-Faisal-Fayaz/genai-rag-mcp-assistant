"""RAG chat API: ask a question, get an answer with citations.

Day 5 turns Days 1-4 into a service. ``POST /ask`` runs retrieval
(Day 4) over the persisted index (Day 3), hands the best passages to
an LLM provider (Day 5, ``src.llm`` — a local extractive stub by
default, no API key), and returns the answer with one citation per
passage used, so every claim can be checked against its source.

Day 6 fixes two answer-quality problems. First, citations used to
list *every* retrieved passage even though the extractive provider
only quotes the top 2 — now citations cover only the passages the
answer actually cites, parsed from its ``[n]`` markers. Second, a
relevance gate (``MIN_ANSWER_SCORE`` in ``src.config``) refuses
weak matches: if the best passage scores below the threshold, the
API answers honestly instead of quoting something irrelevant.

Day 8 adds a web UI on top of the same API: ``GET /ui`` serves a
single-page upload + chat interface (no extra framework), and
``POST /upload`` accepts a PDF/txt/md file, saves it under
``data/uploads/`` (gitignored), ingests, chunks, and indexes it
into the same vector store ``POST /ask`` searches — so an uploaded
document is askable immediately.

Usage:
    uvicorn src.api:app --host 127.0.0.1 --port 8000
    curl -X POST http://127.0.0.1:8000/ask \\
      -H "Content-Type: application/json" \\
      -d '{"question": "What is Retrieval-Augmented Generation?"}'

    # or: python -m src.api   (same server, default host/port)

    # open http://127.0.0.1:8000/ui in a browser to upload and chat

Build the index first with ``python -m src.vector_store data/``.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

from src.chunk import chunk_text
from src.config import (
    API_HOST,
    API_PORT,
    CHROMA_DB_DIR,
    COLLECTION_NAME,
    DATA_DIR,
    DEFAULT_TOP_K,
    MIN_ANSWER_SCORE,
    SUPPORTED_EXTENSIONS,
)
from src.ingest import load_document
from src.llm import BaseLLMProvider, ExtractiveProvider
from src.retrieval import Retriever

# Uploaded files land here. The directory is gitignored (see
# .gitignore) — uploads are local data, not committed.
UPLOADS_DIR = DATA_DIR / "uploads"

NO_RESULTS_ANSWER = (
    "I couldn't find anything relevant in your documents for that "
    "question. Try rephrasing it, or add a document that covers it."
)


# The Day 8 web UI: one self-contained page, no framework, no build
# step. The upload form posts the file to ``POST /upload`` and the
# chat box calls ``POST /ask`` and renders the answer with its
# citations (number, chunk_id, source, score). Kept as a plain
# string (not an f-string) so the JavaScript braces need no escaping.
UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GenAI RAG + MCP Assistant</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 720px; margin: 2rem auto; padding: 0 1rem; line-height: 1.5; }
  h1 { font-size: 1.5rem; }
  section { border: 1px solid #ccc; border-radius: 8px; padding: 1rem; margin-bottom: 1.5rem; }
  label { display: block; margin-bottom: 0.5rem; font-weight: 600; }
  input[type="text"] { width: 100%; box-sizing: border-box; padding: 0.5rem; margin-bottom: 0.5rem; }
  button { padding: 0.5rem 1rem; cursor: pointer; }
  #upload-status, #chat-error { color: #555; margin-top: 0.5rem; }
  #answer { white-space: pre-wrap; margin-top: 1rem; }
  #citations { list-style: none; padding: 0; }
  #citations li { border-top: 1px solid #ddd; padding: 0.5rem 0; font-size: 0.9rem; }
  #citations .score { color: #555; }
</style>
</head>
<body>
<h1>GenAI RAG + MCP Assistant</h1>
<p>Upload a document, then ask questions about it. Answers cite the passages they use.</p>

<section id="upload-section">
  <h2>Upload a document</h2>
  <form id="upload-form" enctype="multipart/form-data">
    <label for="file-input">Choose a PDF, text, or Markdown file</label>
    <input id="file-input" name="file" type="file" accept=".pdf,.txt,.md" required>
    <button id="upload-button" type="submit">Upload</button>
  </form>
  <p id="upload-status" role="status"></p>
</section>

<section id="chat-section">
  <h2>Chat with your documents</h2>
  <label for="question">Ask a question</label>
  <input id="question" type="text" placeholder="What is Retrieval-Augmented Generation?" autocomplete="off">
  <button id="ask-button" type="button">Ask</button>
  <p id="chat-error" role="alert"></p>
  <div id="answer"></div>
  <ul id="citations"></ul>
</section>

<script>
const uploadForm = document.getElementById("upload-form");
const uploadStatus = document.getElementById("upload-status");
uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const formData = new FormData(uploadForm);
  uploadStatus.textContent = "Uploading…";
  const response = await fetch("/upload", { method: "POST", body: formData });
  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    uploadStatus.textContent = "Upload failed: " + (detail.detail || response.statusText);
    return;
  }
  const result = await response.json();
  uploadStatus.textContent = "Indexed " + result.chunks_indexed + " chunk(s) from "
    + result.source + " (" + result.total_chunks + " chunk(s) in the index now).";
});

const questionInput = document.getElementById("question");
const askButton = document.getElementById("ask-button");
const chatError = document.getElementById("chat-error");
const answerDiv = document.getElementById("answer");
const citationsList = document.getElementById("citations");

async function ask() {
  const question = questionInput.value.trim();
  if (!question) { chatError.textContent = "Type a question first."; return; }
  chatError.textContent = "";
  answerDiv.textContent = "Thinking…";
  citationsList.innerHTML = "";
  const response = await fetch("/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question: question }),
  });
  if (!response.ok) {
    answerDiv.textContent = "";
    chatError.textContent = "Something went wrong (" + response.status + ").";
    return;
  }
  const result = await response.json();
  answerDiv.textContent = result.answer;
  for (const citation of result.citations) {
    const item = document.createElement("li");
    item.innerHTML = "<strong>[" + citation.number + "]</strong> "
      + citation.chunk_id + " — " + citation.source
      + ' <span class="score">(score ' + citation.score + ")</span><br>"
      + citation.excerpt;
    citationsList.appendChild(item);
  }
}

askButton.addEventListener("click", ask);
questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter") { event.preventDefault(); ask(); }
});
</script>
</body>
</html>
"""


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


def cited_numbers(answer: str) -> list[int]:
    """The ``[n]`` markers in ``answer``, in order, deduplicated.

    This is what makes citations honest: a marker is a claim that a
    passage was used, so only passages with a marker in the answer
    get a citation object. Markers are 1-based positions in the
    retrieval results the provider was given.
    """
    return sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})


def citations_for_answer(answer: str, results: list[dict]) -> list[Citation]:
    """Build citations for exactly the passages ``answer`` cites.

    Every ``[n]`` in the answer maps to one citation (``number``,
    ``chunk_id``, ``source``), and passages the answer never cites
    get none — even if retrieval returned them. Markers pointing
    outside the results (``[9]`` when only 2 passages were given)
    are ignored, not invented.
    """
    citations = []
    for number in cited_numbers(answer):
        if 1 <= number <= len(results):
            passage = results[number - 1]
            citations.append(
                Citation(
                    number=number,
                    chunk_id=passage["chunk_id"],
                    source=passage["source"],
                    score=round(passage["hybrid_score"], 3),
                    excerpt=passage["text"][:200],
                )
            )
    return citations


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


class UploadResponse(BaseModel):
    """What ``POST /upload`` returns."""

    source: str = Field(..., description="File name as saved under data/uploads/")
    name: str = Field(..., description="Same as source: the uploaded file's name")
    type: str = Field(..., description="File type: pdf, txt, or md")
    size_bytes: int
    chunks_indexed: int = Field(..., description="Chunks from this file added to the index")
    total_chunks: int = Field(..., description="Chunks in the index after the upload")


def create_app(
    retriever: Retriever | None = None,
    provider: BaseLLMProvider | None = None,
    uploads_dir: str | Path | None = None,
) -> FastAPI:
    """Build the FastAPI app.

    With no ``retriever`` given, the persisted index is opened
    (``data/chroma_db/``). Tests pass an in-memory retriever instead,
    so they never touch the on-disk index. ``uploads_dir`` defaults
    to ``data/uploads/``; tests point it at a temp dir so uploads
    never land in the real ``data/`` folder.
    """
    retriever = retriever or Retriever.open(persist_dir=CHROMA_DB_DIR, collection_name=COLLECTION_NAME)
    provider = provider or ExtractiveProvider()
    uploads_dir = Path(uploads_dir) if uploads_dir is not None else UPLOADS_DIR

    app = FastAPI(
        title="GenAI RAG + MCP Assistant",
        description="Ask questions about your documents; answers cite the passages they use.",
        version="day-8",
    )

    @app.get("/")
    def root() -> dict:
        return {
            "service": "genai-rag-mcp-assistant",
            "version": "day-8",
            "provider": provider.name,
            "chunks_indexed": retriever.count(),
            "docs": "/docs",
            "ui": "/ui",
        }

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "chunks_indexed": retriever.count()}

    @app.get("/ui", response_class=HTMLResponse)
    def ui() -> str:
        """The Day 8 web UI: upload form + chat box, one page."""
        return UI_HTML

    @app.post("/upload", response_model=UploadResponse)
    def upload(file: UploadFile = File(...)) -> UploadResponse:
        """Accept a document, index it, make it askable immediately.

        The file is saved under ``data/uploads/`` (gitignored), then
        loaded with ``src.ingest``, chunked with ``src.chunk`` and
        indexed into the same vector store ``POST /ask`` searches —
        the same pipeline as the Day 7 MCP ``ingest`` tool, so a
        document uploaded here can be asked about right away.
        """
        filename = Path(file.filename or "").name
        if not filename:
            raise HTTPException(status_code=400, detail="No file was uploaded.")
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {ext!r}. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
            )
        uploads_dir.mkdir(parents=True, exist_ok=True)
        saved_path = uploads_dir / filename
        with saved_path.open("wb") as out:
            out.write(file.file.read())
        doc = load_document(saved_path)
        chunks = chunk_text(doc["text"], doc["source"])
        if not chunks:
            raise HTTPException(
                status_code=400,
                detail=f"{filename} contains no indexable text.",
            )
        indexed = retriever.store.add_chunks(chunks)
        return UploadResponse(
            source=doc["source"],
            name=doc["source"],
            type=doc["type"],
            size_bytes=doc["size_bytes"],
            chunks_indexed=indexed,
            total_chunks=retriever.count(),
        )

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
        # Relevance gate (Day 6): retrieval always returns *something*
        # — the nearest chunk, however far away — so a weak best score
        # means the question is not really covered by the documents.
        # Refuse honestly instead of quoting an irrelevant passage.
        # ``request.min_score`` can only raise the bar further; the
        # gate applies even when the caller set a low ``min_score``.
        if results[0]["hybrid_score"] < MIN_ANSWER_SCORE:
            return AskResponse(
                question=request.question,
                answer=NO_RESULTS_ANSWER,
                citations=[],
                provider=provider.name,
            )
        answer = provider.generate(request.question, results)
        return AskResponse(
            question=request.question,
            answer=answer,
            citations=citations_for_answer(answer, results),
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

    print(f"RAG chat API on http://{args.host}:{args.port} (docs at /docs, web UI at /ui)")
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
