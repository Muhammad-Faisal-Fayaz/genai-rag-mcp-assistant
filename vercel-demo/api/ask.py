"""Vercel demo ask API for the GenAI RAG + MCP Assistant.

POST /api/ask  {"question": "...", "top_k": 5}
-> {"question": ..., "answer": ..., "citations": [...], "provider": "extractive (demo)"}

Mirrors the Day 5/6 chat API shape (answer + citations, honest
refusal when nothing relevant), but runs the lightweight keyword
search from search.py instead of embeddings + ChromaDB, so it fits
in a Vercel serverless function (stdlib only, no dependencies).
Relevance gate: MIN_ANSWER_SCORE = 0.30, as in src/config.py.
"""
import json
import re
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib import parse

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "how", "why",
    "when", "where", "who", "which", "that", "this", "it", "its", "in",
    "on", "of", "to", "for", "and", "or", "with", "by", "from", "as",
    "do", "does", "did", "can", "could", "should", "would", "i", "you",
    "me", "my", "we", "our", "your", "about", "tell", "give", "show",
}

MIN_ANSWER_SCORE = 0.30
MAX_PASSAGES_IN_ANSWER = 2
MAX_QUOTE_CHARS = 300
NO_RESULTS_ANSWER = (
    "I couldn't find anything relevant in your documents for that "
    "question. Try rephrasing it, or add a document that covers it."
)

_CHUNKS = None


def load_chunks():
    global _CHUNKS
    if _CHUNKS is None:
        here = Path(__file__).resolve().parent
        _CHUNKS = json.loads((here / "chunks.json").read_text())
    return _CHUNKS


def _tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - STOPWORDS


def search_chunks(query, top_k=5, source=None, min_score=0.0):
    if not query or not query.strip():
        raise ValueError("query must not be empty")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    query_words = _tokens(query)
    if not query_words:
        return []
    phrase = " ".join(sorted(query_words))
    results = []
    for chunk in load_chunks():
        if source is not None and chunk["source"] != source:
            continue
        text = chunk["text"]
        words = re.findall(r"[a-z0-9]+", text.lower())
        present = query_words & set(words)
        keyword_score = len(present) / len(query_words)
        if keyword_score == 0:
            continue
        hits = sum(words.count(w) for w in present)
        tf = min(1.0, hits / max(1, len(words)) * 10)
        score = 0.7 * keyword_score + 0.3 * tf
        if phrase in text.lower():
            score = min(1.0, score + 0.1)
        if score < min_score:
            continue
        results.append({**chunk, "score": round(score, 3),
                        "keyword_score": round(keyword_score, 3),
                        "hybrid_score": round(score, 3)})
    results.sort(key=lambda r: r["hybrid_score"], reverse=True)
    return results[:top_k]


def _best_sentences(text, query_words, max_chars=MAX_QUOTE_CHARS):
    """Quote from the sentence that best matches the query onward.

    Opening boilerplate (titles, "This file exists so…") otherwise
    crowds out the passage that actually answers the question.
    """
    text = " ".join(text.split())
    text = re.sub(r"#+\s*", "", text)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if not sentences:
        return ""
    def overlap(s):
        words = set(re.findall(r"[a-z0-9]+", s.lower()))
        return len(query_words & words)
    best = max(range(len(sentences)), key=lambda i: (overlap(sentences[i]), -i))
    kept, length = [], 0
    for sentence in sentences[best:]:
        if kept and length + len(sentence) + 1 > max_chars:
            break
        kept.append(sentence)
        length += len(sentence) + 1
    out = " ".join(kept)
    return out if out else text[:max_chars].rstrip() + "…"


def ask(question, top_k=5):
    results = search_chunks(question, top_k=top_k)
    if not results or results[0]["hybrid_score"] < MIN_ANSWER_SCORE:
        return {"question": question, "answer": NO_RESULTS_ANSWER,
                "citations": [], "provider": "extractive (demo)"}
    used = results[:MAX_PASSAGES_IN_ANSWER]
    query_words = _tokens(question)
    parts = []
    citations = []
    for i, passage in enumerate(used, 1):
        parts.append(f"{_best_sentences(passage['text'], query_words)} [{i}]")
        citations.append({
            "number": i, "chunk_id": passage["chunk_id"],
            "source": passage["source"],
            "score": passage["hybrid_score"],
            "excerpt": passage["text"][:200],
        })
    return {"question": question, "answer": " ".join(parts),
            "citations": citations, "provider": "extractive (demo)"}


class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, OSError):
            self._send(400, {"error": "Send JSON: {\"question\": \"...\"}"})
            return
        question = (body.get("question") or "").strip()
        if not question:
            self._send(400, {"error": "question must not be empty"})
            return
        try:
            top_k = int(body.get("top_k") or 5)
        except (TypeError, ValueError):
            top_k = 5
        self._send(200, ask(question, top_k=top_k))

    def do_GET(self):
        qs = parse.parse_qs(parse.urlparse(self.path).query)
        question = qs.get("q", [""])[0].strip()
        if not question:
            self._send(400, {"error": "Add ?q=your+question, e.g. /api/ask?q=What+is+RAG%3F"})
            return
        self._send(200, ask(question))

    def _send(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass
