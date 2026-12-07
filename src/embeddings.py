"""Local embeddings with sentence-transformers.

Day 3: a thin wrapper around ``SentenceTransformer`` so the rest of the
code never touches the model directly. The model is loaded lazily and
cached — the first call downloads it (~90 MB) and takes a few seconds;
later calls in the same process reuse it. No paid API or LLM call.
"""

from __future__ import annotations

import os

# Hugging Face's XET download path is blocked in some environments
# (403 on the xet-read-token endpoint); plain HTTP downloads work, so
# disable XET before sentence-transformers is imported.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

_MODEL = None

# Small, fast model: 384-dimensional embeddings, good enough for
# retrieval over short document chunks. Keep in sync with config.
DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384


def get_model(model_name: str = DEFAULT_MODEL_NAME):
    """Load (once) and return the embedding model."""
    global _MODEL
    if _MODEL is None or getattr(_MODEL, "_model_name", None) != model_name:
        from sentence_transformers import SentenceTransformer

        _MODEL = SentenceTransformer(model_name)
        _MODEL._model_name = model_name  # type: ignore[attr-defined]
    return _MODEL


def embed_texts(texts: list[str], model_name: str = DEFAULT_MODEL_NAME) -> list[list[float]]:
    """Embed a list of texts.

    Returns a list of embedding vectors (one per input text), each of
    length ``EMBEDDING_DIMENSION``. Vectors are L2-normalised, so
    cosine similarity and Euclidean distance rank results the same way.
    An empty input list returns ``[]`` without loading the model.
    """
    if not texts:
        return []
    model = get_model(model_name)
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return [[float(v) for v in vec] for vec in vectors]


def embed_query(query: str, model_name: str = DEFAULT_MODEL_NAME) -> list[float]:
    """Embed a single query string. Raises ValueError on empty input."""
    if not query or not query.strip():
        raise ValueError("query must not be empty")
    return embed_texts([query], model_name=model_name)[0]
