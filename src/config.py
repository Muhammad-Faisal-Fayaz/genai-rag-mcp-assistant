"""Configuration for the RAG assistant.

Day 1: paths and chunking settings. Day 3 adds embedding / vector-store
settings. Day 5 adds the chat API settings; the LLM provider
interface lives in ``src.llm``.
"""

from pathlib import Path

# Project root: the directory containing src/, data/, tests/.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DB_DIR = DATA_DIR / "chroma_db"

# Chunking (characters, not tokens — simple and dependency-free for Day 1).
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Embeddings + vector store (Day 3). all-MiniLM-L6-v2 produces
# 384-dimensional vectors; keep the dimension in sync with
# src/embeddings.py (EMBEDDING_DIMENSION).
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384
COLLECTION_NAME = "documents"

# Retrieval (Day 4): how many chunks a search returns by default, and
# how much word overlap counts in the hybrid ranking (0-1).
DEFAULT_TOP_K = 5
KEYWORD_WEIGHT = 0.3

# Chat API (Day 5): where ``python -m src.api`` listens.
API_HOST = "127.0.0.1"
API_PORT = 8000

# Answer quality (Day 6): the relevance gate. ``POST /ask`` refuses
# (with the honest "couldn't find anything" answer) when the best
# retrieved passage scores below this hybrid score, even if retrieval
# returned something. Measured on the 6 sample chunks (Day 6):
# real questions score 0.403 ("What happens during ingestion?") to
# 0.743 ("What is Retrieval-Augmented Generation?"), while clearly
# irrelevant questions score 0.000-0.072 ("What is the capital of
# France?" 0.000, "Who won the football match last night?" 0.072).
# 0.30 sits between the two groups with room on both sides.
MIN_ANSWER_SCORE = 0.30

# File types the ingester accepts.
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}
