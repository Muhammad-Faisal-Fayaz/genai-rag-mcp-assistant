"""Configuration for the RAG assistant.

Day 1: paths and chunking settings only. Embedding / LLM settings arrive
with the retrieval and chat days.
"""

from pathlib import Path

# Project root: the directory containing src/, data/, tests/.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DB_DIR = DATA_DIR / "chroma_db"

# Chunking (characters, not tokens — simple and dependency-free for Day 1).
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# File types the ingester accepts.
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}
