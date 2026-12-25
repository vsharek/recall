"""
config.py - every setting for Nov AI Assistant lives here.

Values come from environment variables (or the .env file) so you can change
them without editing code. Each one has a sensible default for the classroom.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Folder that contains this file = the project root.
BASE_DIR = Path(__file__).resolve().parent

# Read .env if it exists (it is optional).
load_dotenv(BASE_DIR / ".env")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


# ---------- Ollama (the AI runtime) ----------
# Ollama listens on localhost only. Never change this to a public address.
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3:1.7b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
# Qwen3 can "think out loud" before answering. Off = faster, cleaner answers.
MODEL_THINKING = os.getenv("MODEL_THINKING", "false").lower() == "true"
REQUEST_TIMEOUT = _int("REQUEST_TIMEOUT", 300)  # seconds

# ---------- Documents / RAG ----------
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma_db"
LOG_DIR = BASE_DIR / "logs"
COLLECTION_NAME = "nov_documents"

MAX_UPLOAD_MB = _int("MAX_UPLOAD_MB", 20)
CHUNK_SIZE = _int("CHUNK_SIZE", 900)        # characters per chunk
CHUNK_OVERLAP = _int("CHUNK_OVERLAP", 150)  # characters shared by neighbouring chunks
TOP_K = _int("TOP_K", 4)                    # how many chunks to give the model
# Cosine distance: 0 = identical meaning, 2 = opposite. Chunks further away than
# this are treated as "not relevant" and are NOT shown to the model.
MAX_DISTANCE = _float("MAX_DISTANCE", 0.45)

# Make sure the data folders exist.
for _d in (UPLOAD_DIR, CHROMA_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)
