"""Centralized configuration constants and validated environment helpers."""

import math
import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent

load_dotenv(PROJECT_ROOT / ".env")

UPLOAD_DIR = BACKEND_DIR / "data" / "uploads"
PROCESSED_DATA_DIR = BACKEND_DIR / "data" / "processed"
CHUNKS_FILE = PROCESSED_DATA_DIR / "chunks.json"
INDEX_FILE = PROCESSED_DATA_DIR / "faiss.index"
METADATA_FILE = PROCESSED_DATA_DIR / "metadata.json"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_GROQ_TIMEOUT_SECONDS = 30.0
DEFAULT_GROQ_MAX_RETRIES = 1
DEFAULT_MIN_RELEVANCE_SCORE = -5.0
DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


def get_groq_timeout_seconds() -> float:
    """Parse and validate GROQ_TIMEOUT_SECONDS from the environment."""
    raw = os.getenv("GROQ_TIMEOUT_SECONDS")
    if raw is None or not raw.strip():
        return DEFAULT_GROQ_TIMEOUT_SECONDS
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid GROQ_TIMEOUT_SECONDS value {raw!r}: must be a positive number."
        ) from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(
            f"Invalid GROQ_TIMEOUT_SECONDS value {raw!r}: must be a positive finite number."
        )
    return value


def get_min_relevance_score() -> float:
    """Parse and validate MIN_RELEVANCE_SCORE from the environment."""
    raw = os.getenv("MIN_RELEVANCE_SCORE")
    if raw is None or not raw.strip():
        return DEFAULT_MIN_RELEVANCE_SCORE
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid MIN_RELEVANCE_SCORE value {raw!r}: must be a finite number."
        ) from exc
    if not math.isfinite(value):
        raise ValueError(
            f"Invalid MIN_RELEVANCE_SCORE value {raw!r}: must be finite."
        )
    return value


def get_cors_origins() -> list[str]:
    """Parse comma-separated CORS_ORIGINS from the environment."""
    raw = os.getenv("CORS_ORIGINS", "")
    if not raw.strip():
        return list(DEFAULT_CORS_ORIGINS)
    origins = [
        origin.strip().rstrip("/")
        for origin in raw.split(",")
        if origin.strip()
    ]
    return origins or list(DEFAULT_CORS_ORIGINS)
