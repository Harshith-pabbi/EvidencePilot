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
DEFAULT_GROQ_MAX_RETRY_WAIT_SECONDS = 8.0
DEFAULT_MAX_UPLOAD_MB = 20
DEFAULT_MIN_RELEVANCE_SCORE = -5.0
DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


def _get_positive_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid {name} value {raw!r}: must be a positive number."
        ) from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(
            f"Invalid {name} value {raw!r}: must be a positive finite number."
        )
    return value


def get_groq_timeout_seconds() -> float:
    """Parse and validate GROQ_TIMEOUT_SECONDS from the environment."""
    return _get_positive_float_env(
        "GROQ_TIMEOUT_SECONDS", DEFAULT_GROQ_TIMEOUT_SECONDS
    )


def get_groq_max_retries() -> int:
    """Parse and validate GROQ_MAX_RETRIES (bounded 0..5)."""
    raw = os.getenv("GROQ_MAX_RETRIES")
    if raw is None or not raw.strip():
        return DEFAULT_GROQ_MAX_RETRIES
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid GROQ_MAX_RETRIES value {raw!r}: must be an integer."
        ) from exc
    if value < 0 or value > 5:
        raise ValueError(
            f"Invalid GROQ_MAX_RETRIES value {raw!r}: must be between 0 and 5."
        )
    return value


def get_groq_max_retry_wait_seconds() -> float:
    """Parse and validate GROQ_MAX_RETRY_WAIT_SECONDS."""
    return _get_positive_float_env(
        "GROQ_MAX_RETRY_WAIT_SECONDS", DEFAULT_GROQ_MAX_RETRY_WAIT_SECONDS
    )


def get_max_upload_bytes() -> int:
    """Parse and validate MAX_UPLOAD_MB and return limit in bytes."""
    mb = _get_positive_float_env("MAX_UPLOAD_MB", float(DEFAULT_MAX_UPLOAD_MB))
    return int(mb * 1024 * 1024)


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
