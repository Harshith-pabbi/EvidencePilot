import math
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from groq import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.config import get_cors_origins
from app.generation.answer import RAGEngine


PUBLIC_CHUNK_FIELDS = (
    "chunk_id",
    "source",
    "page",
    "text",
    "score",
    "retrieval_method",
    "reranker_score",
)


def _sanitize_float(value: Any) -> Any:
    if isinstance(value, bool):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _sanitize_chunk(chunk: Any) -> dict[str, Any]:
    if not isinstance(chunk, dict):
        return {}
    cleaned: dict[str, Any] = {}
    for field in PUBLIC_CHUNK_FIELDS:
        if field in chunk:
            value = chunk[field]
            if field in ("score", "reranker_score"):
                value = _sanitize_float(value)
            cleaned[field] = value
    return cleaned


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize the RAG engine once during application startup
    app.state.rag_engine = RAGEngine()
    print("EvidencePilot RAG engine initialized")

    yield

    print("EvidencePilot shutting down")


app = FastAPI(
    title="EvidencePilot",
    description="Evidence-grounded AI research assistant",
    version="1.0.0",
    lifespan=lifespan,
)

cors_origins = get_cors_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials="*" not in cors_origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError(
                "Question must contain at least 3 non-whitespace characters."
            )
        return cleaned


class CitationItem(BaseModel):
    source_index: int
    source: Any = "Unknown source"
    page: Optional[int] = None
    chunk_id: Optional[str] = None
    cited: Optional[bool] = None
    model_config = ConfigDict(extra="ignore")


class CitationValidation(BaseModel):
    valid: bool
    referenced_sources: list[int] = Field(default_factory=list)
    valid_sources: list[int] = Field(default_factory=list)
    invalid_sources: list[int] = Field(default_factory=list)
    unused_sources: list[int] = Field(default_factory=list)
    has_citations: bool
    model_config = ConfigDict(extra="ignore")


class GroundednessClaim(BaseModel):
    claim: Optional[str] = None
    citations: list[int] = Field(default_factory=list)
    verdict: Optional[str] = None
    reason: Optional[str] = None
    model_config = ConfigDict(extra="ignore")


class GroundednessInfo(BaseModel):
    claims: list[GroundednessClaim] = Field(default_factory=list)
    overall: Optional[str] = None
    summary: Optional[str] = None
    claim_count: Optional[int] = None
    supported_claim_count: Optional[int] = None
    supported_claim_ratio: Optional[float] = None
    deterministic_safeguard_applied: Optional[bool] = None
    deterministic_safeguard: Optional[str] = None
    model_config = ConfigDict(extra="ignore")

    @field_validator("supported_claim_ratio", mode="before")
    @classmethod
    def sanitize_ratio(cls, value: Any) -> Any:
        return _sanitize_float(value)


class RelevanceInfo(BaseModel):
    decision: str
    reason: str
    max_score: Optional[float] = None
    threshold: Optional[float] = None
    partial_evidence: Optional[bool] = None
    total_chunk_count: Optional[int] = None
    valid_score_count: Optional[int] = None
    relevant_chunk_count: Optional[int] = None
    missing_score_count: Optional[int] = None
    invalid_score_count: Optional[int] = None
    model_config = ConfigDict(extra="ignore")

    @field_validator("max_score", "threshold", mode="before")
    @classmethod
    def sanitize_scores(cls, value: Any) -> Any:
        return _sanitize_float(value)


class AskResponse(BaseModel):
    """Response payload for POST /ask including verification metadata."""

    answer: str
    citations: list[CitationItem] = Field(default_factory=list)
    cited_sources: list[CitationItem] = Field(default_factory=list)
    retrieved_chunks: list[dict[str, Any]] = Field(default_factory=list)
    citation_validation: Optional[CitationValidation] = None
    groundedness: Optional[GroundednessInfo] = None
    verification_status: Optional[str] = None
    regeneration_attempts: int = 0
    relevance: Optional[RelevanceInfo] = None


@app.get("/")
def root():
    return {
        "message": "EvidencePilot API is running",
        "docs": "/docs",
    }


@app.get("/health")
def health(http_request: Request):
    engine_ready = getattr(http_request.app.state, "rag_engine", None) is not None
    return {
        "status": "healthy",
        "engine_ready": engine_ready,
    }


@app.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest, http_request: Request):
    engine = getattr(http_request.app.state, "rag_engine", None)
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="RAG engine is not initialized.",
        )

    try:
        result = engine.answer(request.question)
        raw_chunks = result.get("retrieved_chunks") or []
        sanitized_chunks = [_sanitize_chunk(chunk) for chunk in raw_chunks]
        raw_citations = result.get("citations") or []
        raw_validation = result.get("citation_validation")
        raw_cited = result.get("cited_sources")

        if raw_cited is None and isinstance(raw_validation, dict):
            valid_indices = raw_validation.get("valid_sources")
            if valid_indices is None:
                citation_indices = {
                    item.get("source_index")
                    for item in raw_citations
                    if isinstance(item, dict)
                    and isinstance(item.get("source_index"), int)
                }
                valid_indices = [
                    idx
                    for idx in (raw_validation.get("referenced_sources") or [])
                    if idx in citation_indices
                ]
            valid_set = set(valid_indices)
            raw_citations = [
                {**item, "cited": item.get("source_index") in valid_set}
                if isinstance(item, dict) and item.get("cited") is None
                else item
                for item in raw_citations
            ]
            raw_cited = [
                item
                for item in raw_citations
                if isinstance(item, dict) and item.get("source_index") in valid_set
            ]

        return AskResponse(
            answer=result.get("answer", ""),
            citations=raw_citations,
            cited_sources=raw_cited or [],
            retrieved_chunks=sanitized_chunks,
            citation_validation=raw_validation,
            groundedness=result.get("groundedness"),
            verification_status=result.get("verification_status"),
            regeneration_attempts=int(result.get("regeneration_attempts") or 0),
            relevance=result.get("relevance"),
        )

    except HTTPException:
        raise
    except AuthenticationError as exc:
        print(f"LLM authentication error: {type(exc).__name__}")
        raise HTTPException(
            status_code=502,
            detail="LLM provider authentication failed. Check server API key configuration.",
        ) from exc
    except RateLimitError as exc:
        print(f"LLM rate limit error: {type(exc).__name__}")
        raise HTTPException(
            status_code=429,
            detail="LLM provider rate limit reached. Please try again shortly.",
        ) from exc
    except APITimeoutError as exc:
        print(f"LLM timeout error: {type(exc).__name__}")
        raise HTTPException(
            status_code=504,
            detail="LLM provider request timed out. Please try again.",
        ) from exc
    except APIConnectionError as exc:
        print(f"LLM connection error: {type(exc).__name__}")
        raise HTTPException(
            status_code=503,
            detail="LLM provider is temporarily unavailable. Please try again.",
        ) from exc
    except Exception as exc:
        print(f"Question processing error: {type(exc).__name__}")

        raise HTTPException(
            status_code=500,
            detail="Question processing failed. Check server logs.",
        ) from exc
