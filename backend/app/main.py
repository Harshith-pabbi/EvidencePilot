import math
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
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
    model_config = ConfigDict(extra="ignore")


class CitationValidation(BaseModel):
    valid: bool
    referenced_sources: list[int] = Field(default_factory=list)
    invalid_sources: list[int] = Field(default_factory=list)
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

        return AskResponse(
            answer=result.get("answer", ""),
            citations=result.get("citations") or [],
            retrieved_chunks=sanitized_chunks,
            citation_validation=result.get("citation_validation"),
            groundedness=result.get("groundedness"),
            verification_status=result.get("verification_status"),
            regeneration_attempts=int(result.get("regeneration_attempts") or 0),
            relevance=result.get("relevance"),
        )

    except HTTPException:
        raise
    except Exception as exc:
        print(f"Question processing error: {exc}")

        raise HTTPException(
            status_code=500,
            detail="Question processing failed. Check server logs.",
        ) from exc
