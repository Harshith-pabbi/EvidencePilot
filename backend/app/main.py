
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from app.generation.answer import RAGEngine


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize the RAG engine once at application startup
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


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)


class AskResponse(BaseModel):
    answer: str
    citations: list
    retrieved_chunks: list


@app.get("/")
def root():
    return {
        "message": "EvidencePilot API is running",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest, http_request: Request):
    try:
        engine = http_request.app.state.rag_engine
        result = engine.answer(request.question)

        return AskResponse(
            answer=result["answer"],
            citations=result["citations"],
            retrieved_chunks=result["retrieved_chunks"],
        )

    except Exception as exc:
        print(f"Question processing error: {exc}")
        raise HTTPException(
            status_code=500,
            detail="Question processing failed. Check server logs.",
        ) from exc
