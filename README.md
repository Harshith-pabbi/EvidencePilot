# EvidencePilot

**Evidence-grounded Retrieval-Augmented Generation with relevance-aware abstention, citation checks, and answer safeguards.**

EvidencePilot is a Python/FastAPI RAG application built to reduce unsupported answers. It ingests PDF documents, chunks their text, creates dense vector indexes, retrieves and reranks candidate passages, and uses a Groq-hosted LLM to generate answers grounded in retrieved evidence.

The system also experiments with answer validation and retrieval evaluation. It is a portfolio/research prototype, not a production-ready or independently validated fact-checking service.

## Why this project?

A conventional RAG demo often stops after retrieving passages and prompting an LLM. EvidencePilot explores an additional reliability question:

> What should the application do when the retrieved evidence is clearly irrelevant or does not support an answer?

The current implementation includes a provisional relevance gate, citation-index validation, LLM-based groundedness evaluation, and safeguards for selected answer-rewriting failure modes.

## Features implemented

- PDF text extraction and configurable text chunking.
- Dense embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
- FAISS vector indexing.
- Hybrid retrieval and cross-encoder reranking.
- Relevance-aware abstention when available reranker scores indicate clearly irrelevant evidence.
- Groq LLM answer generation with inline source markers.
- Citation-index validation and groundedness checks.
- Candidate-answer selection and a polarity safeguard for a label-smoothing/perplexity regression case.
- Retrieval evaluation scripts for Recall@K, Hit Rate@K, MRR, nDCG@K, and retrieval latency.
- LLM-as-judge answer evaluation with checkpointing and rate-limit retries.

## Architecture

```mermaid
flowchart TD
    A[PDF document] --> B[Text extraction]
    B --> C[Chunking and metadata]
    C --> D[Sentence Transformer embeddings]
    D --> E[FAISS index]
    C --> F[Chunk metadata store]
    E --> G[Hybrid retrieval]
    F --> G
    G --> H[Cross-encoder reranking]
    H --> I{Relevance gate}
    I -->|Clearly irrelevant| J[Abstain]
    I -->|Potentially relevant| K[Build cited context]
    K --> L[Groq LLM]
    L --> M[Citation and groundedness checks]
    M --> N[Answer with citations]
    M --> O[Candidate correction / safeguard]
    O --> N
    P[FastAPI /ask] --> G
```

### Request flow

1. The client sends a question to `POST /ask`.
2. The retriever gathers candidate passages from the local corpus.
3. A cross-encoder reranks the candidates.
4. The relevance gate rejects clearly low-relevance evidence when score metadata is available.
5. The model generates an answer from the selected context.
6. Citation and groundedness checks run before the API returns the answer and retrieved passages.

### Important behavior and limitations

- The current relevance threshold is `-5.0` and is explicitly provisional. Reranker scores are model-specific; this threshold must be calibrated on a larger, labeled dataset before making reliability claims.
- If reranker score metadata is unavailable, the current relevance gate fails open and continues. This is a known limitation.
- A citation marker being syntactically valid does not prove that the cited passage entails the claim.
- LLM-as-judge outputs are estimates, not ground truth. Human review is needed.
- The project has been evaluated primarily against a small corpus and a limited question set. Do not interpret its metrics as broad benchmark performance.

## Technology

| Area | Technology |
|---|---|
| Language | Python |
| API | FastAPI, Uvicorn |
| PDF ingestion | pypdf |
| Embeddings | Sentence Transformers |
| Vector index | FAISS |
| Numerical processing | NumPy |
| Retrieval | Project hybrid retriever |
| Reranking | Cross-encoder |
| Generation | Groq API |
| Evaluation | Custom retrieval metrics and LLM-as-judge scripts |

## Repository layout

```text
EvidencePilot/
├── backend/
│   ├── app/
│   │   ├── core/
│   │   ├── evaluation/
│   │   ├── generation/
│   │   ├── ingestion/
│   │   ├── retrieval/
│   │   └── main.py
│   ├── data/
│   │   ├── evaluation/
│   │   ├── processed/
│   │   └── uploads/
│   ├── tests/
│   └── diagnostic_relevance.py
├── data/
│   └── answer_quality_eval.json
├── requirements.txt
└── README.md
```

Generated indexes and evaluation outputs are stored under `backend/data/`. The repository currently includes some generated artifacts to support reproducibility; these are not source code.

## Setup (Windows PowerShell)

### 1. Clone and create a virtual environment

```powershell
git clone https://github.com/Harshith-pabbi/EvidencePilot.git
cd EvidencePilot

python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

Run this command from the repository root (the folder containing `requirements.txt`):

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The dependency list includes the Groq SDK required by the current implementation. Model and package availability can change; if installation fails, check the package's supported Python version and the error before changing pinned dependencies.

### 3. Configure the API key

Copy the example environment file and add your own Groq key:

```powershell
Copy-Item .env.example .env
```

Set `GROQ_API_KEY` in `.env`. Keep this file private and never commit a real key.

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=llama-3.3-70b-versatile
```

### 4. Add a PDF and build the local index

Place a PDF you are permitted to process in `backend/data/uploads/`. Then:

```powershell
cd backend
python -m app.ingestion.run
python -m app.retrieval.vector_store
```

The ingestion script processes the first PDF found in `backend/data/uploads/`, writes chunks to `backend/data/processed/chunks.json`, and the vector-store module builds the FAISS index and metadata files.

The repository contains an example research-paper PDF and generated index artifacts, but rebuilding the index is the reproducible path for a new document.

### 5. Start the API

Remain in the `backend` directory:

```powershell
python -m uvicorn app.main:app --reload
```

- API root: http://127.0.0.1:8000/
- Health check: http://127.0.0.1:8000/health
- Interactive API docs: http://127.0.0.1:8000/docs

### 6. Ask a question

Use Swagger UI at `/docs`, or send a request:

```powershell
$body = @{ question = "What is the purpose of multi-head attention?" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/ask" -Method Post -ContentType "application/json" -Body $body
```

The response includes the generated answer, citations, and retrieved chunks.

## Evaluation and tests

Run commands from `backend/` with the virtual environment active.

### Retrieval metrics

```powershell
python -m app.evaluation.evaluate_metrics
```

This script reports Recall@5, Hit Rate@5, MRR, nDCG@5, and retrieval latency for answerable questions in `backend/tests/evaluation_dataset.json`. Unanswerable examples are excluded from retrieval ranking metrics.

### Answer-quality evaluation

```powershell
python -m app.evaluation.evaluate_answers
```

This calls the Groq API for generation and LLM-as-judge evaluation. It can incur API usage, is subject to provider rate limits, and writes checkpointed results under `backend/data/evaluation/`.

### Focused relevance-gate tests

```powershell
python -m unittest tests.test_relevance_gate -v
```

The committed relevance-gate unit tests cover relevant evidence, clearly irrelevant evidence, a borderline score, missing score metadata, and empty retrieval results.

Other scripts under `backend/tests/` and `backend/app/evaluation/` are experiments, diagnostics, or integration checks; they should not all be interpreted as a single fully automated test suite.

## Recorded evaluation snapshot

A previously recorded retrieval run reported:

| Metric | Recorded result |
|---|---:|
| Mean Recall@5 | 0.833 |
| MRR | 0.750 |

These are historical results from the project's earlier evaluation run, not a fresh benchmark reproduced by this README. The evaluation corpus is small, so these figures should be presented with that qualification.

## Screenshots and demo

The repository currently exposes a FastAPI API and Swagger UI. It does not contain a committed React frontend or product dashboard. Add screenshots of the actual running Swagger/API workflow here when available; do not use mockups as evidence of implemented functionality.

## Known limitations and next steps

- Calibrate the relevance threshold using a larger, manually labeled dataset.
- Reconsider fail-open behavior when reranker scores are missing.
- Expand answerable and unanswerable evaluation cases across multiple documents and domains.
- Validate citation entailment, not only citation syntax and index range.
- Compare retrieval and reranking strategies with consistent datasets and reported baselines.
- Add CI, dependency reproducibility, structured logging, latency/cost tracking, and deployment hardening.
- Add a user-facing frontend only when it is implemented and tested.

## Author

**Harshith Pabbi**  
Aspiring AI Engineer | RAG Systems | LLM Applications | Retrieval Evaluation

- GitHub: https://github.com/Harshith-pabbi
- Repository: https://github.com/Harshith-pabbi/EvidencePilot

**Project status:** Working RAG/API prototype with retrieval evaluation and experimental answer safeguards. Broader validation and production hardening remain ongoing.
