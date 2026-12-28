# EvidencePilot
### Evidence-grounded RAG application with fail-closed relevance gating, citation validation, and full-stack verification

EvidencePilot is a full-stack Retrieval-Augmented Generation (RAG) application that answers questions over indexed PDF documents with inline citations, groundedness checks, and relevance-aware abstention.

> **Core reliability principle:** When indexed evidence is missing, unverifiable, or irrelevant, the system fails closed and abstains instead of fabricating an answer.

---

## Features

- **PDF Ingestion & Chunking** — Extracts text page-by-page (`pypdf`), splits into overlapping sentence-aware chunks, and preserves source/page/chunk metadata.
- **Hybrid Retrieval** — Combines dense vector search (`FAISS` + `sentence-transformers/all-MiniLM-L6-v2`) with sparse keyword search (`BM25Okapi`) via Reciprocal Rank Fusion (RRF).
- **Cross-Encoder Reranking** — Reranks candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2` while preserving top hybrid candidates.
- **Fail-Closed Relevance Gate** — Rejects empty retrieval results, missing/non-finite/non-numeric/boolean reranker scores, and batches whose maximum score is `<= MIN_RELEVANCE_SCORE` (default `-5.0`). Marks mixed relevant/irrelevant batches as `partial_evidence` and instructs the generator to state limitations.
- **Controlled Retrieval Error Handling** — Returns a safe `retrieval_failure` abstention payload if retrieval or reranking raises an exception.
- **Grounded Generation & Verification** — Uses Groq LLM generation (explicit timeout + bounded retries) with inline citation validation (`[Source N]` and compact `[N]` forms), LLM-based claim groundedness evaluation, at most one corrective regeneration selected by `candidate_selection`, and a narrow deterministic safeguard for a known label-smoothing/perplexity polarity reversal.
- **Structured Verification API** — FastAPI `/ask` endpoint exposes answer, `cited_sources`, backward-compatible `citations` (with `cited` flags), sanitized `retrieved_chunks`, `citation_validation` (`valid_sources`, `invalid_sources`, `unused_sources`), `groundedness`, `verification_status`, `regeneration_attempts`, and `relevance`. Maps Groq provider errors cleanly to HTTP `429`/`502`/`503`/`504` without exposing secrets.
- **Connected React Frontend** — Vite + React interface displays answers, verification status badges, groundedness summaries, relevance scores, **`Cited Sources`** distinctly from **`Retrieved evidence`** (with `Cited` / `Not cited` passage tags), loading/error states, retry/clear controls, and duplicate-submit protection.

---

## Architecture

```mermaid
flowchart TD
    A["PDF Documents"] --> B["Parser & Chunker"]
    B --> C["Embeddings (MiniLM-L6-v2)"]
    B --> D["Metadata / Chunks JSON"]
    C --> E["FAISS Vector Index"]
    E --> F["Hybrid Retriever (Dense + BM25 + RRF)"]
    D --> F
    F --> G["Cross-Encoder Reranker"]
    G --> H{"Fail-Closed Relevance Gate"}
    H -- "Empty / Missing / Invalid / <= Threshold" --> I["Abstain with metadata"]
    H -- "Valid score > Threshold" --> J["Build cited context (+ partial note if mixed)"]
    J --> K["Groq LLM Generation"]
    K --> L["Citation Validation & Groundedness Eval"]
    L -- "Needs correction (max 1 retry)" --> M["Regenerate & Select Better Candidate"]
    M --> N["Deterministic Polarity Safeguard"]
    L -- "OK" --> N
    N --> O["FastAPI AskResponse"]
    I --> O
    O --> P["React + Vite Frontend"]
```

---

## Technology Stack

| Layer | Technology |
|---|---|
| Backend API | Python 3.11, FastAPI, Uvicorn, Pydantic v2 |
| Vector Store | FAISS (`faiss-cpu`) |
| Embeddings | Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2`) |
| Sparse Retrieval | `rank-bm25` (`BM25Okapi`) with Reciprocal Rank Fusion |
| Reranking | Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) |
| LLM Provider | Groq API (`llama-3.3-70b-versatile` default; overridable via `GROQ_MODEL`) |
| PDF Extraction | `pypdf` |
| Frontend | React 19, Vite 8, `lucide-react` |
| Testing | Python `unittest` (backend), Node built-in `node:test` (frontend API client) |

---

## Repository Structure

```text
EvidencePilot/
├── backend/
│   ├── app/
│   │   ├── core/
│   │   │   └── config.py               # Centralized paths and validated env helpers
│   │   ├── ingestion/
│   │   │   ├── parser.py               # PDF page extraction
│   │   │   ├── chunker.py              # Sentence-aware overlapping chunker
│   │   │   └── run.py                  # Ingestion entry point
│   │   ├── retrieval/
│   │   │   ├── vector_store.py         # Embedding & FAISS index build/load/search
│   │   │   ├── hybrid_search.py        # Dense + BM25 + RRF retriever
│   │   │   └── reranker.py             # Cross-encoder reranker
│   │   ├── generation/
│   │   │   ├── answer.py               # RAGEngine, fail-closed gate, verification
│   │   │   ├── candidate_selection.py  # Quality comparison for retry selection
│   │   │   └── polarity_guard.py       # Label-smoothing polarity regression guard
│   │   └── main.py                     # FastAPI app, CORS, Pydantic response models
│   ├── data/
│   │   ├── uploads/                    # Source PDFs
│   │   ├── processed/                  # chunks.json, faiss.index, metadata.json
│   │   ├── evaluation/                 # Historical & expanded 50-query eval sets
│   │   └── retrieval_eval.json         # 5-query baseline retrieval eval set
│   ├── tests/
│   │   ├── test_citations.py           # 12 citation parsing & consistency tests
│   │   ├── test_relevance_gate.py      # 14 offline fail-closed gate tests
│   │   ├── test_api.py                 # 10 FastAPI & provider error tests
│   │   ├── test_answer_polarity_integration.py
│   │   ├── test_candidate_selection_offline.py
│   │   ├── test_polarity_guard.py
│   │   ├── test_q19_fixture.py
│   │   ├── evaluate_retrieval.py       # 5-query baseline script
│   │   └── evaluate_expanded.py        # 50-query retrieval & abstention script
│   └── Dockerfile                      # Production backend container (with HEALTHCHECK)
├── frontend/
│   ├── src/
│   │   ├── api/
│   │   │   ├── citations.js            # Cited vs uncited source view helper
│   │   │   ├── citations.test.js       # 4 citation derivation tests
│   │   │   ├── client.js               # Fetch wrapper, error mapping, timeout
│   │   │   └── client.test.js          # 6 Node API client unit tests
│   │   ├── components/
│   │   │   └── AssistantResponse.jsx   # Answer, badges, citations, evidence drawer
│   │   ├── App.jsx
│   │   ├── App.css
│   │   └── main.jsx
│   ├── .env.example                    # VITE_API_URL template
│   ├── vercel.json                     # SPA rewrite config
│   └── package.json
├── .dockerignore
├── .env.example                        # Backend env template (no real secrets)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Prerequisites

- Python 3.11+
- Node.js 20+ and npm
- A valid Groq API key (`GROQ_API_KEY`) for live answer generation

---

## Setup & Configuration

### 1. Clone the repository

```powershell
git clone https://github.com/Harshith-pabbi/EvidencePilot.git
cd EvidencePilot
```

### 2. Backend environment setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` at the project root and fill in your key:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
MIN_RELEVANCE_SCORE=-5.0
```

Optionally copy `frontend/.env.example` to `frontend/.env`:

```env
VITE_API_URL=http://127.0.0.1:8000
```

> Never commit `.env` files or API keys.

### 4. (Optional) Rebuild the document index

The repository already includes an indexed Transformer paper (`1706.03762v7.pdf`) under `backend/data/processed/`. To rebuild from PDFs in `backend/data/uploads/`:

```powershell
cd backend
$env:PYTHONPATH = "."
..\.venv\Scripts\python.exe -m app.ingestion.run
..\.venv\Scripts\python.exe -m app.retrieval.vector_store
```

### 5. Frontend setup

```powershell
cd frontend
npm install
```

---

## Running Locally

Start the **backend** from `backend/`:

```powershell
cd backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Start the **frontend** from `frontend/` in a second terminal:

```powershell
cd frontend
npm run dev
```

Open `http://localhost:5173` in your browser. Interactive API docs are at `http://127.0.0.1:8000/docs`.

---

## API Documentation

### `GET /health`
Returns server and engine initialization status.

```json
{
  "status": "healthy",
  "engine_ready": true
}
```

### `POST /ask`

**Request**
```json
{
  "question": "Why does the Transformer use positional encoding?"
}
```
Validation rules: trimmed question length must be between 3 and 2000 characters (empty/whitespace-only requests return HTTP `422`).

**Response (`AskResponse`)**
```json
{
  "answer": "...",
  "citations": [
    {
      "source_index": 1,
      "source": "1706.03762v7.pdf",
      "page": 6,
      "chunk_id": "chunk_16",
      "cited": true
    }
  ],
  "cited_sources": [
    {
      "source_index": 1,
      "source": "1706.03762v7.pdf",
      "page": 6,
      "chunk_id": "chunk_16",
      "cited": true
    }
  ],
  "retrieved_chunks": [
    {
      "chunk_id": "chunk_16",
      "source": "1706.03762v7.pdf",
      "page": 6,
      "text": "...",
      "score": 0.032,
      "retrieval_method": "hybrid_rrf",
      "reranker_score": 4.25
    }
  ],
  "citation_validation": {
    "valid": true,
    "referenced_sources": [1],
    "valid_sources": [1],
    "invalid_sources": [],
    "unused_sources": [2, 3, 4, 5],
    "has_citations": true
  },
  "groundedness": {
    "claims": [],
    "overall": "supported",
    "summary": "...",
    "claim_count": 1,
    "supported_claim_count": 1,
    "supported_claim_ratio": 1.0
  },
  "verification_status": "judge_passed",
  "regeneration_attempts": 0,
  "relevance": {
    "decision": "continue",
    "reason": "potentially_relevant_evidence",
    "max_score": 4.25,
    "threshold": -5.0,
    "partial_evidence": false,
    "total_chunk_count": 5,
    "valid_score_count": 5,
    "relevant_chunk_count": 5,
    "missing_score_count": 0,
    "invalid_score_count": 0
  }
}
```

Possible `verification_status` values: `judge_passed`, `deterministic_safeguard_applied`, `grounded_abstention`, `insufficient_relevance`, `no_evidence`, `invalid_relevance_scores`, `retrieval_failure`, `judge_failed`, `citation_failure`.

Error codes: `422` (validation failure), `429` (LLM rate limit), `502` (LLM authentication failure), `503` (engine not initialized or LLM connection unavailable), `504` (LLM timeout), `500` (sanitized server error without secret leakage).

---

## Testing

### Backend (offline regression suite)
Run from `backend/` using the project `.venv` (uses stdlib `unittest`; `HF_HUB_OFFLINE=1` avoids network checks when models are cached):

```powershell
cd backend
$env:PYTHONPATH = "."
$env:HF_HUB_OFFLINE = "1"
..\.venv\Scripts\python.exe -m unittest tests/test_citations.py tests/test_relevance_gate.py tests/test_api.py -v
..\.venv\Scripts\python.exe tests/test_answer_polarity_integration.py
..\.venv\Scripts\python.exe tests/test_candidate_selection_offline.py
..\.venv\Scripts\python.exe tests/test_polarity_guard.py
..\.venv\Scripts\python.exe tests/test_q19_fixture.py
```

Latest verified results:
- `test_citations.py`: **12/12 passed**
- `test_relevance_gate.py`: **14/14 passed**
- `test_api.py`: **10/10 passed**
- Offline polarity integration, candidate selection, polarity guard, and Q19 fixture: **all passed**

### Frontend

```powershell
cd frontend
node --test src/api/client.test.js src/api/citations.test.js
npm run lint
npm run build
```

Latest verified results:
- `client.test.js` + `citations.test.js`: **10/10 passed**
- `npm run lint`: **0 errors, 0 warnings**
- `npm audit --omit=dev`: **0 vulnerabilities**
- `npm run build`: **succeeded** (`dist/`, `"Cited Sources"` confirmed in bundle)

---

## Evaluation Methodology & Results

### 5-Query Baseline (`backend/data/retrieval_eval.json`)

| Metric | Earlier Snapshot | Current Run |
|---|---:|---:|
| Recall@5 | 0.833 | **1.000** |
| Precision@5 | — | **0.440** |
| MRR | 0.750 | **0.900** |
| nDCG@5 | — | **0.907** |

### 50-Query Expanded Evaluation (`backend/data/evaluation/expanded_eval_dataset.json`)

Run via `backend/tests/evaluate_expanded.py` (40 in-domain queries across `direct_factual`, `conceptual`, `multi_part`, `multi_passage`, and `ambiguous` categories + 10 out-of-domain abstention queries, `top_k=5`, `candidate_k=15`, `MIN_RELEVANCE_SCORE=-5.0`):

| Metric | Result |
|---|---:|
| Mean Recall@5 (40 answerable) | **0.8992** |
| Mean Precision@5 (40 answerable) | **0.3250** |
| MRR (40 answerable) | **0.8821** |
| Mean nDCG@5 (40 answerable) | **0.8543** |
| In-domain gate pass rate | **1.000 (40/40)** (max scores `-1.79` to `+9.50`) |
| Out-of-domain abstention rate | **1.000 (10/10)** (max scores `-11.21` to `-10.20`) |

| Category | Count | Recall@5 | Precision@5 | MRR | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| `ambiguous` | 3 | 0.8333 | 0.4000 | 0.7778 | 0.7689 |
| `conceptual` | 15 | 0.8667 | 0.3067 | 0.9333 | 0.8788 |
| `direct_factual` | 15 | 0.9333 | 0.2533 | 0.8300 | 0.8392 |
| `multi_part` | 2 | 1.0000 | 0.2000 | 0.7500 | 0.8155 |
| `multi_passage` | 5 | 0.8933 | 0.6000 | 1.0000 | 0.8933 |

Note: All 40 answerable queries are grounded in the single indexed Transformer paper (`1706.03762v7.pdf`, 44 chunks). Expand to multi-document corpora with independent human judgments before treating these scores as general production benchmarks.

---

## Deployment Preparation

This repository is prepared for deployment (not yet deployed to a live cloud URL):

- **Backend container:** `backend/Dockerfile` runs `uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}` without `--reload`, sets `HF_HOME=/app/.cache/huggingface`, and includes a `/health` `HEALTHCHECK`. Build from repo root:
  ```bash
  docker build -f backend/Dockerfile -t evidencepilot-backend .
  docker run -p 8000:8000 -e GROQ_API_KEY=... -e CORS_ORIGINS=https://your-frontend.example.com evidencepilot-backend
  ```
- **Persistence:** Ensure `backend/data/processed/` (FAISS index, `chunks.json`, `metadata.json`) is persisted or rebuilt during deployment.
- **Model loading:** First startup downloads `all-MiniLM-L6-v2` and `ms-marco-MiniLM-L-6-v2` unless pre-cached in the container/volume.
- **Frontend static build:** Set `VITE_API_URL` to your deployed backend URL and run `npm run build` inside `frontend/`. `frontend/vercel.json` configures SPA rewrites.

---

## Known Limitations

- **Document upload API is not implemented:** PDF ingestion and FAISS indexing run via offline CLI (`app.ingestion.run` and `app.retrieval.vector_store`).
- **Single-document corpus:** The indexed corpus and 50-query evaluation set currently use only `1706.03762v7.pdf` (44 chunks); multi-document evaluation with independent human relevance judgments is still needed.
- **Legacy dataset note:** In the historical `backend/tests/evaluation_dataset.json`, `Q19`'s `expected_answer` text reverses the paper's label-smoothing perplexity finding and points to `chunk_23` instead of `chunk_24`. The historical file is preserved untouched; use `backend/data/evaluation/expanded_eval_dataset.json` for updated retrieval evaluation.
- **Bibliography numbers vs. citation markers:** If an answer quotes an in-text paper bibliography number (e.g., `[36]`), numeric citation parsing flags it as an out-of-range marker in `invalid_sources`.
- **Container memory & storage:** Running PyTorch + Sentence Transformers + Cross-Encoder + FAISS requires **≥2 GB RAM** and persistent storage (or index rebuild) for `backend/data/processed/`.
- **Optional test dependency:** `pytest` is not installed in the root `.venv`; backend tests run via stdlib `unittest`.
- **Cloud deployment pending:** Deployment files (`backend/Dockerfile`, `.dockerignore`, `frontend/vercel.json`) are prepared, but neither frontend nor backend has been deployed to a live cloud URL yet.

---

## Author

**Harshith Pabbi**
