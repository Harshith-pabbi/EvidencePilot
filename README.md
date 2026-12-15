# EvidencePilot
### Evidence-grounded RAG with relevance-aware abstention, citation validation, and answer safeguards

EvidencePilot is a Retrieval-Augmented Generation (RAG) system built around a practical reliability goal:

> **When indexed evidence is weak or irrelevant, the system should abstain instead of confidently inventing an answer.**

It retrieves passages from a document collection, ranks candidate evidence, applies a relevance gate, generates an answer with an LLM, and validates grounding and citations.

---

## ✨ Highlights

- **Hybrid retrieval** gathers candidate passages.
- **Cross-encoder reranking** refines retrieval ordering.
- **Relevance-aware abstention** rejects clearly irrelevant evidence before generation.
- **Grounded answer generation** uses retrieved context.
- **Citation validation** checks citation markers and source-index validity.
- **Answer safeguards** include groundedness checks, candidate selection, and a polarity safeguard for a known label-smoothing/perplexity conflict.
- **Retrieval experiments** compare chunk sizes and overlaps.
- **Evaluation metrics** include Recall@5 and Mean Reciprocal Rank (MRR).

---

## 🧭 System Architecture

```mermaid
flowchart TD
    A[Source document / PDF] --> B[Text extraction]
    B --> C[Chunking]
    C --> D[Embedding model]
    C --> E[Chunk metadata]
    D --> F[FAISS vector index]
    E --> G[Retrieval corpus]
    F --> H[Hybrid Retriever]
    G --> H
    H --> I[Candidate passages]
    I --> J[Cross-Encoder Reranker]
    J --> K{Relevance Gate}
    K -- Clearly irrelevant --> L[Abstain: insufficient evidence]
    K -- Potentially relevant --> M[Build cited context]
    M --> N[Groq LLM]
    N --> O[Answer validation]
    O --> P[Grounded answer + citations]
    O --> Q[Verification / correction path]
    Q --> P
```

### Request-time flow

1. User submits a question.
2. Hybrid retrieval gathers candidate passages.
3. Cross-encoder reranking orders candidates.
4. The relevance gate examines available reranker scores.
5. Clearly low-relevance evidence triggers abstention.
6. Potentially relevant evidence is assembled into context.
7. The LLM generates an answer.
8. Citation and answer checks run before returning the result.

---

## 🔁 Relevance Gate & Abstention

```mermaid
flowchart TD
    A[Top retrieved and reranked chunks] --> B{Usable reranker scores?}
    B -- No --> C[Fail-open: continue]
    B -- Yes --> D[Find maximum score]
    D --> E{Maximum score <= threshold?}
    E -- Yes --> F[Reject evidence]
    F --> G[Return insufficient_relevance]
    E -- No --> H[Continue to generation]
    C --> H
    H --> I[Generate and validate answer]
```

### Current implementation behavior

- `MIN_RELEVANCE_SCORE = -5.0` (provisional threshold).
- If all usable scores are at or below the threshold, the pipeline rejects evidence.
- If no usable score metadata exists, current policy **fails open** and continues.
- This gate is conservative relevance filtering; it is **not** a guarantee that evidence is sufficient or the generated answer is correct.

### Verified out-of-domain case

A live `RAGEngine.answer()` integration check for:

`What is the current population of Hyderabad in 2026?`

returned:

- `verification_status`: `insufficient_relevance`
- decision: `reject`
- reason: `all_retrieved_evidence_low_relevance`
- maximum reranker score: `-11.193094253540039`
- threshold: `-5.0`

The pipeline returned its insufficient-evidence response before generation. This is a verified test case, not a guarantee every out-of-domain question will be rejected.

---

## 🧱 Technology Stack

| Layer | Technology |
|---|---|
| Language | Python |
| Retrieval | Project HybridRetriever |
| Vector search | FAISS |
| Embeddings | Sentence Transformers |
| Reranking | Cross-encoder reranker |
| LLM provider | Groq API |
| Default model | `llama-3.3-70b-versatile` (overridable with `GROQ_MODEL`) |
| Configuration | `.env` |
| Evaluation | Recall@5, MRR, custom evaluation scripts |

---

## 📊 Evaluation Snapshot

### Previously recorded retrieval metrics

| Metric | Result |
|---|---:|
| Mean Recall@5 | **0.833** |
| MRR | **0.750** |

These results came from an earlier evaluation run; they are not a fresh benchmark run created for this README.

### Chunking experiment

| Configuration | Chunk size | Overlap | Approx. chunk count |
|---|---:|---:|---:|
| Baseline | 1200 | 200 | 44 |
| Experiment A | 800 | 120 | 65 |
| Experiment B | 500 | 75 | 103 |

Qualitative inspection across five queries found strong direct evidence for architecture and multi-head attention across configurations, with more mixed/noisy results for positional encoding and dropout.

**Interpretation:** `800/120` is a plausible compromise, but no quantitative graded relevance result establishes it as the winner. Human relevance grades were not recovered; therefore Precision@5, graded NDCG, or a definitive superiority claim is intentionally not reported.

---

## 🧪 Reliability & Test Evidence

Verified in the development environment:

- Relevance-gate unit tests: **5/5 passed**
  - Relevant evidence continues.
  - Irrelevant evidence is rejected.
  - Borderline score continues.
  - Empty chunks fall back safely.
  - Missing scores fall back safely.
- Candidate-selection helper tests passed:
  - Better correction selected.
  - Worse correction rejected.
  - Tie preserves original.
- Label-smoothing/perplexity polarity regression fixture passed.
- Out-of-domain Hyderabad query rejected through the real `RAGEngine.answer()` pipeline.

> **Test scope:** the reported `unittest discover` output ran five unittest cases. It should not be represented as a complete suite for every project module.

---

## 📁 Project Structure

```text
EvidencePilot/
├── backend/
│   ├── app/
│   │   ├── retrieval/
│   │   │   ├── hybrid_search.py
│   │   │   └── reranker.py
│   │   ├── generation/
│   │   │   ├── answer.py
│   │   │   ├── candidate_selection.py
│   │   │   └── polarity_guard.py
│   │   └── evaluation/
│   │       └── evaluate_answers.py
│   ├── data/
│   │   └── processed/
│   │       └── chunk_experiments/
│   │           └── chunk_relevance_evaluation.md
│   ├── tests/
│   └── diagnostic_relevance.py
├── .env                 # local secrets; never commit
└── README.md
```

*This is an illustrative overview of known components; exact local filenames may vary.*

---

## ⚙️ Setup

### 1. Clone

```bash
git clone <YOUR_REPOSITORY_URL>
cd EvidencePilot/backend
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

If the repository contains a dependency file:

```powershell
pip install -r requirements.txt
```

If it doesn't, install dependencies from the project's actual setup documentation; don't assume a requirements file exists.

### 4. Configure environment variables

Create a project-root `.env`:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=llama-3.3-70b-versatile
```

Keep `.env` out of Git. Never publish API keys.

### 5. Prepare the document index

Run the project's document ingestion, chunking, embedding, and index-building scripts (the exact scripts present in your repository). The RAG engine expects its configured vector index and corpus to exist.

### 6. Run the backend

The previously tested development command was:

```powershell
python -m uvicorn app.main:app --reload
```

---

## 🔬 Reproducing Checks

From `backend/` with the virtual environment activated:

```powershell
python -m unittest discover -s tests -v
```

Retrieval diagnostic:

```powershell
python diagnostic_relevance.py
```

Out-of-domain relevance-gate integration check:

```powershell
python -c "from app.generation.answer import RAGEngine; e=RAGEngine(); r=e.answer('What is the current population of Hyderabad in 2026?'); print(r.get('verification_status')); print(r.get('relevance')); assert r.get('verification_status')=='insufficient_relevance'"
```

---

## ⚠️ Limitations & Next Improvements

- Recalibrate provisional `-5.0` relevance threshold on a larger labeled dataset.
- Decide whether missing score metadata should fail open or fail closed; current behavior fails open.
- Complete human relevance judgments and compare chunk configurations quantitatively.
- Expand evaluation beyond five retrieval queries and report variance/confidence where appropriate.
- Add broader end-to-end tests for citation validity, groundedness, and out-of-domain behavior.
- Add request logging, latency/cost tracking, and observability for service deployment.
- Document exact ingestion/index-build commands and a dependency lockfile.

---

## 🎯 Why EvidencePilot?

Many RAG demos stop at “retrieve chunks and ask an LLM.” EvidencePilot explores a reliability-oriented pipeline:

- Retrieval quality is measured.
- Evidence is reranked.
- Low-relevance retrieval can trigger abstention.
- Citations and generated claims are checked.
- Candidate corrections are selected with safeguards.
- Chunking choices are treated as experiments, not assumptions.

---

## 👤 Author

**Harshith Pabbi**  
Aspiring AI Engineer | RAG • LLM Applications • Retrieval Evaluation • AI Reliability

---

## 📌 Project Status

**Core RAG and relevance-abstention pipeline implemented and tested.**  
Evaluation and documentation are in progress; quantitative chunk-size selection and broader production validation remain open.
