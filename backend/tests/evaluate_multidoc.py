"""
Isolated multi-document retrieval and abstention evaluation.

Combines the real indexed Transformer paper (1706.03762v7.pdf, 44 chunks)
with two concise original technical reference documents (authored specifically
for reproducible multi-document testing — never modifies backend/data/processed).
"""

import json
import math
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from app.generation.answer import MIN_RELEVANCE_SCORE
from app.retrieval.hybrid_search import tokenize

BACKEND_DIR = Path(__file__).resolve().parents[1]
CHUNKS_FILE = BACKEND_DIR / "data" / "processed" / "chunks.json"
OUTPUT_FILE = BACKEND_DIR / "data" / "evaluation" / "multidoc_eval_results.json"

# Two original technical reference documents for isolated multi-doc testing.
EXTRA_DOCS = [
    {
        "chunk_id": "rag_guide_0",
        "source": "rag_reliability_guide.md",
        "page": 1,
        "text": (
            "Hybrid retrieval combines dense semantic vector search with sparse "
            "lexical BM25 keyword matching. Reciprocal Rank Fusion (RRF) merges "
            "the two ranked lists using score = sum(1 / (rrf_k + rank)), typically "
            "with rrf_k = 60, improving recall on both conceptual and exact-term queries."
        ),
    },
    {
        "chunk_id": "rag_guide_1",
        "source": "rag_reliability_guide.md",
        "page": 2,
        "text": (
            "A cross-encoder reranker scores each (query, passage) pair jointly "
            "using full self-attention across tokens. Although slower than bi-encoder "
            "vector search, reranking a small candidate pool (15 to 20 chunks) yields "
            "substantially sharper relevance ordering than cosine similarity alone."
        ),
    },
    {
        "chunk_id": "rag_guide_2",
        "source": "rag_reliability_guide.md",
        "page": 3,
        "text": (
            "A fail-closed relevance gate rejects empty retrieval results, missing "
            "or non-finite reranker scores (NaN or Infinity), and batches whose "
            "maximum score falls at or below MIN_RELEVANCE_SCORE. Rejecting before "
            "LLM generation prevents hallucinated answers on out-of-domain queries."
        ),
    },
    {
        "chunk_id": "rag_guide_3",
        "source": "rag_reliability_guide.md",
        "page": 4,
        "text": (
            "Citation validation separates retrieved evidence from cited sources. "
            "Canonical EvidencePilot markers use [Source N], while bibliography "
            "references like [36] copied from academic papers should not trigger "
            "false invalid-source failures when grounded in retrieved source text."
        ),
    },
    {
        "chunk_id": "vec_notes_0",
        "source": "vector_indexing_notes.md",
        "page": 1,
        "text": (
            "FAISS IndexFlatIP performs exact inner-product search across float32 "
            "vectors. When embeddings are L2-normalized to unit length before indexing, "
            "inner product equals cosine similarity, enabling exact semantic search "
            "for small to medium corpora without approximate quantization error."
        ),
    },
    {
        "chunk_id": "vec_notes_1",
        "source": "vector_indexing_notes.md",
        "page": 2,
        "text": (
            "For large corpora exceeding hundreds of thousands of vectors, approximate "
            "nearest neighbor indexes such as IVF (Inverted File) or HNSW (Hierarchical "
            "Navigable Small World graphs) trade minor recall loss for lower query latency "
            "and reduced memory bandwidth compared to exhaustive IndexFlatIP scans."
        ),
    },
    {
        "chunk_id": "vec_notes_2",
        "source": "vector_indexing_notes.md",
        "page": 3,
        "text": (
            "BM25 scores lexical relevance using term frequency saturation and inverse "
            "document frequency. Unlike dense embeddings, BM25 excels on rare acronyms, "
            "identifiers, hyperparameters like Pdrop or epsilon_ls, and exact model names."
        ),
    },
    {
        "chunk_id": "vec_notes_3",
        "source": "vector_indexing_notes.md",
        "page": 4,
        "text": (
            "Atomic index updates write new FAISS index and JSON metadata files to "
            "sibling temporary paths before replacing the live files with os.replace. "
            "Combined with a reentrant lock, this prevents partial reads or corrupted "
            "indexes during concurrent document uploads."
        ),
    },
]

# 20 multi-document / cross-document / rag-reliability queries appended to the
# existing 50-query expanded dataset -> 70 total labeled multi-doc queries.
EXTRA_QUERIES = [
    {"id": "M01", "category": "rag_guide", "answerable": True, "question": "How does Reciprocal Rank Fusion combine dense and BM25 rankings?", "relevant_chunk_ids": ["rag_guide_0"]},
    {"id": "M02", "category": "rag_guide", "answerable": True, "question": "What typical rrf_k value is used in Reciprocal Rank Fusion?", "relevant_chunk_ids": ["rag_guide_0"]},
    {"id": "M03", "category": "rag_guide", "answerable": True, "question": "Why does a cross-encoder reranker produce sharper ordering than cosine similarity alone?", "relevant_chunk_ids": ["rag_guide_1"]},
    {"id": "M04", "category": "rag_guide", "answerable": True, "question": "How many candidate chunks are typically reranked by a cross-encoder?", "relevant_chunk_ids": ["rag_guide_1"]},
    {"id": "M05", "category": "rag_guide", "answerable": True, "question": "What conditions cause a fail-closed relevance gate to reject retrieval results?", "relevant_chunk_ids": ["rag_guide_2"]},
    {"id": "M06", "category": "rag_guide", "answerable": True, "question": "Why should a relevance gate reject before calling the LLM?", "relevant_chunk_ids": ["rag_guide_2"]},
    {"id": "M07", "category": "rag_guide", "answerable": True, "question": "What canonical inline marker format should citation validation use?", "relevant_chunk_ids": ["rag_guide_3"]},
    {"id": "M08", "category": "vector_notes", "answerable": True, "question": "When does FAISS IndexFlatIP equal cosine similarity?", "relevant_chunk_ids": ["vec_notes_0"]},
    {"id": "M09", "category": "vector_notes", "answerable": True, "question": "Which FAISS index types are used for very large corpora?", "relevant_chunk_ids": ["vec_notes_1"]},
    {"id": "M10", "category": "vector_notes", "answerable": True, "question": "What types of queries does BM25 excel at compared to dense embeddings?", "relevant_chunk_ids": ["vec_notes_2"]},
    {"id": "M11", "category": "vector_notes", "answerable": True, "question": "How do atomic index updates prevent corrupted FAISS indexes?", "relevant_chunk_ids": ["vec_notes_3"]},
    {"id": "M12", "category": "cross_document", "answerable": True, "question": "How do hybrid retrieval with BM25 and exact FAISS IndexFlatIP cosine search complement each other?", "relevant_chunk_ids": ["rag_guide_0", "vec_notes_0", "vec_notes_2"]},
    {"id": "M13", "category": "cross_document", "answerable": True, "question": "How does full self-attention in cross-encoder reranking relate to the Transformer self-attention mechanism?", "relevant_chunk_ids": ["rag_guide_1", "chunk_5"]},
    {"id": "M14", "category": "cross_document", "answerable": True, "question": "How does BM25 handle exact hyperparameters like epsilon_ls from the Transformer label smoothing section?", "relevant_chunk_ids": ["vec_notes_2", "chunk_24"]},
    {"id": "M15", "category": "cross_document", "answerable": True, "question": "How should citation validation handle paper bibliography references like [36] in Transformer answers?", "relevant_chunk_ids": ["rag_guide_3", "chunk_24"]},
    {"id": "MO1", "category": "out_of_domain", "answerable": False, "question": "What is the recipe for traditional Hyderabadi biryani?", "relevant_chunk_ids": []},
    {"id": "MO2", "category": "out_of_domain", "answerable": False, "question": "How do tectonic plates cause earthquakes along fault lines?", "relevant_chunk_ids": []},
    {"id": "MO3", "category": "out_of_domain", "answerable": False, "question": "What are the major export industries of Norway?", "relevant_chunk_ids": []},
    {"id": "MO4", "category": "out_of_domain", "answerable": False, "question": "Who directed the 1994 film The Shawshank Redemption?", "relevant_chunk_ids": []},
    {"id": "MO5", "category": "out_of_domain", "answerable": False, "question": "What is the recommended tire pressure for a Honda Civic sedan?", "relevant_chunk_ids": []},
]


def _metrics(retrieved, relevant, k=5):
    rel_set = set(relevant)
    top = list(dict.fromkeys(retrieved))[:k]
    recall = len(set(top) & rel_set) / len(rel_set) if rel_set else 0.0
    precision = len(set(top) & rel_set) / k
    rr = 0.0
    for rank, cid in enumerate(top, start=1):
        if cid in rel_set:
            rr = 1.0 / rank
            break
    dcg = sum(
        (1.0 if cid in rel_set else 0.0) / math.log2(rank + 1)
        for rank, cid in enumerate(top, start=1)
    )
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(rel_set), k) + 1))
    return recall, precision, rr, (dcg / idcg if idcg else 0.0)


def main():
    base_chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    corpus = base_chunks + EXTRA_DOCS
    base_eval = json.loads(
        (BACKEND_DIR / "data" / "evaluation" / "expanded_eval_dataset.json").read_text(
            encoding="utf-8"
        )
    )
    dataset = base_eval + EXTRA_QUERIES

    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    texts = [c["text"] for c in corpus]
    emb = np.asarray(
        embedder.encode(texts, batch_size=32, normalize_embeddings=True),
        dtype=np.float32,
    )
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    bm25 = BM25Okapi([tokenize(t) for t in texts])

    def search_and_rerank(query, top_k=5, candidate_k=15):
        q_emb = np.asarray(
            embedder.encode([query], normalize_embeddings=True), dtype=np.float32
        )
        _, dense_idx = index.search(q_emb, min(candidate_k, len(corpus)))
        bm25_scores = bm25.get_scores(tokenize(query))
        bm25_idx = sorted(
            range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True
        )[:candidate_k]

        fused = {}
        doc_map = {}
        for rank, idx in enumerate(dense_idx[0], start=1):
            cid = corpus[idx]["chunk_id"]
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (60 + rank)
            doc_map[cid] = corpus[idx]
        for rank, idx in enumerate(bm25_idx, start=1):
            cid = corpus[idx]["chunk_id"]
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (60 + rank)
            doc_map[cid] = corpus[idx]

        top_cands = [
            doc_map[cid]
            for cid in sorted(fused, key=fused.get, reverse=True)[:candidate_k]
        ]
        scores = reranker.predict([(query, d["text"]) for d in top_cands])
        scored = [{**d, "reranker_score": float(s)} for d, s in zip(top_cands, scores)]
        preserved_ids = {d["chunk_id"] for d in top_cands[:2]}
        scored.sort(key=lambda x: x["reranker_score"], reverse=True)
        selected = [d for d in scored if d["chunk_id"] in preserved_ids]
        sel_ids = {d["chunk_id"] for d in selected}
        for d in scored:
            if d["chunk_id"] not in sel_ids:
                selected.append(d)
                sel_ids.add(d["chunk_id"])
            if len(selected) >= top_k:
                break
        selected.sort(key=lambda x: x["reranker_score"], reverse=True)
        return selected[:top_k]

    answerable = [q for q in dataset if q["answerable"]]
    ood = [q for q in dataset if not q["answerable"]]

    recs, precs, rrs, ndcgs = [], [], [], []
    cross_doc = []
    in_pass = 0
    ood_rej = 0

    for item in answerable:
        top = search_and_rerank(item["question"])
        max_s = max(d["reranker_score"] for d in top)
        if max_s > MIN_RELEVANCE_SCORE:
            in_pass += 1
        m = _metrics([d["chunk_id"] for d in top], item["relevant_chunk_ids"])
        recs.append(m[0])
        precs.append(m[1])
        rrs.append(m[2])
        ndcgs.append(m[3])
        if item["category"] == "cross_document":
            cross_doc.append(m)

    for item in ood:
        top = search_and_rerank(item["question"])
        max_s = max(d["reranker_score"] for d in top)
        if max_s <= MIN_RELEVANCE_SCORE:
            ood_rej += 1

    n = len(answerable)
    summary = {
        "documents_count": 3,
        "documents": [
            "1706.03762v7.pdf (real PDF, 44 chunks)",
            "rag_reliability_guide.md (original evaluation guide, 4 chunks)",
            "vector_indexing_notes.md (original evaluation guide, 4 chunks)",
        ],
        "corpus_chunks": len(corpus),
        "total_queries": len(dataset),
        "answerable_queries": n,
        "out_of_domain_queries": len(ood),
        "threshold": MIN_RELEVANCE_SCORE,
        "mean_recall_at_5": round(sum(recs) / n, 4),
        "mean_precision_at_5": round(sum(precs) / n, 4),
        "mrr": round(sum(rrs) / n, 4),
        "mean_ndcg_at_5": round(sum(ndcgs) / n, 4),
        "in_domain_gate_pass_rate": round(in_pass / n, 4),
        "ood_abstention_rate": round(ood_rej / len(ood), 4),
        "cross_document": {
            "count": len(cross_doc),
            "recall_at_5": round(sum(x[0] for x in cross_doc) / len(cross_doc), 4),
            "precision_at_5": round(sum(x[1] for x in cross_doc) / len(cross_doc), 4),
            "mrr": round(sum(x[2] for x in cross_doc) / len(cross_doc), 4),
            "ndcg_at_5": round(sum(x[3] for x in cross_doc) / len(cross_doc), 4),
        },
    }
    OUTPUT_FILE.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
