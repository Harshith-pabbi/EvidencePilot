import json
import re
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

ROOT = Path("data/processed/chunk_experiments")
EVAL_PATH = Path("data/retrieval_eval_graded.json")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CANDIDATE_K = 20
RRF_K = 60

def tokenize(text):
    return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())

queries = json.load(open(EVAL_PATH, encoding="utf-8"))
model = SentenceTransformer(MODEL_NAME)

for config in ["800_120", "500_75"]:
    folder = ROOT / config
    chunks = json.load(open(folder / "metadata.json", encoding="utf-8"))
    index = faiss.read_index(str(folder / "faiss.index"))

    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    records = []

    for item in queries:
        query = item["question"]
        q_emb = model.encode([query], normalize_embeddings=True)
        q_emb = np.asarray(q_emb, dtype=np.float32)

        k = min(CANDIDATE_K, len(chunks))
        dense_scores, dense_ids = index.search(q_emb, k)

        lexical_scores = bm25.get_scores(tokenize(query))
        lexical_ids = sorted(
            range(len(lexical_scores)),
            key=lambda i: lexical_scores[i],
            reverse=True
        )[:k]

        fused = {}
        docs = {}

        for rank, idx in enumerate(dense_ids[0], start=1):
            if idx < 0:
                continue
            cid = chunks[idx]["chunk_id"]
            fused[cid] = fused.get(cid, 0) + 1 / (RRF_K + rank)
            docs[cid] = chunks[idx]

        for rank, idx in enumerate(lexical_ids, start=1):
            cid = chunks[idx]["chunk_id"]
            fused[cid] = fused.get(cid, 0) + 1 / (RRF_K + rank)
            docs[cid] = chunks[idx]

        ranked = sorted(fused, key=fused.get, reverse=True)[:CANDIDATE_K]

        records.append({
            "question": query,
            "candidates": [
                {
                    "chunk_id": cid,
                    "rrf_score": fused[cid],
                    "text": docs[cid]["text"],
                    "source": docs[cid].get("source"),
                    "page": docs[cid].get("page"),
                }
                for cid in ranked
            ]
        })

    out = folder / "candidate_review.json"
    json.dump(records, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"{config}: exported {len(records)} query candidate sets -> {out}")

print("Candidate export complete.")
