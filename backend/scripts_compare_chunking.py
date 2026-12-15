import json
import re
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

ROOT = Path("data/processed")
EXPERIMENTS = ROOT / "chunk_experiments"
EVAL_PATH = Path("data/retrieval_eval_graded.json")

DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CANDIDATE_K = 20
TOP_K = 5
RRF_K = 60

def tokenize(text):
    return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())

def load_config(name):
    if name == "baseline_1200_200":
        folder = ROOT
    else:
        folder = EXPERIMENTS / name

    chunks = json.load(open(folder / "metadata.json", encoding="utf-8"))
    index = faiss.read_index(str(folder / "faiss.index"))
    return chunks, index

def hybrid_search(query, chunks, index, model):
    k = min(CANDIDATE_K, len(chunks))

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )
    query_embedding = np.asarray(query_embedding, dtype=np.float32)

    _, dense_indices = index.search(query_embedding, k)

    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    bm25_scores = bm25.get_scores(tokenize(query))

    bm25_indices = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:k]

    fused = {}
    docs = {}

    for rank, idx in enumerate(dense_indices[0], start=1):
        if idx < 0:
            continue
        cid = chunks[idx]["chunk_id"]
        fused[cid] = fused.get(cid, 0) + 1 / (RRF_K + rank)
        docs[cid] = chunks[idx]

    for rank, idx in enumerate(bm25_indices, start=1):
        cid = chunks[idx]["chunk_id"]
        fused[cid] = fused.get(cid, 0) + 1 / (RRF_K + rank)
        docs[cid] = chunks[idx]

    ranked_ids = sorted(fused, key=fused.get, reverse=True)[:k]

    return [
        {**docs[cid], "rrf_score": fused[cid]}
        for cid in ranked_ids
    ]

def main():
    dataset = json.load(open(EVAL_PATH, encoding="utf-8"))

    dense_model = SentenceTransformer(DENSE_MODEL)
    reranker = CrossEncoder(RERANK_MODEL)

    configurations = [
        "baseline_1200_200",
        "800_120",
        "500_75",
    ]

    for config in configurations:
        chunks, index = load_config(config)
        query_outputs = []

        print(f"\nCONFIGURATION: {config}")
        print(f"Chunks: {len(chunks)}")

        for item in dataset:
            query = item["question"]

            candidates = hybrid_search(
                query,
                chunks,
                index,
                dense_model
            )

            pairs = [
                (query, doc["text"])
                for doc in candidates
            ]

            scores = reranker.predict(pairs)

            ranked = []
            for doc, score in zip(candidates, scores):
                ranked.append({
                    **doc,
                    "reranker_score": float(score)
                })

            ranked.sort(
                key=lambda x: x["reranker_score"],
                reverse=True
            )

            top_docs = ranked[:TOP_K]

            query_outputs.append({
                "question": query,
                "top5": [
                    {
                        "chunk_id": doc["chunk_id"],
                        "reranker_score": doc["reranker_score"],
                        "rrf_score": doc["rrf_score"],
                        "text": doc["text"],
                        "source": doc.get("source"),
                        "page": doc.get("page"),
                    }
                    for doc in top_docs
                ]
            })

            print(f"\nQuery: {query}")
            for rank, doc in enumerate(top_docs, start=1):
                print(
                    f"{rank}. {doc['chunk_id']} "
                    f"score={doc['reranker_score']:.4f}"
                )

        output_dir = (
            ROOT if config == "baseline_1200_200"
            else EXPERIMENTS / config
        )

        output_path = output_dir / "reranked_top5.json"

        json.dump(
            query_outputs,
            open(output_path, "w", encoding="utf-8"),
            indent=2,
            ensure_ascii=False
        )

        print(f"\nSaved: {output_path}")

if __name__ == "__main__":
    main()
