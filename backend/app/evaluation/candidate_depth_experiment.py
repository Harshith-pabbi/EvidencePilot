import json
import time
from statistics import mean

from app.retrieval.hybrid_search import HybridRetriever

DATASET_FILE = "tests/evaluation_dataset.json"
DEPTHS = [10, 15, 20, 30, 44]
TOP_K = 5

with open(DATASET_FILE, encoding="utf-8") as f:
    dataset = json.load(f)

retriever = HybridRetriever()

def recall_at_5(results, relevant):
    retrieved = {r["chunk_id"] for r in results[:TOP_K]}
    return len(retrieved & relevant) / len(relevant)

def mrr(results, relevant):
    for rank, result in enumerate(results, 1):
        if result["chunk_id"] in relevant:
            return 1 / rank
    return 0

for depth in DEPTHS:
    recalls = []
    reciprocal_ranks = []
    latencies = []

    for item in dataset:
        relevant = set(item.get("relevant_chunk_ids", []))
        if not relevant:
            continue

        start = time.perf_counter()

        results = retriever.search(
            query=item["question"],
            top_k=TOP_K,
            candidate_k=depth
        )

        latencies.append((time.perf_counter() - start) * 1000)
        recalls.append(recall_at_5(results, relevant))
        reciprocal_ranks.append(mrr(results, relevant))

    print(
        f"Depth={depth:2} | "
        f"Recall@5={mean(recalls):.3f} | "
        f"MRR={mean(reciprocal_ranks):.3f} | "
        f"Latency={mean(latencies):.2f} ms | "
        f"Questions={len(recalls)}"
    )
