
import json
import time
from pathlib import Path

from app.retrieval.vector_store import VectorStore
from app.retrieval.hybrid_search import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker


DATASET_FILE = Path("tests/evaluation_dataset.json")

TOP_K = 5
CANDIDATE_K = 15


def reciprocal_rank(results, relevant_ids):
    for rank, result in enumerate(results, start=1):
        if result["chunk_id"] in relevant_ids:
            return 1.0 / rank
    return 0.0


def recall_at_k(results, relevant_ids, k=5):
    if not relevant_ids:
        return 0.0

    retrieved = {
        result["chunk_id"]
        for result in results[:k]
    }

    return len(retrieved & relevant_ids) / len(relevant_ids)


def ndcg_at_k(results, relevant_ids, k=5):
    dcg = 0.0

    for rank, result in enumerate(results[:k], start=1):
        relevance = int(result["chunk_id"] in relevant_ids)

        if relevance:
            dcg += 1.0 / __import__("math").log2(rank + 1)

    ideal_relevant = min(len(relevant_ids), k)

    idcg = sum(
        1.0 / __import__("math").log2(rank + 1)
        for rank in range(1, ideal_relevant + 1)
    )

    return dcg / idcg if idcg else 0.0


def evaluate(results, relevant_ids):
    return {
        "recall": recall_at_k(results, relevant_ids, TOP_K),
        "mrr": reciprocal_rank(results, relevant_ids),
        "ndcg": ndcg_at_k(results, relevant_ids, TOP_K),
    }


def mean(values):
    return sum(values) / len(values) if values else 0.0


with open(DATASET_FILE, encoding="utf-8") as f:
    dataset = json.load(f)


print("Initializing retrieval systems...")

dense = VectorStore()
dense.load_index()

hybrid = HybridRetriever()
reranker = CrossEncoderReranker()

systems = {
    "Dense": {
        "recall": [],
        "mrr": [],
        "ndcg": [],
        "latency": [],
    },
    "Hybrid": {
        "recall": [],
        "mrr": [],
        "ndcg": [],
        "latency": [],
    },
    "Hybrid+Reranker": {
        "recall": [],
        "mrr": [],
        "ndcg": [],
        "latency": [],
    },
}

valid_questions = 0
skipped_questions = 0


for item in dataset:

    question = item["question"]
    relevant_ids = set(item.get("relevant_chunk_ids", []))

    # Retrieval metrics require at least one known relevant chunk.
    if not relevant_ids:
        skipped_questions += 1
        print(f"\nSkipping {item.get('id')}: no relevant chunk labels")
        continue

    valid_questions += 1

    # Dense retrieval
    start = time.perf_counter()

    dense_results = dense.search(
        question,
        top_k=TOP_K
    )

    dense_latency = (time.perf_counter() - start) * 1000

    # Hybrid retrieval
    start = time.perf_counter()

    hybrid_candidates = hybrid.search(
        query=question,
        top_k=CANDIDATE_K,
        candidate_k=CANDIDATE_K
    )

    hybrid_results = hybrid_candidates[:TOP_K]

    hybrid_latency = (time.perf_counter() - start) * 1000

    # Hybrid retrieval + reranking
    start = time.perf_counter()

    reranked_results = reranker.rerank_preserving_hybrid(
        query=question,
        documents=hybrid_candidates,
        top_k=TOP_K,
        preserve_hybrid_top_n=2
    )

    reranker_latency = (time.perf_counter() - start) * 1000

    result_sets = {
        "Dense": (dense_results, dense_latency),
        "Hybrid": (hybrid_results, hybrid_latency),
        "Hybrid+Reranker": (
            reranked_results,
            hybrid_latency + reranker_latency
        ),
    }

    print(f"\n{item.get('id')} — {question}")

    for system_name, (results, latency) in result_sets.items():

        metrics = evaluate(results, relevant_ids)

        systems[system_name]["recall"].append(metrics["recall"])
        systems[system_name]["mrr"].append(metrics["mrr"])
        systems[system_name]["ndcg"].append(metrics["ndcg"])
        systems[system_name]["latency"].append(latency)

        print(
            f"{system_name:18} "
            f"Recall@5={metrics['recall']:.3f} "
            f"MRR={metrics['mrr']:.3f} "
            f"nDCG@5={metrics['ndcg']:.3f} "
            f"Latency={latency:.2f}ms"
        )

    print("Dense chunks:", [x["chunk_id"] for x in dense_results])
    print("Hybrid chunks:", [x["chunk_id"] for x in hybrid_results])
    print(
        "Reranked chunks:",
        [x["chunk_id"] for x in reranked_results]
    )


print("\n========== AGGREGATE RESULTS ==========")
print(f"Evaluated questions: {valid_questions}")
print(f"Skipped questions:   {skipped_questions}")

for system_name, metrics in systems.items():

    print(f"\n{system_name}")

    print(f"Mean Recall@5: {mean(metrics['recall']):.3f}")
    print(f"Mean MRR:      {mean(metrics['mrr']):.3f}")
    print(f"Mean nDCG@5:   {mean(metrics['ndcg']):.3f}")
    print(f"Mean latency:  {mean(metrics['latency']):.2f} ms")
