
import json
import math
import statistics
import time
from pathlib import Path

from app.retrieval.vector_store import VectorStore


BACKEND_DIR = Path(__file__).resolve().parents[2]
DATASET_PATH = BACKEND_DIR / "tests" / "evaluation_dataset.json"

TOP_K = 5


def calculate_recall(retrieved_ids, relevant_ids):
    if not relevant_ids:
        return 0.0

    retrieved_relevant = set(retrieved_ids[:TOP_K]).intersection(
        relevant_ids
    )

    return len(retrieved_relevant) / len(relevant_ids)


def calculate_hit_rate(retrieved_ids, relevant_ids):
    return float(
        bool(set(retrieved_ids[:TOP_K]).intersection(relevant_ids))
    )


def calculate_reciprocal_rank(retrieved_ids, relevant_ids):
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank

    return 0.0


def calculate_ndcg(retrieved_ids, relevant_ids, k=TOP_K):
    if not relevant_ids:
        return 0.0

    dcg = 0.0

    for rank, chunk_id in enumerate(retrieved_ids[:k], start=1):
        relevance = 1 if chunk_id in relevant_ids else 0
        dcg += relevance / math.log2(rank + 1)

    ideal_relevant_count = min(len(relevant_ids), k)

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant_count + 1)
    )

    return dcg / idcg if idcg else 0.0


def evaluate():
    with open(DATASET_PATH, encoding="utf-8") as file:
        dataset = json.load(file)

    if not dataset:
        print("Evaluation dataset is empty.")
        return

    store = VectorStore()
    store.load_index()

    recall_scores = []
    hit_rates = []
    reciprocal_ranks = []
    ndcg_scores = []
    latencies = []

    answerable_count = 0
    unanswerable_count = 0

    print("\nEvidencePilot Retrieval Evaluation")
    print("=" * 65)

    for item in dataset:

        if item.get("answerable", True) is False:
            unanswerable_count += 1
            print(f"\n{item['id']}: Unanswerable question - excluded")
            continue

        answerable_count += 1

        start_time = time.perf_counter()

        results = store.search(
            item["question"],
            top_k=TOP_K
        )

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        latencies.append(elapsed_ms)

        retrieved_ids = [
            chunk.get("chunk_id")
            for chunk in results
            if isinstance(chunk, dict)
        ]

        relevant_ids = set(item["relevant_chunk_ids"])

        recall = calculate_recall(retrieved_ids, relevant_ids)
        hit_rate = calculate_hit_rate(retrieved_ids, relevant_ids)
        reciprocal_rank = calculate_reciprocal_rank(
            retrieved_ids,
            relevant_ids
        )
        ndcg = calculate_ndcg(retrieved_ids, relevant_ids)

        recall_scores.append(recall)
        hit_rates.append(hit_rate)
        reciprocal_ranks.append(reciprocal_rank)
        ndcg_scores.append(ndcg)

        print(f"\n{item['id']}: {item['question']}")
        print(f"Relevant IDs: {sorted(relevant_ids)}")
        print(f"Retrieved IDs: {retrieved_ids}")
        print(f"Recall@{TOP_K}: {recall:.3f}")
        print(f"Hit Rate@{TOP_K}: {hit_rate:.3f}")
        print(f"Reciprocal Rank: {reciprocal_rank:.3f}")
        print(f"nDCG@{TOP_K}: {ndcg:.3f}")
        print(f"Retrieval Latency: {elapsed_ms:.2f} ms")

    if answerable_count == 0:
        print("\nNo answerable questions available for retrieval metrics.")
        return

    print("\n" + "=" * 65)
    print("AGGREGATE RESULTS")
    print("=" * 65)

    print(f"Total questions:       {len(dataset)}")
    print(f"Answerable questions:  {answerable_count}")
    print(f"Unanswerable skipped:  {unanswerable_count}")
    print(f"Mean Recall@{TOP_K}:       {statistics.mean(recall_scores):.3f}")
    print(f"Mean Hit Rate@{TOP_K}:     {statistics.mean(hit_rates):.3f}")
    print(f"MRR:                  {statistics.mean(reciprocal_ranks):.3f}")
    print(f"Mean nDCG@{TOP_K}:         {statistics.mean(ndcg_scores):.3f}")
    print(f"Mean latency:          {statistics.mean(latencies):.2f} ms")
    print(f"Median latency:        {statistics.median(latencies):.2f} ms")


if __name__ == "__main__":
    evaluate()
