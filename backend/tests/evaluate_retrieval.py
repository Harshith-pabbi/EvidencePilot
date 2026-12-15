import json
import math
from pathlib import Path
from app.generation.answer import RAGEngine

EVAL_PATH = Path("data/retrieval_eval.json")
K = 5


def deduplicate(ids):
    """Preserve ranking order while removing duplicate chunk IDs."""
    return list(dict.fromkeys(ids))


def recall_at_k(retrieved, relevant, k):
    if not relevant:
        return 0.0

    retrieved_k = set(retrieved[:k])
    return len(retrieved_k & relevant) / len(relevant)


def precision_at_k(retrieved, relevant, k):
    if k <= 0:
        return 0.0

    retrieved_k = set(retrieved[:k])
    return len(retrieved_k & relevant) / k


def reciprocal_rank(retrieved, relevant):
    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in relevant:
            return 1.0 / rank
    return 0.0


def dcg_at_k(retrieved, relevant, k):
    score = 0.0

    for rank, chunk_id in enumerate(retrieved[:k], start=1):
        relevance = 1 if chunk_id in relevant else 0
        score += relevance / math.log2(rank + 1)

    return score


def ndcg_at_k(retrieved, relevant, k):
    actual_dcg = dcg_at_k(retrieved, relevant, k)

    ideal_relevant_count = min(len(relevant), k)

    ideal_dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant_count + 1)
    )

    if ideal_dcg == 0:
        return 0.0

    return actual_dcg / ideal_dcg


def main():
    with EVAL_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not dataset:
        raise ValueError("Evaluation dataset is empty.")

    engine = RAGEngine()

    all_recall = []
    all_precision = []
    all_rr = []
    all_ndcg = []

    print("\nEVIDENCEPILOT RETRIEVAL EVALUATION")
    print("=" * 75)

    for item in dataset:
        question = item["question"]
        relevant = set(item["relevant_chunk_ids"])

        chunks = engine.retrieve(
            question,
            top_k=K,
            candidate_k=15
        )

        retrieved_ids = deduplicate([
            chunk["chunk_id"]
            for chunk in chunks
            if chunk.get("chunk_id") is not None
        ])

        recall = recall_at_k(retrieved_ids, relevant, K)
        precision = precision_at_k(retrieved_ids, relevant, K)
        rr = reciprocal_rank(retrieved_ids, relevant)
        ndcg = ndcg_at_k(retrieved_ids, relevant, K)

        all_recall.append(recall)
        all_precision.append(precision)
        all_rr.append(rr)
        all_ndcg.append(ndcg)

        print("\nQuestion:", question)
        print("Relevant chunks:", sorted(relevant))
        print("Retrieved chunks:", retrieved_ids)
        print(f"Recall@{K}:    {recall:.3f}")
        print(f"Precision@{K}: {precision:.3f}")
        print(f"RR:            {rr:.3f}")
        print(f"nDCG@{K}:      {ndcg:.3f}")

    count = len(dataset)

    print("\n" + "=" * 75)
    print("AGGREGATE RESULTS")
    print("=" * 75)
    print(f"Evaluation queries: {count}")
    print(f"Recall@{K}:        {sum(all_recall) / count:.3f}")
    print(f"Precision@{K}:     {sum(all_precision) / count:.3f}")
    print(f"MRR:               {sum(all_rr) / count:.3f}")
    print(f"nDCG@{K}:          {sum(all_ndcg) / count:.3f}")


if __name__ == "__main__":
    main()
