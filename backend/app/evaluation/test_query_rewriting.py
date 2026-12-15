
import json
import math
from pathlib import Path

from app.retrieval.hybrid_search import HybridRetriever

DATASET_PATH = Path("tests/evaluation_dataset.json")
TOP_K = 5
CANDIDATE_K = 15

# Controlled terminology expansion.
# These additions are experiment hypotheses, not guaranteed improvements.
QUERY_EXPANSIONS = {
    "position-wise feed-forward network": (
        "position-wise feed-forward network FFN two linear transformations "
        "ReLU independently at each token position"
    ),
    "self-attention": (
        "self-attention queries keys values attention mechanism "
        "sequence representation"
    ),
    "scaled dot-product attention": (
        "scaled dot-product attention square root key dimension dk "
        "variance gradients"
    ),
    "multi-head attention": (
        "multi-head attention parallel attention heads projections "
        "different representation subspaces"
    ),
    "positional encoding": (
        "positional encoding position information sine cosine sequence order"
    ),
    "label smoothing": (
        "label smoothing training confidence distribution regularization"
    ),
}


def rewrite_query(query):
    lower_query = query.lower()

    for phrase, expansion in QUERY_EXPANSIONS.items():
        if phrase in lower_query:
            return query + " " + expansion

    return query


def load_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    if isinstance(dataset, dict):
        dataset = dataset.get("questions", dataset.get("data", []))

    labeled = []

    for item in dataset:
        relevant = (
            item.get("relevant_chunk_ids")
            or item.get("relevant_chunks")
            or item.get("gold_chunk_ids")
            or item.get("relevant")
        )

        if not relevant:
            continue

        if isinstance(relevant, str):
            relevant = [relevant]

        labeled.append({
            "id": item.get("id", item.get("question_id", "?")),
            "question": item.get("question", item.get("query", "")),
            "relevant": set(relevant),
        })

    return labeled


def reciprocal_rank_fusion(rankings, k=60):
    scores = {}

    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            chunk_id = doc.get("chunk_id", doc.get("id"))

            if chunk_id is None:
                continue

            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)

    return sorted(scores, key=scores.get, reverse=True)


def evaluate_ranking(ranking, relevant):
    hits = [chunk_id for chunk_id in ranking if chunk_id in relevant]

    recall = len(hits) / len(relevant) if relevant else 0.0

    reciprocal_rank = 0.0
    for rank, chunk_id in enumerate(ranking, start=1):
        if chunk_id in relevant:
            reciprocal_rank = 1.0 / rank
            break

    dcg = 0.0
    for rank, chunk_id in enumerate(ranking, start=1):
        if chunk_id in relevant:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(relevant), TOP_K)
    ideal_dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    ndcg = dcg / ideal_dcg if ideal_dcg else 0.0

    return {
        "recall": recall,
        "mrr": reciprocal_rank,
        "ndcg": ndcg,
    }


def main():
    dataset = load_dataset()

    print("Labeled questions:", len(dataset))

    retriever = HybridRetriever()

    baseline_totals = {"recall": 0.0, "mrr": 0.0, "ndcg": 0.0}
    rewritten_totals = {"recall": 0.0, "mrr": 0.0, "ndcg": 0.0}

    for item in dataset:
        question = item["question"]
        relevant = item["relevant"]

        baseline_docs = retriever.search(
            query=question,
            top_k=CANDIDATE_K,
            candidate_k=CANDIDATE_K,
        )

        rewritten_query = rewrite_query(question)

        rewritten_docs = retriever.search(
            query=rewritten_query,
            top_k=CANDIDATE_K,
            candidate_k=CANDIDATE_K,
        )

        baseline_ids = [
            doc.get("chunk_id", doc.get("id"))
            for doc in baseline_docs[:TOP_K]
        ]

        rewritten_ids = [
            doc.get("chunk_id", doc.get("id"))
            for doc in rewritten_docs[:TOP_K]
        ]

        baseline_metrics = evaluate_ranking(baseline_ids, relevant)
        rewritten_metrics = evaluate_ranking(rewritten_ids, relevant)

        for metric in baseline_totals:
            baseline_totals[metric] += baseline_metrics[metric]
            rewritten_totals[metric] += rewritten_metrics[metric]

        print(f"\n{item['id']} — {question}")
        print("Rewritten query:", rewritten_query)
        print("Baseline:", baseline_ids, baseline_metrics)
        print("Rewritten:", rewritten_ids, rewritten_metrics)

    count = len(dataset)

    if count == 0:
        print("No labeled questions found. Check dataset format.")
        return

    print("\n========== AGGREGATE RESULTS ==========")

    for name, totals in [
        ("Baseline Hybrid", baseline_totals),
        ("Query-Rewritten Hybrid", rewritten_totals),
    ]:
        print("\n" + name)
        print(f"Recall@5: {totals['recall'] / count:.3f}")
        print(f"MRR: {totals['mrr'] / count:.3f}")
        print(f"nDCG@5: {totals['ndcg'] / count:.3f}")


if __name__ == "__main__":
    main()
