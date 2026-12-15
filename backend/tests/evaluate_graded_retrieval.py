
import json
import math
from pathlib import Path

from app.retrieval.hybrid_search import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker

DATA_PATH = Path("data/retrieval_eval_graded.json")
TOP_K = 5
CANDIDATE_K = 20


def dcg(relevances):
    return sum(
        (2 ** grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(relevances, start=1)
    )


def evaluate(ranked_docs, relevance_map):
    ranked_docs = ranked_docs[:TOP_K]

    grades = [
        relevance_map.get(doc["chunk_id"], 0)
        for doc in ranked_docs
    ]

    binary_hits = [1 if grade > 0 else 0 for grade in grades]

    judged_relevant = sum(
        1 for grade in relevance_map.values() if grade > 0
    )

    retrieved_relevant = sum(binary_hits)

    precision = retrieved_relevant / TOP_K
    recall = (
        retrieved_relevant / judged_relevant
        if judged_relevant else 0
    )

    reciprocal_rank = 0
    for rank, hit in enumerate(binary_hits, start=1):
        if hit:
            reciprocal_rank = 1 / rank
            break

    average_precision = 0
    hit_count = 0

    for rank, hit in enumerate(binary_hits, start=1):
        if hit:
            hit_count += 1
            average_precision += hit_count / rank

    average_precision = (
        average_precision / judged_relevant
        if judged_relevant else 0
    )

    ideal_grades = sorted(
        relevance_map.values(), reverse=True
    )[:TOP_K]

    ndcg = (
        dcg(grades) / dcg(ideal_grades)
        if ideal_grades and dcg(ideal_grades) > 0
        else 0
    )

    return precision, recall, reciprocal_rank, ndcg, average_precision


def main():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    retriever = HybridRetriever()
    reranker = CrossEncoderReranker()

    all_metrics = []

    print("\nGRADED RETRIEVAL EVALUATION")
    print("=" * 80)

    for item in dataset:
        query = item["question"]
        relevance = item["relevance"]

        candidates = retriever.search(
            query=query,
            top_k=CANDIDATE_K,
            candidate_k=CANDIDATE_K,
        )

        ranked = reranker.score_documents(
            query=query,
            documents=candidates,
        )

        result = evaluate(ranked, relevance)
        all_metrics.append(result)

        print(f"\nQuery: {query}")
        print(
            f"Precision@5={result[0]:.3f} "
            f"Recall@5={result[1]:.3f} "
            f"MRR={result[2]:.3f} "
            f"nDCG@5={result[3]:.3f} "
            f"MAP={result[4]:.3f}"
        )

    averages = [
        sum(row[i] for row in all_metrics) / len(all_metrics)
        for i in range(5)
    ]

    print("\nAGGREGATE")
    print("=" * 80)
    print(
        f"Precision@5={averages[0]:.3f}\n"
        f"Recall@5={averages[1]:.3f}\n"
        f"MRR={averages[2]:.3f}\n"
        f"nDCG@5={averages[3]:.3f}\n"
        f"MAP={averages[4]:.3f}"
    )


if __name__ == "__main__":
    main()
