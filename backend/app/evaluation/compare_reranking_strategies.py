
import json

from app.retrieval.hybrid_search import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker

DATASET_FILE = "tests/evaluation_dataset.json"
TOP_K = 5
CANDIDATE_K = 20


def recall_at_k(results, relevant_ids, k=5):
    retrieved = {
        doc["chunk_id"] for doc in results[:k]
    }

    return len(retrieved & relevant_ids) / len(relevant_ids)


def reciprocal_rank(results, relevant_ids):
    for rank, doc in enumerate(results, start=1):
        if doc["chunk_id"] in relevant_ids:
            return 1 / rank
    return 0.0


def evaluate(results, relevant_ids):
    return (
        recall_at_k(results, relevant_ids, TOP_K),
        reciprocal_rank(results, relevant_ids),
    )


def main():
    hybrid = HybridRetriever()
    reranker = CrossEncoderReranker()

    with open(DATASET_FILE, encoding="utf-8") as f:
        dataset = json.load(f)

    metrics = {
        "Hybrid": {"recall": [], "mrr": []},
        "CrossEncoder": {"recall": [], "mrr": []},
        "Preserving": {"recall": [], "mrr": []},
    }

    for item in dataset:
        query = item["question"]
        relevant_ids = set(item["relevant_chunk_ids"])

        candidates = hybrid.search(
            query=query,
            top_k=CANDIDATE_K,
            candidate_k=CANDIDATE_K,
        )

        hybrid_results = candidates[:TOP_K]

        cross_results = reranker.score_documents(
            query, candidates
        )[:TOP_K]

        preserving_results = reranker.rerank_preserving_hybrid(
            query=query,
            documents=candidates,
            top_k=TOP_K,
            preserve_hybrid_top_n=2,
        )

        strategies = {
            "Hybrid": hybrid_results,
            "CrossEncoder": cross_results,
            "Preserving": preserving_results,
        }

        print("\n" + "=" * 65)
        print(item["id"], query)
        print("Relevant:", sorted(relevant_ids))

        for name, results in strategies.items():
            recall, rr = evaluate(results, relevant_ids)

            metrics[name]["recall"].append(recall)
            metrics[name]["mrr"].append(rr)

            print(
                f"{name:12} "
                f"Top5={[d['chunk_id'] for d in results]} "
                f"Recall={recall:.3f} RR={rr:.3f}"
            )

    print("\n" + "=" * 65)
    print("AGGREGATE RESULTS")
    print("=" * 65)

    for name, values in metrics.items():
        avg_recall = sum(values["recall"]) / len(values["recall"])
        avg_mrr = sum(values["mrr"]) / len(values["mrr"])

        print(
            f"{name:12} "
            f"Recall@5={avg_recall:.3f} "
            f"MRR={avg_mrr:.3f}"
        )


if __name__ == "__main__":
    main()
