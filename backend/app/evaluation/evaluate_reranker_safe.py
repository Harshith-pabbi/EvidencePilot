
import json

from app.retrieval.hybrid_search import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker


DATASET_FILE = "tests/evaluation_dataset.json"
TOP_K = 5
CANDIDATE_K = 20


def recall_at_k(results, relevant_ids, k=5):
    retrieved_ids = {
        item["chunk_id"]
        for item in results[:k]
    }

    return len(retrieved_ids & relevant_ids) / len(relevant_ids)


def reciprocal_rank(results, relevant_ids):
    for rank, item in enumerate(results, start=1):
        if item["chunk_id"] in relevant_ids:
            return 1 / rank

    return 0.0


def main():

    hybrid = HybridRetriever()
    reranker = CrossEncoderReranker()

    with open(DATASET_FILE, encoding="utf-8") as f:
        dataset = json.load(f)

    hybrid_recalls = []
    reranked_recalls = []

    hybrid_mrr = []
    reranked_mrr = []

    for item in dataset:

        question = item["question"]
        relevant_ids = set(item["relevant_chunk_ids"])

        candidates = hybrid.search(
            query=question,
            top_k=CANDIDATE_K,
            candidate_k=CANDIDATE_K
        )

        reranked_candidates = reranker.score_documents(
            query=question,
            documents=candidates
        )

        hybrid_top5 = candidates[:TOP_K]
        reranked_top5 = reranked_candidates[:TOP_K]

        hybrid_recall = recall_at_k(
            hybrid_top5,
            relevant_ids
        )

        reranked_recall = recall_at_k(
            reranked_top5,
            relevant_ids
        )

        hybrid_rr = reciprocal_rank(
            hybrid_top5,
            relevant_ids
        )

        reranked_rr = reciprocal_rank(
            reranked_top5,
            relevant_ids
        )

        hybrid_recalls.append(hybrid_recall)
        reranked_recalls.append(reranked_recall)

        hybrid_mrr.append(hybrid_rr)
        reranked_mrr.append(reranked_rr)

        print("\n" + "=" * 65)
        print(item["id"], question)

        print("Relevant IDs:", sorted(relevant_ids))

        print(
            "Hybrid Top 5:",
            [doc["chunk_id"] for doc in hybrid_top5]
        )

        print(
            "Reranked Top 5:",
            [doc["chunk_id"] for doc in reranked_top5]
        )

        print("\nReranker candidate scores:")

        for doc in reranked_candidates:
            print(
                doc["chunk_id"],
                round(doc["reranker_score"], 4)
            )

        print(
            f"Recall@5 Hybrid={hybrid_recall:.3f} "
            f"Reranked={reranked_recall:.3f}"
        )

        print(
            f"RR Hybrid={hybrid_rr:.3f} "
            f"Reranked={reranked_rr:.3f}"
        )

    print("\n" + "=" * 65)
    print("AGGREGATE RESULTS")
    print("=" * 65)

    print(
        "Hybrid Recall@5:",
        round(sum(hybrid_recalls) / len(hybrid_recalls), 3)
    )

    print(
        "Reranked Recall@5:",
        round(sum(reranked_recalls) / len(reranked_recalls), 3)
    )

    print(
        "Hybrid MRR:",
        round(sum(hybrid_mrr) / len(hybrid_mrr), 3)
    )

    print(
        "Reranked MRR:",
        round(sum(reranked_mrr) / len(reranked_mrr), 3)
    )


if __name__ == "__main__":
    main()
