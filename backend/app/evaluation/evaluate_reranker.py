
import json

from app.retrieval.hybrid_search import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker


DATASET_FILE = "tests/evaluation_dataset.json"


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
            top_k=10,
            candidate_k=20
        )

        reranked = reranker.rerank(
            query=question,
            documents=candidates,
            top_k=5
        )

        hybrid_top5 = candidates[:5]

        hr = recall_at_k(hybrid_top5, relevant_ids)
        rr = recall_at_k(reranked, relevant_ids)

        hm = reciprocal_rank(hybrid_top5, relevant_ids)
        rm = reciprocal_rank(reranked, relevant_ids)

        hybrid_recalls.append(hr)
        reranked_recalls.append(rr)

        hybrid_mrr.append(hm)
        reranked_mrr.append(rm)

        print("\n" + "=" * 70)
        print(item["id"], "-", question)

        print("\nRelevant chunk IDs:", sorted(relevant_ids))

        print("\nHybrid Top 5:")
        for rank, doc in enumerate(hybrid_top5, start=1):
            print(
                f"{rank}. {doc['chunk_id']} "
                f"| Hybrid score: {doc.get('score', 'N/A')}"
            )

        print("\nReranked Top 5:")
        for rank, doc in enumerate(reranked, start=1):
            print(
                f"{rank}. {doc['chunk_id']} "
                f"| Cross-encoder score: "
                f"{doc.get('reranker_score', 'N/A'):.4f}"
            )

        print("\nAll 10 Hybrid Candidates:")
        for rank, doc in enumerate(candidates, start=1):
            text_preview = doc.get("text", "").replace("\n", " ")[:180]

            print(
                f"{rank}. {doc['chunk_id']} | {text_preview}"
            )

        print(
            f"\nRecall@5: Hybrid={hr:.3f} "
            f"Reranked={rr:.3f}"
        )

        print(
            f"MRR: Hybrid={hm:.3f} "
            f"Reranked={rm:.3f}"
        )

    print("\n" + "=" * 70)
    print("AGGREGATE EVALUATION")
    print("=" * 70)

    print(
        "Hybrid Mean Recall@5:",
        round(sum(hybrid_recalls) / len(hybrid_recalls), 3)
    )

    print(
        "Reranked Mean Recall@5:",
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
