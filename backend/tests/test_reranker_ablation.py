
import json
from pathlib import Path

from app.retrieval.hybrid_search import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker

EVAL_PATH = Path("data/retrieval_eval.json")
TOP_K = 5
CANDIDATE_K = 20


def load_eval():
    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def deduplicate(docs):
    seen = set()
    output = []

    for doc in docs:
        chunk_id = doc.get("chunk_id")
        if chunk_id not in seen:
            seen.add(chunk_id)
            output.append(doc)

    return output


def metrics(ranked, relevant_ids):
    ranked_ids = [d["chunk_id"] for d in ranked[:TOP_K]]
    relevant = set(relevant_ids)

    hits = [1 if cid in relevant else 0 for cid in ranked_ids]

    recall = len(set(ranked_ids) & relevant) / len(relevant) if relevant else 0
    precision = sum(hits) / TOP_K

    reciprocal_rank = 0
    for rank, hit in enumerate(hits, start=1):
        if hit:
            reciprocal_rank = 1 / rank
            break

    dcg = sum(hit / __import__("math").log2(rank + 1)
               for rank, hit in enumerate(hits, start=1))

    ideal_hits = min(len(relevant), TOP_K)
    idcg = sum(1 / __import__("math").log2(rank + 1)
               for rank in range(1, ideal_hits + 1))

    ndcg = dcg / idcg if idcg else 0

    return recall, precision, reciprocal_rank, ndcg


def main():
    dataset = load_eval()
    retriever = HybridRetriever()
    reranker = CrossEncoderReranker()

    aggregate = {
        "Hybrid": [],
        "Hybrid + CrossEncoder": [],
    }

    print("\nFAIR CROSSENCODER ABLATION")
    print("=" * 75)

    for item in dataset:
        query = item["question"]
        relevant_ids = item["relevant_chunk_ids"]

        # Identical candidates for both methods
        candidates = retriever.search(
            query=query,
            top_k=CANDIDATE_K,
            candidate_k=CANDIDATE_K,
        )

        candidates = deduplicate(candidates)

        hybrid_ranked = candidates[:TOP_K]

        reranked = reranker.score_documents(
            query=query,
            documents=candidates,
        )

        reranked = deduplicate(reranked)[:TOP_K]

        hybrid_metrics = metrics(hybrid_ranked, relevant_ids)
        rerank_metrics = metrics(reranked, relevant_ids)

        aggregate["Hybrid"].append(hybrid_metrics)
        aggregate["Hybrid + CrossEncoder"].append(rerank_metrics)

        print(f"\nQuery: {query}")
        print(f"Hybrid:       {hybrid_metrics}")
        print(f"CrossEncoder: {rerank_metrics}")

    print("\nAGGREGATE")
    print("=" * 75)

    for method, values in aggregate.items():
        averages = [
            sum(row[i] for row in values) / len(values)
            for i in range(4)
        ]

        print(
            f"{method:24} "
            f"Recall={averages[0]:.3f} "
            f"Precision={averages[1]:.3f} "
            f"MRR={averages[2]:.3f} "
            f"nDCG={averages[3]:.3f}"
        )


if __name__ == "__main__":
    main()
