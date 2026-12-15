import json
import math
from pathlib import Path

from app.retrieval.hybrid_search import HybridRetriever, tokenize
from app.retrieval.reranker import CrossEncoderReranker


DATASET_PATH = Path("data/retrieval_eval.json")
K = 5
CANDIDATE_K = 15


def unique_by_id(docs):
    seen = set()
    output = []

    for doc in docs:
        chunk_id = doc.get("chunk_id")

        if chunk_id is None or chunk_id in seen:
            continue

        seen.add(chunk_id)
        output.append(doc)

    return output


def recall_at_k(retrieved, relevant, k):
    if not relevant:
        return 0.0

    found = {doc["chunk_id"] for doc in retrieved[:k]}
    return len(found & relevant) / len(relevant)


def precision_at_k(retrieved, relevant, k):
    found = {doc["chunk_id"] for doc in retrieved[:k]}
    return len(found & relevant) / k


def reciprocal_rank(retrieved, relevant):
    for rank, doc in enumerate(retrieved, start=1):
        if doc["chunk_id"] in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved, relevant, k):
    dcg = 0.0

    for rank, doc in enumerate(retrieved[:k], start=1):
        gain = 1 if doc["chunk_id"] in relevant else 0
        dcg += gain / math.log2(rank + 1)

    ideal_count = min(len(relevant), k)
    idcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )

    return dcg / idcg if idcg else 0.0


def evaluate_method(dataset, retrieval_function):
    metrics = {
        "recall": [],
        "precision": [],
        "rr": [],
        "ndcg": [],
    }

    for item in dataset:
        relevant = set(item["relevant_chunk_ids"])
        docs = unique_by_id(retrieval_function(item["question"]))

        metrics["recall"].append(recall_at_k(docs, relevant, K))
        metrics["precision"].append(precision_at_k(docs, relevant, K))
        metrics["rr"].append(reciprocal_rank(docs, relevant))
        metrics["ndcg"].append(ndcg_at_k(docs, relevant, K))

    return {
        name: sum(values) / len(values)
        for name, values in metrics.items()
    }


def main():
    with DATASET_PATH.open("r", encoding="utf-8") as f:
        dataset = json.load(f)

    if not dataset:
        raise ValueError("Evaluation dataset is empty")

    hybrid = HybridRetriever()
    vector_store = hybrid.vector_store
    reranker = CrossEncoderReranker()

    documents = hybrid.documents

    def dense_search(query):
        return vector_store.search(query=query, top_k=K)

    def bm25_search(query):
        scores = hybrid.bm25.get_scores(tokenize(query))
        indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:K]

        return [documents[i].copy() for i in indices]

    def hybrid_search(query):
        return hybrid.search(
            query=query,
            top_k=K,
            candidate_k=CANDIDATE_K
        )

    def hybrid_reranked(query):
        candidates = hybrid.search(
            query=query,
            top_k=CANDIDATE_K,
            candidate_k=CANDIDATE_K
        )

        return reranker.score_documents(query, candidates)[:K]

    methods = {
        "Dense": dense_search,
        "BM25": bm25_search,
        "Hybrid_RRF": hybrid_search,
        "Hybrid_RRF_CrossEncoder": hybrid_reranked,
    }

    print("\nRETRIEVAL EXPERIMENT")
    print("=" * 78)

    results = {}

    for method_name, function in methods.items():
        print(f"\nEvaluating {method_name} ...")
        results[method_name] = evaluate_method(dataset, function)

    print("\nAGGREGATE COMPARISON")
    print("=" * 78)
    print(
        f"{'Method':30} {'Recall@5':>10} {'Prec@5':>10} "
        f"{'MRR':>10} {'nDCG@5':>10}"
    )

    for method_name, scores in results.items():
        print(
            f"{method_name:30} "
            f"{scores['recall']:10.3f} "
            f"{scores['precision']:10.3f} "
            f"{scores['rr']:10.3f} "
            f"{scores['ndcg']:10.3f}"
        )


if __name__ == "__main__":
    main()
