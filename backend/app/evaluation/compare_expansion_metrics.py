
import json
import math
import statistics
from pathlib import Path

from app.retrieval.hybrid_search import HybridRetriever

DATASET_PATH = Path("tests/evaluation_dataset.json")
TOP_K = 5
CANDIDATE_K = 15
RRF_K = 60

EXPANSIONS = {
    "position-wise feed-forward network":
        "FFN two linear transformations ReLU independently at each token position",
    "self-attention":
        "queries keys values attention mechanism sequence representation",
    "scaled dot-product attention":
        "square root key dimension dk variance gradients",
    "multi-head attention":
        "parallel attention heads projections representation subspaces",
    "positional encoding":
        "position information sine cosine sequence order",
    "label smoothing":
        "training confidence distribution regularization",
}


def rewrite_query(query):
    lower = query.lower()
    for phrase, expansion in EXPANSIONS.items():
        if phrase in lower:
            return query + " " + expansion
    return query


def metrics(ranking, relevant):
    top5 = ranking[:TOP_K]

    recall = (
        len(set(top5) & relevant) / len(relevant)
        if relevant else 0.0
    )

    rr = next(
        (1 / rank for rank, cid in enumerate(ranking, 1)
         if cid in relevant),
        0.0
    )

    dcg = sum(
        1 / math.log2(rank + 1)
        for rank, cid in enumerate(top5, 1)
        if cid in relevant
    )

    ideal_count = min(len(relevant), TOP_K)
    idcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )

    return {
        "recall": recall,
        "mrr": rr,
        "ndcg": dcg / idcg if idcg else 0.0,
    }


def main():
    with open(DATASET_PATH, encoding="utf-8") as f:
        dataset = json.load(f)

    if isinstance(dataset, dict):
        dataset = dataset.get("questions", dataset.get("data", []))

    dataset = [
        item for item in dataset
        if item.get("answerable", True)
        and item.get("relevant_chunk_ids")
    ]

    retriever = HybridRetriever()

    totals = {
        "baseline": {"recall": [], "mrr": [], "ndcg": []},
        "expanded": {"recall": [], "mrr": [], "ndcg": []},
    }

    print("Evaluating", len(dataset), "answerable questions")
    print("Recall@5 | MRR@15 | nDCG@5")
    print("=" * 80)

    for item in dataset:
        qid = item.get("id", "?")
        query = item["question"]
        relevant = set(item["relevant_chunk_ids"])

        expanded_query = rewrite_query(query)

        baseline_docs = retriever.search(
            query=query,
            top_k=CANDIDATE_K,
            candidate_k=CANDIDATE_K,
            rrf_k=RRF_K,
        )

        expanded_docs = retriever.search(
            query=expanded_query,
            top_k=CANDIDATE_K,
            candidate_k=CANDIDATE_K,
            rrf_k=RRF_K,
        )

        baseline_ids = [d["chunk_id"] for d in baseline_docs]
        expanded_ids = [d["chunk_id"] for d in expanded_docs]

        bm = metrics(baseline_ids, relevant)
        em = metrics(expanded_ids, relevant)

        for key in bm:
            totals["baseline"][key].append(bm[key])
            totals["expanded"][key].append(em[key])

        print(
            f"{qid}: "
            f"Recall {bm['recall']:.2f}->{em['recall']:.2f} | "
            f"MRR {bm['mrr']:.2f}->{em['mrr']:.2f} | "
            f"nDCG {bm['ndcg']:.2f}->{em['ndcg']:.2f}"
        )

        if bm != em:
            print("  Baseline:", baseline_ids[:5])
            print("  Expanded:", expanded_ids[:5])

    print("\n" + "=" * 80)
    print("AGGREGATE RESULTS")

    for name in ("baseline", "expanded"):
        print("\n", name.upper())
        for metric_name, values in totals[name].items():
            print(f"{metric_name}: {statistics.mean(values):.4f}")

    print("\nDELTA (expanded - baseline)")
    for metric_name in totals["baseline"]:
        b = statistics.mean(totals["baseline"][metric_name])
        e = statistics.mean(totals["expanded"][metric_name])
        print(f"{metric_name}: {e - b:+.4f}")


if __name__ == "__main__":
    main()
