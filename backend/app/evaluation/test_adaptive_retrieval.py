
import json
import math
import time
from pathlib import Path

from app.retrieval.hybrid_search import HybridRetriever

DATASET_PATH = Path("tests/evaluation_dataset.json")

TOP_K = 5
CANDIDATE_K = 15
RRF_K = 60

# Controlled expansion terms from the previous experiment.
QUERY_EXPANSIONS = {
    "self-attention": (
        "self-attention queries keys values attention mechanism "
        "sequence representation"
    ),
    "scaled dot-product attention": (
        "scaled dot-product attention square root key dimension "
        "dk variance gradients"
    ),
    "position-wise feed-forward network": (
        "position-wise feed-forward network FFN two linear transformations "
        "ReLU independently at each token position"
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


def expand_query(query):
    lower_query = query.lower()

    for phrase, expansion in QUERY_EXPANSIONS.items():
        if phrase in lower_query:
            return query + " " + expansion

    return query


def get_chunk_id(doc):
    return doc.get("chunk_id", doc.get("id"))


def rrf_fusion(rankings, k=RRF_K):
    scores = {}
    docs = {}

    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            chunk_id = get_chunk_id(doc)

            if chunk_id is None:
                continue

            scores[chunk_id] = (
                scores.get(chunk_id, 0.0)
                + 1.0 / (k + rank)
            )

            docs[chunk_id] = doc

    ordered = sorted(scores, key=scores.get, reverse=True)

    return [docs[chunk_id] for chunk_id in ordered]


def metrics(ranking, relevant):
    hits = [chunk for chunk in ranking if chunk in relevant]

    recall = len(hits) / len(relevant) if relevant else 0.0

    mrr = 0.0
    for rank, chunk in enumerate(ranking, start=1):
        if chunk in relevant:
            mrr = 1.0 / rank
            break

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, chunk in enumerate(ranking, start=1)
        if chunk in relevant
    )

    ideal_count = min(len(relevant), TOP_K)

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )

    ndcg = dcg / idcg if idcg else 0.0

    return {
        "recall": recall,
        "mrr": mrr,
        "ndcg": ndcg,
    }


def route_query(query, baseline_docs):
    """
    Experimental routing heuristic.

    Routes queries with a known expansion phrase to expanded retrieval.
    Also routes when baseline candidate overlap is low.

    This is not calibrated confidence.
    """

    expanded = expand_query(query)

    # If a curated expansion exists, use it.
    if expanded != query:
        return "expanded", expanded

    # Otherwise inspect unique candidate chunk coverage.
    ids = [get_chunk_id(doc) for doc in baseline_docs]
    unique_ids = len(set(ids))

    if unique_ids < min(5, len(ids)):
        return "expanded", expanded

    return "baseline", query


def run_retrieval(retriever, query):
    return retriever.search(
        query=query,
        top_k=CANDIDATE_K,
        candidate_k=CANDIDATE_K,
    )


def main():
    dataset = load_dataset()

    print("Labeled questions:", len(dataset))
    retriever = HybridRetriever()

    systems = {
        "Baseline Hybrid": {"recall": 0, "mrr": 0, "ndcg": 0},
        "Always Expanded": {"recall": 0, "mrr": 0, "ndcg": 0},
        "Adaptive": {"recall": 0, "mrr": 0, "ndcg": 0},
    }

    route_counts = {"baseline": 0, "expanded": 0}
    total_baseline_latency = 0.0
    total_expanded_latency = 0.0
    total_adaptive_latency = 0.0

    for item in dataset:
        question = item["question"]
        relevant = item["relevant"]

        # Baseline
        start = time.perf_counter()
        baseline_docs = run_retrieval(retriever, question)
        baseline_latency = time.perf_counter() - start

        baseline_ids = [
            get_chunk_id(doc) for doc in baseline_docs[:TOP_K]
        ]

        baseline_metrics = metrics(baseline_ids, relevant)

        # Always-expanded strategy
        expanded_query = expand_query(question)

        start = time.perf_counter()

        if expanded_query != question:
            expanded_docs = run_retrieval(retriever, expanded_query)
            fused_docs = rrf_fusion([baseline_docs, expanded_docs])
        else:
            fused_docs = baseline_docs

        expanded_latency = time.perf_counter() - start

        expanded_ids = [
            get_chunk_id(doc) for doc in fused_docs[:TOP_K]
        ]

        expanded_metrics = metrics(expanded_ids, relevant)

        # Adaptive strategy
        route, routed_query = route_query(question, baseline_docs)
        route_counts[route] += 1

        start = time.perf_counter()

        if route == "expanded" and routed_query != question:
            routed_docs = run_retrieval(retriever, routed_query)
            adaptive_docs = rrf_fusion([baseline_docs, routed_docs])
        else:
            adaptive_docs = baseline_docs

        adaptive_latency = time.perf_counter() - start

        adaptive_ids = [
            get_chunk_id(doc) for doc in adaptive_docs[:TOP_K]
        ]

        adaptive_metrics = metrics(adaptive_ids, relevant)

        for name, result in [
            ("Baseline Hybrid", baseline_metrics),
            ("Always Expanded", expanded_metrics),
            ("Adaptive", adaptive_metrics),
        ]:
            for metric in systems[name]:
                systems[name][metric] += result[metric]

        total_baseline_latency += baseline_latency
        total_expanded_latency += expanded_latency
        total_adaptive_latency += adaptive_latency

        print(f"\n{item['id']} — {question}")
        print("Route:", route)
        print("Baseline:", baseline_ids, baseline_metrics)
        print("Expanded:", expanded_ids, expanded_metrics)
        print("Adaptive:", adaptive_ids, adaptive_metrics)

    count = len(dataset)

    if count == 0:
        print("No labeled questions found.")
        return

    print("\n========== AGGREGATE RESULTS ==========")

    for name, totals in systems.items():
        print("\n" + name)

        for metric_name, total in totals.items():
            print(f"{metric_name}: {total / count:.3f}")

    print("\nRouting counts:", route_counts)
    print("Average baseline retrieval:", f"{total_baseline_latency / count:.4f}s")
    print("Average always-expanded retrieval:", f"{total_expanded_latency / count:.4f}s")
    print("Average adaptive retrieval:", f"{total_adaptive_latency / count:.4f}s")


if __name__ == "__main__":
    main()
