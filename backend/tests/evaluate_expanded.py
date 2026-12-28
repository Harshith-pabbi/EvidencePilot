import json
import math
from pathlib import Path

from app.generation.answer import MIN_RELEVANCE_SCORE, RAGEngine

EVAL_PATH = Path("data/evaluation/expanded_eval_dataset.json")
OUTPUT_PATH = Path("data/evaluation/expanded_eval_results.json")
TOP_K = 5


def deduplicate(ids):
    return list(dict.fromkeys(ids))


def recall_at_k(retrieved, relevant, k):
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def precision_at_k(retrieved, relevant, k):
    if k <= 0:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / k


def reciprocal_rank(retrieved, relevant):
    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved, relevant, k):
    dcg = sum(
        (1.0 if chunk_id in relevant else 0.0) / math.log2(rank + 1)
        for rank, chunk_id in enumerate(retrieved[:k], start=1)
    )
    ideal_count = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return dcg / idcg if idcg else 0.0


def main():
    dataset = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    engine = RAGEngine.__new__(RAGEngine)
    from app.retrieval.hybrid_search import HybridRetriever
    from app.retrieval.reranker import CrossEncoderReranker

    engine.hybrid_retriever = HybridRetriever()
    engine.reranker = CrossEncoderReranker()

    answerable = [item for item in dataset if item["answerable"]]
    unanswerable = [item for item in dataset if not item["answerable"]]

    recalls, precisions, rrs, ndcgs = [], [], [], []
    in_domain_passed = 0
    in_domain_max_scores = []
    ood_rejected = 0
    ood_max_scores = []
    by_category = {}
    records = []

    for item in answerable:
        chunks = engine.retrieve(item["question"], top_k=TOP_K, candidate_k=15)
        rel = engine._evidence_relevance(chunks)
        ids = deduplicate([c["chunk_id"] for c in chunks if c.get("chunk_id")])
        relevant = set(item["relevant_chunk_ids"])

        r = recall_at_k(ids, relevant, TOP_K)
        p = precision_at_k(ids, relevant, TOP_K)
        rr = reciprocal_rank(ids, relevant)
        ndcg = ndcg_at_k(ids, relevant, TOP_K)

        recalls.append(r)
        precisions.append(p)
        rrs.append(rr)
        ndcgs.append(ndcg)
        if rel["decision"] == "continue":
            in_domain_passed += 1
        if rel["max_score"] is not None:
            in_domain_max_scores.append(rel["max_score"])

        cat = item["category"]
        by_category.setdefault(cat, []).append((r, p, rr, ndcg))

        records.append({
            "id": item["id"],
            "category": cat,
            "answerable": True,
            "gate_decision": rel["decision"],
            "max_score": rel["max_score"],
            "recall_at_5": round(r, 4),
            "precision_at_5": round(p, 4),
            "rr": round(rr, 4),
            "ndcg_at_5": round(ndcg, 4),
            "relevant": sorted(relevant),
            "retrieved": ids,
        })

    for item in unanswerable:
        chunks = engine.retrieve(item["question"], top_k=TOP_K, candidate_k=15)
        rel = engine._evidence_relevance(chunks)
        if rel["decision"] == "reject":
            ood_rejected += 1
        if rel["max_score"] is not None:
            ood_max_scores.append(rel["max_score"])
        records.append({
            "id": item["id"],
            "category": item["category"],
            "answerable": False,
            "gate_decision": rel["decision"],
            "reason": rel["reason"],
            "max_score": rel["max_score"],
        })

    n = len(answerable)
    summary = {
        "total_queries": len(dataset),
        "answerable_queries": n,
        "out_of_domain_queries": len(unanswerable),
        "threshold": MIN_RELEVANCE_SCORE,
        "mean_recall_at_5": round(sum(recalls) / n, 4),
        "mean_precision_at_5": round(sum(precisions) / n, 4),
        "mrr": round(sum(rrs) / n, 4),
        "mean_ndcg_at_5": round(sum(ndcgs) / n, 4),
        "in_domain_gate_pass_rate": round(in_domain_passed / n, 4),
        "in_domain_max_score_min": round(min(in_domain_max_scores), 4),
        "in_domain_max_score_max": round(max(in_domain_max_scores), 4),
        "ood_abstention_rate": round(ood_rejected / len(unanswerable), 4),
        "ood_max_score_min": round(min(ood_max_scores), 4),
        "ood_max_score_max": round(max(ood_max_scores), 4),
        "by_category": {
            cat: {
                "count": len(vals),
                "recall_at_5": round(sum(v[0] for v in vals) / len(vals), 4),
                "precision_at_5": round(sum(v[1] for v in vals) / len(vals), 4),
                "mrr": round(sum(v[2] for v in vals) / len(vals), 4),
                "ndcg_at_5": round(sum(v[3] for v in vals) / len(vals), 4),
            }
            for cat, vals in sorted(by_category.items())
        },
    }

    OUTPUT_PATH.write_text(
        json.dumps({"summary": summary, "results": records}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
