
import json
import math
from pathlib import Path

from app.retrieval.hybrid_search import HybridRetriever, tokenize
from app.retrieval.reranker import CrossEncoderReranker

DATA_PATH = Path("data/retrieval_eval_graded.json")
TOP_K = 5
CANDIDATE_K = 20


def deduplicate(docs):
    seen = set()
    result = []

    for doc in docs:
        cid = doc.get("chunk_id")
        if cid not in seen:
            seen.add(cid)
            result.append(doc)

    return result


def dcg(grades):
    return sum(
        (2**grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(grades, start=1)
    )


def evaluate(ranked, relevance):
    ranked = deduplicate(ranked)[:TOP_K]

    grades = [
        relevance.get(doc["chunk_id"], 0)
        for doc in ranked
    ]

    relevant_count = sum(
        grade > 0 for grade in relevance.values()
    )

    hits = sum(grade > 0 for grade in grades)

    precision = hits / TOP_K
    recall = hits / relevant_count if relevant_count else 0

    rr = 0
    for rank, grade in enumerate(grades, start=1):
        if grade > 0:
            rr = 1 / rank
            break

    ap_sum = 0
    hit_count = 0

    for rank, grade in enumerate(grades, start=1):
        if grade > 0:
            hit_count += 1
            ap_sum += hit_count / rank

    # AP denominator is the total judged-relevant count.
    ap = ap_sum / relevant_count if relevant_count else 0

    ideal = sorted(relevance.values(), reverse=True)[:TOP_K]
    idcg = dcg(ideal)
    ndcg = dcg(grades) / idcg if idcg else 0

    return precision, recall, rr, ndcg, ap


def main():
    with open(DATA_PATH, encoding="utf-8") as f:
        dataset = json.load(f)

    hybrid = HybridRetriever()
    reranker = CrossEncoderReranker()

    vector_store = hybrid.vector_store
    documents = hybrid.documents
    bm25 = hybrid.bm25

    methods = [
        "Dense",
        "BM25",
        "Hybrid RRF",
        "Hybrid + CrossEncoder",
    ]

    results = {method: [] for method in methods}

    for item in dataset:
        query = item["question"]
        relevance = item["relevance"]

        # Dense retrieval
        dense = vector_store.search(
            query=query,
            top_k=TOP_K,
        )

        # BM25 retrieval
        scores = bm25.get_scores(tokenize(query))
        indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )[:TOP_K]

        bm25_docs = [documents[i].copy() for i in indices]

        # Hybrid RRF candidates
        hybrid_candidates = hybrid.search(
            query=query,
            top_k=CANDIDATE_K,
            candidate_k=CANDIDATE_K,
        )

        hybrid_top5 = hybrid_candidates[:TOP_K]

        # CrossEncoder reranks the exact same hybrid candidate pool
        reranked = reranker.score_documents(
            query=query,
            documents=hybrid_candidates,
        )[:TOP_K]

        ranked_by_method = {
            "Dense": dense,
            "BM25": bm25_docs,
            "Hybrid RRF": hybrid_top5,
            "Hybrid + CrossEncoder": reranked,
        }

        for method, ranked in ranked_by_method.items():
            results[method].append(
                evaluate(ranked, relevance)
            )

    print("\nGRADED RETRIEVAL COMPARISON")
    print("=" * 95)
    print(
        f"{'Method':24} {'P@5':>8} {'R@5':>8} "
        f"{'MRR':>8} {'nDCG@5':>8} {'MAP':>8}"
    )

    for method in methods:
        rows = results[method]

        averages = [
            sum(row[i] for row in rows) / len(rows)
            for i in range(5)
        ]

        print(
            f"{method:24} "
            f"{averages[0]:8.3f} "
            f"{averages[1]:8.3f} "
            f"{averages[2]:8.3f} "
            f"{averages[3]:8.3f} "
            f"{averages[4]:8.3f}"
        )


if __name__ == "__main__":
    main()
