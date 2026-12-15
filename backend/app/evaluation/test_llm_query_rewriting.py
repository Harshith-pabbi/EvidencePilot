
import json
import math
import os
import time
from pathlib import Path

from groq import Groq
from app.retrieval.hybrid_search import HybridRetriever

DATASET_PATH = Path("tests/evaluation_dataset.json")

TOP_K = 5
CANDIDATE_K = 15
RRF_K = 60

MODEL = os.getenv(
    "GROQ_MODEL",
    "llama-3.3-70b-versatile"
)

client = Groq(api_key=os.environ["GROQ_API_KEY"])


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


def rewrite_query(question):
    prompt = f"""
You are a search query rewriting component for a scientific-paper
retrieval system.

Rewrite the user's question into one concise search query.

Rules:
- Preserve the original meaning and intent.
- Add useful technical terminology and synonyms when appropriate.
- Do not answer the question.
- Do not invent facts.
- Do not broaden the question into unrelated topics.
- Return only the rewritten query, without explanations.

Question:
{question}
"""

    start = time.perf_counter()

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "You rewrite search queries faithfully."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0,
        max_tokens=100,
    )

    elapsed = time.perf_counter() - start

    rewritten = response.choices[0].message.content.strip()
    rewritten = rewritten.strip('"').strip()

    if not rewritten:
        rewritten = question

    return rewritten, elapsed


def get_chunk_id(doc):
    return doc.get("chunk_id", doc.get("id"))


def reciprocal_rank_fusion(rankings, k=RRF_K):
    scores = {}
    docs_by_id = {}

    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            chunk_id = get_chunk_id(doc)

            if chunk_id is None:
                continue

            scores[chunk_id] = (
                scores.get(chunk_id, 0.0)
                + 1.0 / (k + rank)
            )

            docs_by_id[chunk_id] = doc

    ordered_ids = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    return [
        docs_by_id[chunk_id]
        for chunk_id in ordered_ids
    ]


def evaluate_ranking(ranking, relevant):
    hits = [
        chunk_id for chunk_id in ranking
        if chunk_id in relevant
    ]

    recall = len(hits) / len(relevant) if relevant else 0.0

    reciprocal_rank = 0.0

    for rank, chunk_id in enumerate(ranking, start=1):
        if chunk_id in relevant:
            reciprocal_rank = 1.0 / rank
            break

    dcg = 0.0

    for rank, chunk_id in enumerate(ranking, start=1):
        if chunk_id in relevant:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_count = min(len(relevant), TOP_K)

    ideal_dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )

    ndcg = dcg / ideal_dcg if ideal_dcg else 0.0

    return {
        "recall": recall,
        "mrr": reciprocal_rank,
        "ndcg": ndcg,
    }


def main():
    dataset = load_dataset()

    print("Labeled questions:", len(dataset))
    print("Groq model:", MODEL)

    retriever = HybridRetriever()

    baseline_totals = {
        "recall": 0.0,
        "mrr": 0.0,
        "ndcg": 0.0,
    }

    rewritten_totals = {
        "recall": 0.0,
        "mrr": 0.0,
        "ndcg": 0.0,
    }

    total_rewrite_latency = 0.0
    total_retrieval_latency = 0.0

    for item in dataset:
        question = item["question"]
        relevant = item["relevant"]

        # Baseline retrieval
        start = time.perf_counter()

        baseline_docs = retriever.search(
            query=question,
            top_k=CANDIDATE_K,
            candidate_k=CANDIDATE_K,
        )

        baseline_latency = time.perf_counter() - start

        baseline_ids = [
            get_chunk_id(doc)
            for doc in baseline_docs[:TOP_K]
        ]

        baseline_metrics = evaluate_ranking(
            baseline_ids,
            relevant
        )

        # LLM rewrite
        rewritten_query, rewrite_latency = rewrite_query(question)

        # Retrieve using original and rewritten queries
        start = time.perf_counter()

        original_docs = retriever.search(
            query=question,
            top_k=CANDIDATE_K,
            candidate_k=CANDIDATE_K,
        )

        rewritten_docs = retriever.search(
            query=rewritten_query,
            top_k=CANDIDATE_K,
            candidate_k=CANDIDATE_K,
        )

        fused_docs = reciprocal_rank_fusion(
            [
                original_docs,
                rewritten_docs,
            ]
        )

        retrieval_latency = time.perf_counter() - start

        fused_ids = [
            get_chunk_id(doc)
            for doc in fused_docs[:TOP_K]
        ]

        rewritten_metrics = evaluate_ranking(
            fused_ids,
            relevant
        )

        for metric in baseline_totals:
            baseline_totals[metric] += baseline_metrics[metric]
            rewritten_totals[metric] += rewritten_metrics[metric]

        total_rewrite_latency += rewrite_latency
        total_retrieval_latency += retrieval_latency

        print(f"\n{item['id']} — {question}")
        print("LLM rewrite:", rewritten_query)
        print("Baseline:", baseline_ids, baseline_metrics)
        print("Fused:", fused_ids, rewritten_metrics)
        print(f"Rewrite latency: {rewrite_latency:.3f}s")

    count = len(dataset)

    if count == 0:
        print("No labeled questions found.")
        return

    print("\n========== AGGREGATE RESULTS ==========")

    for name, totals in [
        ("Baseline Hybrid", baseline_totals),
        ("Original + LLM Rewrite Fusion", rewritten_totals),
    ]:
        print("\n" + name)
        print(f"Recall@5: {totals['recall'] / count:.3f}")
        print(f"MRR: {totals['mrr'] / count:.3f}")
        print(f"nDCG@5: {totals['ndcg'] / count:.3f}")

    print("\nAverage LLM rewrite latency:",
          f"{total_rewrite_latency / count:.3f}s")

    print("Average extra retrieval latency:",
          f"{total_retrieval_latency / count:.3f}s")


if __name__ == "__main__":
    main()
