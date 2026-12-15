
import json
import re
import math
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

from app.retrieval.hybrid_search import HybridRetriever
from app.retrieval.vector_store import MODEL_NAME


DATASET_FILE = Path("tests/evaluation_dataset.json")
CHUNKS_FILE = Path("data/processed/chunks.json")

TOP_K = 5
CANDIDATE_K = 15
RRF_K = 60


def tokenize(text):
    return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())


def extract_headings(text):
    pattern = re.compile(
        r"^\s*(\d+(?:\.\d+)+)\s+([A-Z][^\n]{2,100})\s*$",
        re.MULTILINE,
    )

    return [
        f"{number} {title.strip()}"
        for number, title in pattern.findall(text)
    ]


def attach_section_context(chunks):
    enriched = []
    current_heading = None
    current_source = None

    for chunk in chunks:
        text = chunk["text"]
        source = chunk.get("source")

        if source != current_source:
            current_source = source
            current_heading = None

        headings = extract_headings(text)

        # Track the most recent heading in document order.
        if headings:
            current_heading = headings[-1]

        copy = chunk.copy()

        if current_heading:
            copy["retrieval_text"] = (
                f"Section context: {current_heading}\n\n"
                f"{text}"
            )
        else:
            copy["retrieval_text"] = text

        enriched.append(copy)

    return enriched


def reciprocal_rank(results, relevant_ids):
    for rank, result in enumerate(results, start=1):
        if result["chunk_id"] in relevant_ids:
            return 1.0 / rank

    return 0.0


def recall_at_k(results, relevant_ids, k=5):
    if not relevant_ids:
        return 0.0

    retrieved = {
        result["chunk_id"]
        for result in results[:k]
    }

    return len(retrieved & relevant_ids) / len(relevant_ids)


def ndcg_at_k(results, relevant_ids, k=5):
    dcg = 0.0

    for rank, result in enumerate(results[:k], start=1):
        relevance = int(result["chunk_id"] in relevant_ids)

        if relevance:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_relevant = min(len(relevant_ids), k)

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant + 1)
    )

    return dcg / idcg if idcg else 0.0


def evaluate(results, relevant_ids):
    return {
        "recall": recall_at_k(results, relevant_ids, TOP_K),
        "mrr": reciprocal_rank(results, relevant_ids),
        "ndcg": ndcg_at_k(results, relevant_ids, TOP_K),
    }


def hybrid_rrf(query, dense_results, bm25, documents):
    bm25_scores = bm25.get_scores(tokenize(query))

    bm25_indices = sorted(
        range(len(bm25_scores)),
        key=lambda idx: bm25_scores[idx],
        reverse=True,
    )[:CANDIDATE_K]

    fused_scores = {}
    result_map = {}

    for rank, doc in enumerate(dense_results, start=1):
        chunk_id = doc["chunk_id"]

        fused_scores[chunk_id] = (
            fused_scores.get(chunk_id, 0.0)
            + 1.0 / (RRF_K + rank)
        )

        result_map[chunk_id] = doc

    for rank, idx in enumerate(bm25_indices, start=1):
        doc = documents[idx]
        chunk_id = doc["chunk_id"]

        fused_scores[chunk_id] = (
            fused_scores.get(chunk_id, 0.0)
            + 1.0 / (RRF_K + rank)
        )

        result_map[chunk_id] = doc

    ranked_ids = sorted(
        fused_scores,
        key=fused_scores.get,
        reverse=True,
    )

    return [
        {
            **result_map[chunk_id],
            "score": fused_scores[chunk_id],
            "retrieval_method": "context_experiment_rrf",
        }
        for chunk_id in ranked_ids[:TOP_K]
    ]


def mean(values):
    return sum(values) / len(values) if values else 0.0


def mean_metric(rows, metric_name):
    return mean([row[metric_name] for row in rows])


def main():
    with open(CHUNKS_FILE, encoding="utf-8") as file:
        original_chunks = json.load(file)

    with open(DATASET_FILE, encoding="utf-8") as file:
        dataset = json.load(file)

    valid_questions = [
        item
        for item in dataset
        if item.get("relevant_chunk_ids")
    ]

    print("Labeled questions:", len(valid_questions))
    print("Original chunks:", len(original_chunks))

    print("\nInitializing baseline Hybrid retriever...")
    baseline = HybridRetriever()

    print("\nPreparing section-context chunks...")
    context_chunks = attach_section_context(original_chunks)

    model = SentenceTransformer(MODEL_NAME)

    context_texts = [
        chunk["retrieval_text"]
        for chunk in context_chunks
    ]

    print("\nEmbedding contextual passages...")

    embeddings = model.encode(
        context_texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    context_index = faiss.IndexFlatIP(
        embeddings.shape[1]
    )

    context_index.add(embeddings)

    bm25 = BM25Okapi(
        [
            tokenize(chunk["retrieval_text"])
            for chunk in context_chunks
        ]
    )

    baseline_metrics = []
    context_metrics = []

    print("\nRunning evaluation...")

    for item in valid_questions:
        query = item["question"]
        relevant_ids = set(item["relevant_chunk_ids"])

        baseline_results = baseline.search(
            query=query,
            top_k=CANDIDATE_K,
            candidate_k=CANDIDATE_K,
        )[:TOP_K]

        query_embedding = model.encode(
            [query],
            normalize_embeddings=True,
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32,
        )

        scores, indices = context_index.search(
            query_embedding,
            CANDIDATE_K,
        )

        dense_candidates = [
            context_chunks[idx].copy()
            for idx in indices[0]
            if idx >= 0
        ]

        contextual_results = hybrid_rrf(
            query,
            dense_candidates,
            bm25,
            context_chunks,
        )

        baseline_result = evaluate(
            baseline_results,
            relevant_ids,
        )

        contextual_result = evaluate(
            contextual_results,
            relevant_ids,
        )

        baseline_metrics.append(baseline_result)
        context_metrics.append(contextual_result)

        print(f"\n{item.get('id')} — {query}")

        print(
            "Baseline Hybrid:",
            [x["chunk_id"] for x in baseline_results],
            baseline_result,
        )

        print(
            "Context Hybrid:",
            [x["chunk_id"] for x in contextual_results],
            contextual_result,
        )

    print("\n========== AGGREGATE RESULTS ==========")

    print("\nBaseline Hybrid")
    print(
        "Recall@5:",
        round(mean_metric(baseline_metrics, "recall"), 3),
    )
    print(
        "MRR:",
        round(mean_metric(baseline_metrics, "mrr"), 3),
    )
    print(
        "nDCG@5:",
        round(mean_metric(baseline_metrics, "ndcg"), 3),
    )

    print("\nSection-Context Hybrid")
    print(
        "Recall@5:",
        round(mean_metric(context_metrics, "recall"), 3),
    )
    print(
        "MRR:",
        round(mean_metric(context_metrics, "mrr"), 3),
    )
    print(
        "nDCG@5:",
        round(mean_metric(context_metrics, "ndcg"), 3),
    )


if __name__ == "__main__":
    main()
