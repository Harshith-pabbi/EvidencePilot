
import json
from pathlib import Path

from app.retrieval.hybrid_search import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker

DATA_PATH = Path("data/retrieval_eval.json")
TOP_K = 5
CANDIDATE_K = 20


def main():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    retriever = HybridRetriever()
    reranker = CrossEncoderReranker()

    print("\nRETRIEVAL ERROR ANALYSIS")
    print("=" * 80)

    for item in dataset:
        query = item["question"]
        relevant = set(item["relevant_chunk_ids"])

        candidates = retriever.search(
            query=query,
            top_k=CANDIDATE_K,
            candidate_k=CANDIDATE_K,
        )

        ranked = reranker.score_documents(
            query=query,
            documents=candidates,
        )

        retrieved = ranked[:TOP_K]
        retrieved_ids = [doc["chunk_id"] for doc in retrieved]

        retrieved_set = set(retrieved_ids)

        false_positives = retrieved_set - relevant
        false_negatives = relevant - retrieved_set

        print(f"\nQUERY: {query}")
        print(f"Relevant:       {sorted(relevant)}")
        print(f"Retrieved:      {retrieved_ids}")
        print(f"False positives: {sorted(false_positives)}")
        print(f"False negatives: {sorted(false_negatives)}")

        if false_positives:
            print("\nFalse positive text:")
            for doc in retrieved:
                if doc["chunk_id"] in false_positives:
                    print(f"- {doc['chunk_id']}: {doc.get('text', '')[:300]}")


if __name__ == "__main__":
    main()
