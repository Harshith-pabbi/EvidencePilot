import json
from pathlib import Path

from app.retrieval.hybrid_search import HybridRetriever

DATA_PATH = Path("data/retrieval_eval.json")


def main():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    retriever = HybridRetriever()
    documents = retriever.documents

    chunk_map = {
        doc["chunk_id"]: doc
        for doc in documents
    }

    print("\nEVALUATION LABEL INSPECTION")
    print("=" * 80)

    for item in dataset:
        print(f"\nQUESTION: {item['question']}")
        print(f"Current labels: {item['relevant_chunk_ids']}")

        for chunk_id in item["relevant_chunk_ids"]:
            doc = chunk_map.get(chunk_id)

            if doc:
                print(f"\n--- {chunk_id} ---")
                print(doc.get("text", ""))
            else:
                print(f"\nMissing chunk: {chunk_id}")


if __name__ == "__main__":
    main()