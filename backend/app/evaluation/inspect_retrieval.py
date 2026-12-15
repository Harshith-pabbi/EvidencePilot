
import json
from pathlib import Path

from app.retrieval.vector_store import VectorStore

BACKEND_DIR = Path(__file__).resolve().parents[2]
DATASET_PATH = BACKEND_DIR / "tests" / "evaluation_dataset.json"

with open(DATASET_PATH, encoding="utf-8") as f:
    dataset = json.load(f)

store = VectorStore()
store.load_index()

for item in dataset:
    print("\n" + "=" * 80)
    print(item["id"], item["question"])

    results = store.search(item["question"], top_k=5)

    for rank, chunk in enumerate(results, start=1):
        if isinstance(chunk, dict):
            print(
                f"\nRank: {rank}"
                f"\nChunk ID: {chunk.get('chunk_id')}"
                f"\nPage: {chunk.get('page')}"
                f"\nText: {chunk.get('text', '')[:500]}"
            )
        else:
            print(f"\nRank: {rank}\n{str(chunk)[:500]}")
