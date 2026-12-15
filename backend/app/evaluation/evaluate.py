
import json
from pathlib import Path

from app.retrieval.vector_store import VectorStore


BACKEND_DIR = Path(__file__).resolve().parents[2]
DATASET_PATH = BACKEND_DIR / "tests" / "evaluation_dataset.json"


def evaluate():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    vector_store = VectorStore()
    vector_store.load_index()

    total = len(dataset)
    passed = 0

    print("\nEvidencePilot Retrieval Evaluation")
    print("=" * 40)

    for item in dataset:
        question = item["question"]
        expected_terms = item["expected_terms"]

        results = vector_store.search(question, top_k=5)

        retrieved_text = " ".join(
            str(chunk.get("text", chunk.get("content", "")))
            if isinstance(chunk, dict)
            else str(chunk)
            for chunk in results
        ).lower()

        matched_terms = [
            term for term in expected_terms
            if term.lower() in retrieved_text
        ]

        term_coverage = len(matched_terms) / len(expected_terms)

        # This is a heuristic, not a ground-truth retrieval metric.
        success = term_coverage >= 0.5

        if success:
            passed += 1

        print(f"\n[{item['id']}] {question}")
        print(f"Matched terms: {matched_terms}")
        print(f"Term coverage: {term_coverage:.0%}")
        print(f"Result: {'PASS' if success else 'FAIL'}")

    print("\n" + "=" * 40)
    print(f"Cases passed: {passed}/{total}")
    print(f"Heuristic pass rate: {passed / total:.1%}")


if __name__ == "__main__":
    evaluate()
