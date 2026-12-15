
import json
from pathlib import Path

CHUNKS_FILE = Path("data/processed/chunks.json")
DATASET_FILE = Path("tests/evaluation_dataset.json")


def main():

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    with open(DATASET_FILE, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    corpus_ids = {
        chunk["chunk_id"]
        for chunk in chunks
    }

    errors = []

    for question in dataset:

        question_id = question["id"]

        relevant_ids = question.get(
            "relevant_chunk_ids", []
        )

        for chunk_id in relevant_ids:

            if chunk_id not in corpus_ids:
                errors.append(
                    f"{question_id}: Invalid chunk ID '{chunk_id}'"
                )

    print("\nEvidencePilot Corpus Validation")
    print("=" * 45)

    print(f"Corpus chunks: {len(corpus_ids)}")
    print(f"Evaluation questions: {len(dataset)}")

    if errors:

        print("\nVALIDATION FAILED")

        for error in errors:
            print(error)

    else:

        print("\nVALIDATION PASSED")
        print("All relevant chunk IDs exist in the corpus.")


if __name__ == "__main__":
    main()
