
import json
from pathlib import Path


DATASET_PATH = Path("tests/evaluation_dataset.json")

REQUIRED_FIELDS = {
    "id",
    "question",
    "answerable",
    "expected_answer",
    "relevant_chunk_ids",
    "category",
    "difficulty",
}

VALID_DIFFICULTIES = {"easy", "medium", "hard"}


def main():
    if not DATASET_PATH.exists():
        print(f"Dataset not found: {DATASET_PATH}")
        return

    with DATASET_PATH.open(encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list):
        print("ERROR: Dataset must be a JSON list.")
        return

    errors = []
    seen_ids = set()
    seen_questions = set()

    for index, item in enumerate(dataset):
        location = f"Record {index + 1}"

        if not isinstance(item, dict):
            errors.append(f"{location}: Must be an object.")
            continue

        missing = REQUIRED_FIELDS - item.keys()

        if missing:
            errors.append(
                f"{location}: Missing fields: {sorted(missing)}"
            )
            continue

        question_id = item["id"]
        question = item["question"]
        answerable = item["answerable"]
        expected_answer = item["expected_answer"]
        relevant_ids = item["relevant_chunk_ids"]
        category = item["category"]
        difficulty = item["difficulty"]

        if not isinstance(question_id, str) or not question_id.strip():
            errors.append(f"{location}: Invalid id.")
        elif question_id in seen_ids:
            errors.append(f"{location}: Duplicate id '{question_id}'.")
        else:
            seen_ids.add(question_id)

        if not isinstance(question, str) or not question.strip():
            errors.append(f"{location}: Invalid question.")
        elif question.strip().lower() in seen_questions:
            errors.append(f"{location}: Duplicate question.")
        else:
            seen_questions.add(question.strip().lower())

        if not isinstance(answerable, bool):
            errors.append(f"{location}: answerable must be boolean.")

        if not isinstance(expected_answer, str):
            errors.append(f"{location}: expected_answer must be a string.")
        elif answerable and not expected_answer.strip():
            errors.append(f"{location}: Answerable question needs an answer.")

        if not isinstance(relevant_ids, list):
            errors.append(f"{location}: relevant_chunk_ids must be a list.")
        elif answerable and not relevant_ids:
            errors.append(f"{location}: Answerable question needs evidence.")
        elif not all(
            isinstance(chunk_id, str) and chunk_id.strip()
            for chunk_id in relevant_ids
        ):
            errors.append(f"{location}: Invalid chunk ID entries.")

        if not isinstance(category, str) or not category.strip():
            errors.append(f"{location}: Invalid category.")

        if difficulty not in VALID_DIFFICULTIES:
            errors.append(
                f"{location}: difficulty must be easy, medium, or hard."
            )

    if errors:
        print("\nDATASET VALIDATION FAILED")
        for error in errors:
            print("-", error)
        raise SystemExit(1)

    print("DATASET VALIDATION PASSED")
    print("Total questions:", len(dataset))
    print("Unique question IDs:", len(seen_ids))
    print("Unique questions:", len(seen_questions))
    print("Required metadata validated.")


if __name__ == "__main__":
    main()

