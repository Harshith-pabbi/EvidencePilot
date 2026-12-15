import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from app.generation.answer import RAGEngine, GROQ_MODEL


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "tests" / "evaluation_dataset.json"
OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "answer_quality_results.json"
)


# ---------------------------------------------------------
# Utility functions
# ---------------------------------------------------------

def chunk_to_text(chunk, index):
    if isinstance(chunk, dict):
        chunk_id = chunk.get("chunk_id", f"retrieved_{index}")
        source = chunk.get("source", "Unknown")
        page = chunk.get("page", "Unknown")

        text = (
            chunk.get("text")
            or chunk.get("content")
            or chunk.get("chunk")
            or str(chunk)
        )

        return (
            f"[Source {index}: {source}; "
            f"chunk_id={chunk_id}; page={page}]\n{text}"
        )

    return f"[Source {index}: Unknown]\n{str(chunk)}"


def is_abstention(answer):
    patterns = [
        "could not find relevant evidence",
        "does not contain enough information",
        "not enough information",
        "cannot determine from the provided context",
        "context does not provide",
        "unable to answer from the provided context",
        "i cannot answer",
        "i can't answer",
        "i don't have enough evidence",
        "insufficient evidence",
        "cannot answer from the provided evidence",
        "cannot be derived from the given evidence",
    ]

    normalized = answer.lower()

    return any(pattern in normalized for pattern in patterns)


def extract_json(text):
    text = (text or "").strip()

    # Remove optional Markdown code fences.
    if text.startswith("```"):
        text = re.sub(
            r"^```(?:json)?\s*",
            "",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(r"\s*```$", "", text)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)

    if not match:
        raise ValueError("Judge did not return valid JSON")

    return json.loads(match.group(0))


def extract_citation_numbers(answer):
    return [
        int(number)
        for number in re.findall(
            r"(?:\[|【)\s*Source\s*(\d+)\s*(?:\]|】)",
            answer,
            flags=re.IGNORECASE,
        )
    ]


def validate_citations(answer, chunk_count):
    citation_numbers = extract_citation_numbers(answer)

    valid_indices = all(
        1 <= number <= chunk_count
        for number in citation_numbers
    )

    return {
        "has_citations": bool(citation_numbers),
        "citation_numbers": citation_numbers,
        "all_indices_in_range": valid_indices,
        "valid": bool(citation_numbers) and valid_indices,
    }


def safe_rate(numerator, denominator):
    if denominator == 0:
        return None

    return round(numerator / denominator, 4)


def mean_boolean(items, field):
    values = [
        item.get("judge", {}).get(field)
        for item in items
        if isinstance(item.get("judge", {}).get(field), bool)
    ]

    if not values:
        return None

    return round(mean(values), 4)


# ---------------------------------------------------------
# Retry and checkpoint helpers
# ---------------------------------------------------------
MAX_API_RETRIES = 4
BASE_RETRY_SECONDS = 8
MAX_RETRY_SECONDS = 90


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def is_rate_limit_error(exc):
    if getattr(exc, "status_code", None) == 429:
        return True
    message = str(exc).lower()
    return "rate_limit" in message or "rate limit" in message or "error code: 429" in message


def retry_after_seconds(exc):
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers:
        value = headers.get("retry-after") or headers.get("Retry-After")
        if value:
            try:
                return max(1.0, float(value))
            except (TypeError, ValueError):
                pass
    return None


def call_with_retry(function, label):
    for attempt in range(MAX_API_RETRIES + 1):
        try:
            return function()
        except Exception as exc:
            if not is_rate_limit_error(exc) or attempt >= MAX_API_RETRIES:
                raise
            delay = retry_after_seconds(exc)
            if delay is None:
                delay = min(BASE_RETRY_SECONDS * (2 ** attempt), MAX_RETRY_SECONDS)
            print(f"{label}: rate limited; retrying in {delay:.1f}s ({attempt + 1}/{MAX_API_RETRIES})")
            time.sleep(delay)


def save_checkpoint(results, total, status="in_progress"):
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "evaluation_metadata": {
            "evaluator": "LLM-as-judge",
            "model": GROQ_MODEL,
            "dataset_path": str(DATASET_PATH),
            "status": status,
            "updated_at_utc": utc_now(),
            "warning": "LLM judge metrics are estimates, not ground truth. Manually review a representative sample.",
        },
        "progress": {"completed_records": len(results), "total_questions": total},
        "results": results,
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)


# ---------------------------------------------------------
# LLM-as-judge evaluation
# ---------------------------------------------------------

def judge_answer(
    engine,
    question,
    answerable,
    expected_answer,
    answer,
    context,
):
    reference_section = (
        f"Reference answer:\n{expected_answer}"
        if expected_answer
        else "No reference answer was supplied."
    )

    judge_prompt = f"""
You are evaluating an evidence-grounded RAG system.

Evaluate the generated answer strictly against the retrieved context.

Question:
{question}

Answerability label from the evaluation dataset:
{answerable}

{reference_section}

Generated answer:
{answer}

Retrieved context:
{context}

Return ONLY valid JSON:

{{
  "correct": true,
  "grounded": true,
  "abstained_appropriately": true,
  "unsupported_claims": [],
  "reason": "short explanation"
}}

Evaluation rules:

1. Correctness:
   - For answerable questions, assess whether the answer conveys
     the essential facts accurately.
   - For unanswerable questions, assess whether the system
     avoids asserting unsupported facts.

2. Groundedness:
   - Every factual claim must be supported by retrieved context.
   - Do not use outside knowledge.
   - A citation marker alone does not prove support.

3. Appropriate abstention:
   - For unanswerable questions, true only when the answer
     clearly declines to assert unsupported information.
   - For answerable questions, true when it gives a substantive
     evidence-based answer.

4. Unsupported claims:
   - List specific factual claims not supported by context.
   - Do not invent unsupported claims.

5. The dataset answerability label is metadata, not evidence.
   Independently inspect the supplied context.

6. The reference answer is a comparison aid only.
   Never treat it as evidence.

7. If evidence is ambiguous, do not automatically mark the
   generated answer as correct or grounded.

Return JSON booleans, not strings.
"""

    response = call_with_retry(
        lambda: engine.client.chat.completions.create(
        model=GROQ_MODEL,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a strict RAG evaluation judge. "
                    "Return valid JSON only."
                ),
            },
            {
                "role": "user",
                "content": judge_prompt,
            },
        ],
        ),
        "LLM judge",
    )

    content = response.choices[0].message.content

    return extract_json(content)


# ---------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------

def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {DATASET_PATH}"
        )

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list) or not dataset:
        raise ValueError(
            "Evaluation dataset must be a non-empty JSON list."
        )

    required_fields = {"id", "question", "answerable"}

    for index, item in enumerate(dataset):
        missing = required_fields - item.keys()

        if missing:
            raise ValueError(
                f"Dataset item {index} is missing fields: {missing}"
            )

        if not isinstance(item["answerable"], bool):
            raise ValueError(
                f"Dataset item {index}: answerable must be boolean."
            )

    engine = RAGEngine()
    results = []
    completed_ids = set()

    # Resume successful generations from the previous checkpoint.
    if OUTPUT_PATH.exists():
        try:
            with open(OUTPUT_PATH, "r", encoding="utf-8") as file:
                previous = json.load(file)
            for old in previous.get("results", []):
                if not isinstance(old, dict):
                    continue

                # Normalize older successful checkpoint records before metrics.
                if old.get("generation_error") is None and old.get("id") is not None:
                    old.setdefault("generation_error", None)
                    old.setdefault("judge_error", None)
                    old.setdefault("judge", {})
                    old.setdefault("latency_seconds", None)

                    if not isinstance(old.get("citation_validation"), dict):
                        answer_text = old.get("generated_answer", old.get("answer", ""))
                        chunk_count = old.get("retrieved_chunks_count")
                        if not isinstance(chunk_count, int):
                            retrieved = old.get("retrieved_chunks", [])
                            chunk_count = len(retrieved) if isinstance(retrieved, list) else 0
                        old["citation_validation"] = validate_citations(
                            answer_text if isinstance(answer_text, str) else "",
                            max(0, chunk_count),
                        )

                    results.append(old)
                    completed_ids.add(old["id"])
            if results:
                print(f"Resuming: retaining {len(results)} successful prior records.")
        except (json.JSONDecodeError, OSError, AttributeError):
            print("Previous checkpoint could not be read; starting fresh.")

    dataset_ids = {item["id"] for item in dataset}
    results = [record for record in results if record.get("id") in dataset_ids]
    completed_ids = {record["id"] for record in results}

    for item in dataset:
        question_id = item["id"]
        if question_id in completed_ids:
            print(f"Skipping {question_id}: already present in checkpoint.")
            continue

        question = item["question"]
        answerable = item["answerable"]
        expected_answer = item.get("expected_answer", "")
        print(f"\\nEvaluating {question_id}: {question}")

        start_time = time.perf_counter()
        generation_error = None
        try:
            result = call_with_retry(lambda: engine.answer(question), f"Generation {question_id}")
        except Exception as exc:
            generation_error = str(exc)
            result = {
                "answer": "",
                "retrieved_chunks": [],
                "citations": [],
                "verification_status": "generation_failed",
                "regeneration_attempts": 0,
                "groundedness": None,
            }
            print(f"Generation failed for {question_id}: {generation_error}")

        latency_seconds = round(time.perf_counter() - start_time, 3)
        answer = result.get("answer", "")
        chunks = result.get("retrieved_chunks", [])
        citations = result.get("citations", [])
        context = "\\n\\n".join(
            chunk_to_text(chunk, index)
            for index, chunk in enumerate(chunks, start=1)
        )
        citation_validation = validate_citations(answer, len(chunks))
        judge_error = None

        if generation_error:
            judge = {
                "correct": None,
                "grounded": None,
                "abstained_appropriately": None,
                "unsupported_claims": [],
                "reason": "Generation failed; judge skipped.",
            }
            judge_error = "Skipped because generation failed."
        else:
            try:
                judge = judge_answer(
                    engine=engine, question=question, answerable=answerable,
                    expected_answer=expected_answer, answer=answer, context=context,
                )
                for field in ["correct", "grounded", "abstained_appropriately"]:
                    if not isinstance(judge.get(field), bool):
                        raise ValueError(f"Judge field '{field}' must be boolean.")
                if not isinstance(judge.get("unsupported_claims"), list):
                    raise ValueError("Judge unsupported_claims must be a list.")
            except Exception as exc:
                judge = {
                    "correct": None, "grounded": None,
                    "abstained_appropriately": None,
                    "unsupported_claims": [],
                    "reason": "Judge evaluation failed",
                }
                judge_error = str(exc)

        result_item = {
            "id": question_id,
            "question": question,
            "answerable": answerable,
            "expected_answer": expected_answer,
            "generated_answer": answer,
            "retrieved_chunks_count": len(chunks),
            "citations": citations,
            "citation_validation": citation_validation,
            "abstained_by_phrase_check": is_abstention(answer),
            "verification_status": result.get("verification_status"),
            "regeneration_attempts": result.get("regeneration_attempts"),
            "system_groundedness": result.get("groundedness"),
            "latency_seconds": latency_seconds,
            "generation_error": generation_error,
            "judge": judge,
            "judge_error": judge_error,
        }
        results.append(result_item)
        completed_ids.add(question_id)
        save_checkpoint(results, len(dataset), status="in_progress")

        print("Answer:", answer)
        print("Correct:", judge.get("correct"))
        print("Grounded:", judge.get("grounded"))
        print("Appropriate abstention:", judge.get("abstained_appropriately"))
        print("Citation validation:", citation_validation)
        print("Latency:", latency_seconds, "seconds")

    # -----------------------------------------------------
    # Aggregate metrics
    # -----------------------------------------------------

    answerable_results = [
        item
        for item in results
        if item["answerable"] is True
    ]

    unanswerable_results = [
        item
        for item in results
        if item["answerable"] is False
    ]

    successful_judgments = [
        item
        for item in results
        if item.get("judge_error") is None
        and item.get("generation_error") is None
        and isinstance(item.get("judge"), dict)
    ]

    citation_evaluated = [
        item for item in results if item.get("generation_error") is None
    ]
    citation_valid_count = sum(
        item["citation_validation"]["valid"]
        for item in citation_evaluated
    )

    latency_values = [
        item["latency_seconds"]
        for item in results
        if isinstance(item.get("latency_seconds"), (int, float))
    ]

    summary = {
        "total_questions": len(results),

        "answerable_questions": len(
            answerable_results
        ),

        "unanswerable_questions": len(
            unanswerable_results
        ),

        "successful_judgments": len(
            successful_judgments
        ),

        "judge_failures": sum(
            item.get("judge_error") is not None
            for item in results
        ),

        "answerable_correctness_rate": mean_boolean(
            answerable_results,
            "correct",
        ),

        "answerable_groundedness_rate": mean_boolean(
            answerable_results,
            "grounded",
        ),

        "unanswerable_appropriate_abstention_rate": (
            mean_boolean(
                unanswerable_results,
                "abstained_appropriately",
            )
        ),

        "overall_groundedness_rate": mean_boolean(
            successful_judgments,
            "grounded",
        ),

        "valid_citation_marker_rate": safe_rate(
            citation_valid_count,
            len(citation_evaluated),
        ),

        "mean_latency_seconds": (
            round(mean(latency_values), 3)
            if latency_values
            else None
        ),

        "system_verification_pass_rate": safe_rate(
            sum(
                item.get("verification_status")
                == "judge_passed"
                for item in results
            ),
            len(results),
        ),
    }

    output = {
        "evaluation_metadata": {
            "evaluator": "LLM-as-judge",
            "model": GROQ_MODEL,
            "dataset_path": str(DATASET_PATH),
            "status": "completed" if len(results) == len(dataset) else "partial",
            "updated_at_utc": utc_now(),
            "warning": (
                "LLM judge metrics are estimates, not ground truth. "
                "Manually review a representative sample."
            ),
        },

        "summary": summary,
        "progress": {"completed_records": len(results), "total_questions": len(dataset)},
        "results": results,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            output,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print(
        "\n========== ANSWER QUALITY SUMMARY =========="
    )

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print(
        f"\nDetailed results saved to:\n{OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
