
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

from app.generation.answer import RAGEngine


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("GROQ_API_KEY")
MODEL = os.getenv(
    "GROQ_MODEL",
    "llama-3.3-70b-versatile"
)

if not API_KEY:
    raise ValueError("GROQ_API_KEY missing from .env")

client = Groq(api_key=API_KEY)
engine = RAGEngine()


def judge_groundedness(answer, citations, retrieved_chunks):

    citation_map = {}

    for citation in citations:
        source_index = citation["source_index"]

        matching_chunks = [
            chunk
            for chunk in retrieved_chunks
            if chunk.get("chunk_id") == citation.get("chunk_id")
        ]

        citation_map[source_index] = {
            "metadata": citation,
            "evidence": [
                chunk.get("text", "")
                for chunk in matching_chunks
            ],
        }

    prompt = f"""
You are an impartial evaluator of RAG answer groundedness.

Evaluate whether the factual claims in the answer are supported
by the evidence associated with their cited source indices.

Classify each claim as:
- supported
- contradicted
- insufficient_evidence

Do not use outside knowledge.
Do not assume a citation supports a claim merely because it exists.
If the answer makes no factual claims, explain that.

Return ONLY valid JSON with this structure:

{{
  "claims": [
    {{
      "claim": "claim text",
      "citations": [1],
      "verdict": "supported",
      "reason": "brief evidence-based explanation"
    }}
  ],
  "overall": "supported | partially_supported | unsupported",
  "summary": "brief explanation"
}}

Answer:
{answer}

Citation evidence:
{json.dumps(citation_map, ensure_ascii=False)}
"""

    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a strict evidence-groundedness evaluator. "
                    "Return only valid JSON."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
    )

    content = response.choices[0].message.content or ""

    # Strip optional markdown fences.
    content = content.strip()

    if content.startswith("```"):
        content = content.split("\n", 1)[1]
        content = content.rsplit("```", 1)[0].strip()

    result = json.loads(content)

    claims = result.get("claims", [])

    supported = sum(
        claim.get("verdict") == "supported"
        for claim in claims
    )

    claim_count = len(claims)

    result["supported_claim_count"] = supported
    result["claim_count"] = claim_count

    result["supported_claim_ratio"] = (
        supported / claim_count
        if claim_count
        else None
    )

    return result


def main():

    question = (
        "Why is scaled dot-product attention divided "
        "by the square root of the key dimension?"
    )

    print("Generating RAG answer...")

    result = engine.answer(question)

    print("\nANSWER:\n")
    print(result["answer"])

    print("\nEvaluating groundedness...")

    evaluation = judge_groundedness(
        answer=result["answer"],
        citations=result["citations"],
        retrieved_chunks=result["retrieved_chunks"],
    )

    print("\nGROUNDEDNESS EVALUATION:\n")

    print(
        json.dumps(
            evaluation,
            indent=2,
            ensure_ascii=False
        )
    )

    output_dir = PROJECT_ROOT / "data" / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "groundedness_result.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "question": question,
                "answer": result["answer"],
                "evaluation": evaluation,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"\nSaved evaluation to: {output_file}")


if __name__ == "__main__":
    main()
