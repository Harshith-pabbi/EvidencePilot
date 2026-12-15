from pathlib import Path

path = Path("app/generation/answer.py")
text = path.read_text(encoding="utf-8")

def replace_once(old, new, label):
    global text
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected exactly 1 match, found {count}")
    text = text.replace(old, new, 1)
    print(f"Patched: {label}")

# 1. Strengthen generation against polarity reversals.
replace_once(
"""- Do not claim a source supports a fact unless it does.

{correction}""",
"""- Do not claim a source supports a fact unless it does.
- Preserve the exact direction and polarity of every source claim.
- Do not reverse negation, cause/effect, increase/decrease, higher/lower,
  improvement/worsening, benefit/harm, or comparison.
- Preserve numerical values, units, and qualifiers.
- If the source says a metric worsens, never describe it as improving.
- When evidence contains contrasting outcomes, state each outcome accurately.
- If uncertain about a claim's direction, omit it or explicitly say the evidence
  is unclear instead of guessing.

{correction}""",
"generation polarity rules"
)

# 2. Strengthen correction feedback.
replace_once(
"""Rewrite the answer from scratch.
Remove unsupported claims rather than trying to defend them.
""",
"""Rewrite the answer from scratch.
Remove unsupported claims rather than trying to defend them.
Correct any evidence contradiction, especially reversed negation, polarity,
direction of change, comparisons, numerical relationships, or causal direction.
Never preserve a claim merely because it appeared in the previous answer.
""",
"correction polarity feedback"
)

# 3. Strengthen groundedness judge.
replace_once(
"""For each claim:
- supported
- contradicted
- insufficient_evidence

Do not use outside knowledge.
Do not assume a citation supports a claim simply because
the source index exists.
""",
"""For each factual claim, independently compare its meaning with the cited evidence.
Verdicts:
- supported: evidence directly supports the claim
- contradicted: evidence states the opposite or conflicts with the claim
- insufficient_evidence: evidence does not establish either direction

Strict contradiction checks:
- Detect reversed negation and polarity.
- Detect improvement versus worsening.
- Detect higher versus lower, increase versus decrease, gain versus loss.
- Detect reversed causal relationships and comparisons.
- Check numerical values, units, qualifiers, and conditions.
- A claim that reverses even one material source relationship MUST be
  classified as contradicted, not supported.
- Do not treat a mostly correct sentence as supported when one material
  factual relationship is reversed.
- Do not use outside knowledge.
- Do not assume a citation supports a claim simply because the source index exists.
""",
"groundedness contradiction rules"
)

# 4. Explicitly instruct judge to report contradiction counts in summary.
replace_once(
"""  "overall": "supported | partially_supported | unsupported",
  "summary": "brief explanation"
""",
"""  "overall": "supported | partially_supported | unsupported",
  "summary": "brief explanation identifying any contradictions, including polarity reversals"
""",
"judge contradiction summary"
)

# 5. Replace blind correction with candidate quality comparison.
replace_once(
"""            generated_answer = corrected_answer
            citation_validation = corrected_validation
            groundedness = corrected_groundedness
""",
"""            # Compare both candidates. Never blindly replace a candidate
            # with a correction that introduces or retains worse factual issues.
            def candidate_quality(validation, evaluation):
                evaluated_claims = evaluation.get("claims", [])

                contradicted_count = sum(
                    claim.get("verdict") == "contradicted"
                    for claim in evaluated_claims
                )

                unsupported_count = sum(
                    claim.get("verdict") != "supported"
                    for claim in evaluated_claims
                )

                supported_ratio = evaluation.get(
                    "supported_claim_ratio"
                )
                if not isinstance(supported_ratio, (int, float)):
                    supported_ratio = 0.0

                invalid_citations_flag = int(
                    not validation.get("valid", False)
                    or not validation.get("has_citations", False)
                )

                # Lower tuple is better. Ties preserve the original answer.
                return (
                    contradicted_count,
                    unsupported_count,
                    invalid_citations_flag,
                    -float(supported_ratio),
                )

            original_quality = candidate_quality(
                citation_validation,
                groundedness
            )
            corrected_quality = candidate_quality(
                corrected_validation,
                corrected_groundedness
            )

            print(
                "[EvidencePilot] Candidate quality | "
                f"original={original_quality} "
                f"corrected={corrected_quality}"
            )

            if corrected_quality < original_quality:
                generated_answer = corrected_answer
                citation_validation = corrected_validation
                groundedness = corrected_groundedness
                print("[EvidencePilot] Selected corrected candidate.")
            else:
                print(
                    "[EvidencePilot] Preserved original candidate; "
                    "correction was not demonstrably better."
                )
""",
"safe correction candidate selection"
)

path.write_text(text, encoding="utf-8")
print("Patch completed.")
