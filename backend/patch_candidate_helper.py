from pathlib import Path

path = Path("app/generation/answer.py")
text = path.read_text(encoding="utf-8")

import_line = "from app.retrieval.reranker import CrossEncoderReranker"
if text.count(import_line) != 1:
    raise RuntimeError("Could not uniquely locate import anchor")

text = text.replace(
    import_line,
    import_line + "\nfrom app.generation.candidate_selection import select_candidate",
    1
)

start = text.find("            # Compare both candidates.")
end_marker = """                print(
                    "[EvidencePilot] Preserved original candidate; "
                    "correction was not demonstrably better."
                )
"""
end = text.find(end_marker, start)

if start < 0 or end < 0:
    raise RuntimeError("Candidate-selection block not found safely")

end += len(end_marker)

replacement = """            original_candidate = (
                generated_answer,
                citation_validation,
                groundedness,
            )

            corrected_candidate = (
                corrected_answer,
                corrected_validation,
                corrected_groundedness,
            )

            selected_candidate = select_candidate(
                original_candidate,
                corrected_candidate,
            )

            if selected_candidate is corrected_candidate:
                print("[EvidencePilot] Selected corrected candidate.")
            else:
                print(
                    "[EvidencePilot] Preserved original candidate; "
                    "correction was not demonstrably better."
                )

            (
                generated_answer,
                citation_validation,
                groundedness,
            ) = selected_candidate
"""

text = text[:start] + replacement + text[end:]
path.write_text(text, encoding="utf-8")
print("Production helper integration complete.")
