from pathlib import Path

p = Path("app/evaluation/evaluate_answers.py")
s = p.read_text(encoding="utf-8")

old = '''                if old.get("generation_error") is None and old.get("id") is not None:
                    old.setdefault("generation_error", None)
                    old.setdefault("judge_error", None)
                    old.setdefault("judge", {})
                    old.setdefault("latency_seconds", None)

                    if not isinstance(old.get("citation_validation"), dict):
                        old["citation_validation"] = validate_citations(
                            old.get("generated_answer", old.get("answer", "")),
                            old.get("retrieved_chunks_count", 0),
                        )

                    results.append(old)
                    completed_ids.add(old["id"])
'''

new = '''                if old.get("id") is not None:
                    old.setdefault("generation_error", None)
                    old.setdefault("judge_error", None)
                    old.setdefault("judge", {})
                    old.setdefault("latency_seconds", None)

                    # Retry records that previously failed generation.
                    if old.get("generation_error"):
                        print(f"Retrying previously failed generation: {old['id']}")
                        continue

                    if not isinstance(old.get("citation_validation"), dict):
                        old["citation_validation"] = validate_citations(
                            old.get("generated_answer", old.get("answer", "")),
                            old.get("retrieved_chunks_count", 0),
                        )

                    results.append(old)
                    completed_ids.add(old["id"])
'''

if old not in s:
    raise SystemExit("Expected source block not found. No changes made.")

p.write_text(s.replace(old, new, 1), encoding="utf-8")
print("Patched resume logic to retry generation failures.")
