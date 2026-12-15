import json
from pathlib import Path

regression = json.loads(
    Path("tests/regression_label_smoothing.json").read_text(
        encoding="utf-8"
    )
)

evidence = regression["expected_evidence"]
forbidden = regression["forbidden_claim"]
observed = regression["observed_answer"]

print("Regression:", regression["test_name"])
print("Expected evidence:", evidence)
print("Forbidden claim:", forbidden)

assert "hurts perplexity" in evidence.lower()
assert "lowers or improves perplexity" in forbidden.lower()
assert "lowered perplexity" in observed.lower()
assert "increase in perplexity" in observed.lower()

print("PASS: Q19 fixture captures the polarity reversal.")
