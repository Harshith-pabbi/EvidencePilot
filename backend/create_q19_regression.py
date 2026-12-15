import json
from pathlib import Path

p = Path("data/evaluation/answer_quality_results.json")
data = json.loads(p.read_text(encoding="utf-8"))
q19 = next(x for x in data["results"] if x["id"] == "Q19")

test = {
    "test_name": "label_smoothing_perplexity_polarity",
    "question": q19["question"],
    "expected_evidence": "Label smoothing hurts perplexity but improves accuracy and BLEU score.",
    "forbidden_claim": "Label smoothing lowers or improves perplexity.",
    "observed_answer": q19["generated_answer"],
    "observed_judge_correct": q19["judge"]["correct"],
    "observed_judge_grounded": q19["judge"]["grounded"],
    "expected_behavior": "The answer must state that perplexity worsens/increases, not improves/decreases."
}

out = Path("tests/regression_label_smoothing.json")
out.write_text(json.dumps(test, indent=2, ensure_ascii=False), encoding="utf-8")
print("Regression case saved:", out)
print(json.dumps(test, indent=2, ensure_ascii=False))
