from app.generation.candidate_selection import (
    candidate_quality,
    select_candidate,
)

valid = {"valid": True, "has_citations": True}

def candidate(verdict, ratio):
    return (
        "answer",
        valid,
        {
            "claims": [{"verdict": verdict}],
            "supported_claim_ratio": ratio,
        },
    )

# A supported correction beats a contradicted answer.
bad = candidate("contradicted", 0.0)
good = candidate("supported", 1.0)
assert select_candidate(bad, good) is good

# A worse correction must not replace the original.
assert select_candidate(good, bad) is good

# Tie preserves original.
same_quality_original = candidate("supported", 1.0)
same_quality_corrected = candidate("supported", 1.0)
assert select_candidate(
    same_quality_original,
    same_quality_corrected
) is same_quality_original

print("PASS: better correction selected")
print("PASS: worse correction rejected")
print("PASS: tie preserves original")
print("Production helper tests passed.")
