
from app.generation.answer import RAGEngine


def test_final_answer_corrects_label_smoothing_perplexity_polarity():
    engine = RAGEngine.__new__(RAGEngine)

    evidence = (
        "Label smoothing hurts perplexity, "
        "but improves accuracy and BLEU score."
    )

    engine.retrieve = lambda question, top_k=5, candidate_k=15: [
        {
            "text": evidence,
            "source": "transformer.pdf",
            "page": 7,
            "chunk_id": "q19-evidence",
        }
    ]

    engine._evidence_relevance = lambda chunks: {
        "decision": "continue",
        "reason": "offline integration test",
        "max_score": 1.0,
    }

    engine._generate = lambda question, context, correction_feedback=None: (
        "Label smoothing lowers perplexity while improving BLEU. "
        "[Source 1]"
    )

    evaluated_answers = []

    def fake_evaluate(answer, citations, chunks):
        evaluated_answers.append(answer)

        return {
            "claims": [
                {
                    "claim": "Label smoothing lowers perplexity.",
                    "verdict": "supported",
                }
            ],
            "supported_claim_ratio": 1.0,
            "summary": "Stubbed judge for offline integration test",
        }

    engine._evaluate_groundedness = fake_evaluate

    result = engine.answer(
        "What is the effect of label smoothing on perplexity?"
    )

    answer = result["answer"].lower()

    # Final answer polarity correction
    assert "hurts perplexity" in answer
    assert "does not indicate that perplexity decreases" in answer
    assert "lowers perplexity" not in answer

    # Citation validation
    assert result["citation_validation"]["valid"]
    assert result["citation_validation"]["has_citations"]

    # Safeguard metadata
    assert (
        result["verification_status"]
        == "deterministic_safeguard_applied"
    )
    assert (
        result["groundedness"]["deterministic_safeguard_applied"]
        is True
    )
    assert (
        result["groundedness"]["deterministic_safeguard"]
        == "label_smoothing_perplexity_polarity"
    )

    # Regression: final answer must be reevaluated
    assert len(evaluated_answers) >= 2
    assert "lowers perplexity" not in evaluated_answers[-1].lower()
    assert evaluated_answers[-1] == result["answer"]

    print("PASS: final answer polarity corrected")
    print("PASS: contradictory claim removed")
    print("PASS: citation validation retained")
    print("PASS: corrected answer reevaluated")
    print("PASS: final answer and groundedness evaluation synchronized")


def test_normal_answer_is_not_modified_by_polarity_safeguard():
    engine = RAGEngine.__new__(RAGEngine)

    evidence = (
        "The Transformer uses positional encodings "
        "to represent token positions in a sequence."
    )

    original_answer = (
        "The Transformer adds positional encodings "
        "to represent token positions. [Source 1]"
    )

    engine.retrieve = lambda question, top_k=5, candidate_k=15: [
        {
            "text": evidence,
            "source": "transformer.pdf",
            "page": 3,
            "chunk_id": "normal-evidence",
        }
    ]

    engine._evidence_relevance = lambda chunks: {
        "decision": "continue",
        "reason": "offline negative regression test",
        "max_score": 1.0,
    }

    engine._generate = lambda question, context, correction_feedback=None: (
        original_answer
    )

    engine._evaluate_groundedness = lambda answer, citations, chunks: {
        "claims": [
            {
                "claim": "Positional encodings represent token positions.",
                "verdict": "supported",
            }
        ],
        "supported_claim_ratio": 1.0,
        "summary": "Stubbed judge for offline negative regression test",
    }

    result = engine.answer(
        "Why does the Transformer use positional encodings?"
    )

    assert result["answer"] == original_answer
    assert result["citation_validation"]["valid"]
    assert result["citation_validation"]["has_citations"]
    assert result["verification_status"] == "judge_passed"
    assert (
        "deterministic_safeguard_applied"
        not in result["groundedness"]
    )
    assert "deterministic_safeguard" not in result["groundedness"]

    print("PASS: normal answer remains unchanged")
    print("PASS: safeguard does not trigger on unrelated evidence")
    print("PASS: normal groundedness status retained")


if __name__ == "__main__":
    test_final_answer_corrects_label_smoothing_perplexity_polarity()
    test_normal_answer_is_not_modified_by_polarity_safeguard()
    print("PASS: offline answer integration test")
