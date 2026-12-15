from app.generation.polarity_guard import (
    detect_label_smoothing_perplexity_conflict,
)


def test_detects_perplexity_polarity_reversal():
    evidence = (
        "Label smoothing hurts perplexity but improves accuracy and BLEU."
    )
    answer = (
        "Label smoothing lowers perplexity and improves accuracy and BLEU."
    )
    assert detect_label_smoothing_perplexity_conflict(evidence, answer)


def test_accepts_correct_perplexity_polarity():
    evidence = (
        "Label smoothing hurts perplexity but improves accuracy and BLEU."
    )
    answer = (
        "Label smoothing worsens perplexity while improving accuracy and BLEU."
    )
    assert not detect_label_smoothing_perplexity_conflict(evidence, answer)


def test_ignores_unrelated_content():
    evidence = "The Transformer uses multi-head attention."
    answer = "Label smoothing lowers perplexity."
    assert not detect_label_smoothing_perplexity_conflict(evidence, answer)


if __name__ == "__main__":
    test_detects_perplexity_polarity_reversal()
    test_accepts_correct_perplexity_polarity()
    test_ignores_unrelated_content()
    print("PASS: polarity guard tests")
