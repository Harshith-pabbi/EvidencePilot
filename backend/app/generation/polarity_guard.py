import re


def detect_label_smoothing_perplexity_conflict(
    evidence_text: str,
    answer_text: str,
) -> bool:
    """
    Narrow regression guard for the Transformer label-smoothing finding.

    Returns True when evidence says perplexity worsens, but the answer
    claims perplexity improves.
    """
    evidence = evidence_text.lower()
    answer = answer_text.lower()

    if "label smoothing" not in evidence or "label smoothing" not in answer:
        return False

    evidence_worsens = bool(
        re.search(
            r"(?:hurts|worsens|increases|raises|increased|worsened)"
            r"\s+(?:the\s+)?perplexity",
            evidence,
        )
        or re.search(
            r"perplexity\s+(?:increases|worsens|gets worse|is worsened)",
            evidence,
        )
    )

    answer_improves = bool(
        re.search(
            r"(?:lowers|decreases|reduces|improves|improved)"
            r"\s+(?:the\s+)?perplexity",
            answer,
        )
        or re.search(
            r"perplexity\s+(?:decreases|improves|gets better|is reduced)",
            answer,
        )
    )

    return evidence_worsens and answer_improves
