def candidate_quality(validation, evaluation):
    claims = evaluation.get("claims", [])

    contradicted = sum(
        claim.get("verdict") == "contradicted"
        for claim in claims
    )

    unsupported = sum(
        claim.get("verdict") != "supported"
        for claim in claims
    )

    ratio = evaluation.get("supported_claim_ratio")
    if not isinstance(ratio, (int, float)):
        ratio = 0.0

    invalid_citations = int(
        not validation.get("valid", False)
        or not validation.get("has_citations", False)
    )

    return (
        contradicted,
        unsupported,
        invalid_citations,
        -float(ratio),
    )


def select_candidate(original, corrected):
    """
    Candidate tuple:
        (answer, citation_validation, groundedness)

    Prefer fewer contradictions, fewer unsupported claims,
    valid citations, and a higher supported-claim ratio.
    Preserve original on ties.
    """
    original_quality = candidate_quality(
        original[1], original[2]
    )
    corrected_quality = candidate_quality(
        corrected[1], corrected[2]
    )

    if corrected_quality < original_quality:
        return corrected

    return original
