# Chunk Relevance Evaluation

## Objective
Compare chunking configurations for EvidencePilot's Transformer-paper retrieval pipeline.

## Configurations

| Configuration | Chunk Size | Overlap | Chunk Count |
|---|---:|---:|---:|
| Baseline | 1200 | 200 | 44 |
| Experiment A | 800 | 120 | 65 |
| Experiment B | 500 | 75 | 103 |

## Evaluation Method
Qualitative inspection of reranked top-5 retrieved chunks across five queries:
- Transformer architecture
- Multi-head attention
- Positional encoding
- Recurrence
- Dropout

A complete quantitative relevance-grade evaluation was not obtained.
No Precision@5 or graded NDCG results are claimed.

## Qualitative Findings

### Baseline: 1200/200
- Strong direct evidence for architecture, multi-head attention, positional encoding, and recurrence.
- Dropout retrieval included contextual material and was less consistently direct.

### Experiment A: 800/120
- Strong direct evidence for architecture and multi-head attention.
- Positional encoding and recurrence had useful evidence.
- Dropout retrieval contained useful context but some noise.

### Experiment B: 500/75
- Strong direct evidence for architecture and multi-head attention.
- Positional encoding retrieval was mixed, including experimental context.
- Recurrence retrieval was directly relevant.
- Dropout results were noisy and less consistently focused.

## Interpretation
Smaller chunks do not automatically improve retrieval relevance.
The 800/120 configuration is a plausible compromise between context preservation and retrieval specificity, but the available qualitative inspection is insufficient to establish it as the best configuration.

## Limitations
- Human relevance grades were not recoverable from the generated CSV.
- No statistically reliable quantitative comparison between chunk sizes was completed.
- Findings are based on a small five-query evaluation set.
- No superiority claim should be made without completed graded judgments.

## Conclusion
The chunking experiment is documented as a qualitative comparison.
The baseline remains preserved.
The 800/120 configuration is a candidate for further evaluation, not a proven winner.

## Recommended Next Step
Expand the query set and complete relevance judgments before selecting a production chunking strategy.
