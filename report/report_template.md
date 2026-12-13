# Claim-Level Hallucination Detection in LLM Output

## Abstract

TODO

## Introduction

Research question: Can a lightweight decomposition, retrieval, and inference pipeline detect hallucinated facts, and which component contributes most?

## Related Work

- FEVER [citation TODO]
- FActScore [citation TODO]
- SelfCheckGPT [citation TODO]
- AlignScore and MiniCheck [citations TODO]

## Method

```mermaid
flowchart LR
    A[Generated answer] --> B[Claim decomposition]
    B --> C[Evidence retrieval]
    C --> D[Natural-language inference]
    D --> E[Claim labels and answer score]
```

## Experimental Setup

TODO

## Results

| Experiment | Metric | Result |
| --- | --- | --- |
| E1 Verifier | Macro-F1 and 95% CI | TODO |
| E2 Retrieval | Page recall@k and macro-F1 | TODO |
| E3 Aggregation | Macro-F1 | TODO |
| E4 Decomposition | Hallucination F1 and partial catches | TODO |
| E5 End to end | Claim F1 and Spearman correlation | TODO |
| E6 Numeric consistency | Refuted F1 | TODO |
| E7 Efficiency | T4 milliseconds per claim | TODO |

## Error Analysis

TODO

## Limitations

TODO

## Conclusion

TODO
