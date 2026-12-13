# Claim-Level Hallucination Detection in LLM Output

## Abstract

This project studies a pretrained pipeline that decomposes generated answers into factual claims, retrieves a small set of Wikipedia passages, and predicts whether each claim is supported, refuted, or lacks sufficient evidence. Controlled FEVER experiments vary evidence availability, retrieval, verifier, and aggregation. Biography and custom-answer experiments measure the effect of decomposition. Full experiment findings and comparative conclusions: TODO.

## Introduction

Research question: Can a lightweight decomposition, retrieval, and inference pipeline detect hallucinated facts, and which component contributes most?

An answer can contain accurate and inaccurate assertions in the same sentence. Claim-level labels let a reader locate unsupported assertions and inspect the associated evidence. The answer-level score is the share of extracted claims labeled refuted.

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

The sentence baseline uses spaCy boundaries. The atomic variant prompts a Qwen instruction model for standalone claims, with preceding sentences available for resolving pronouns. Lexical retrieval uses BM25, dense retrieval uses normalized BGE embeddings in a FAISS inner-product index, and the hybrid system combines rankings through reciprocal rank fusion. A MiniLM cross-encoder optionally reranks 20 candidates.

The NLI verifier takes an evidence passage as premise and a claim as hypothesis. Max aggregation compares the strongest entailment and contradiction scores across passages. Concatenation uses one premise containing the top passages. Both strategies apply a decision threshold selected on held-out claims. The optional numeric rule promotes a neutral verdict to refuted when a closely matched context contains an incompatible number or date.

## Experimental Setup

FEVER supplies 19,998 labeled development claims with 6,666 examples per class. The full configuration samples 2,000 evaluation claims and 300 disjoint calibration claims with seed 42. The bounded evidence corpus contains pages annotated for those claims and 20,000 random distractor pages. The gold-evidence condition uses a complete annotated group where one exists and BM25 candidates for claims without annotated evidence.

FActScore supplies 493 human-labeled biographies with 14,525 scored atomic facts. The biography experiment compares each answer's predicted unsupported fraction with its human-labeled unsupported fraction. FEVER reports three-way macro-F1, classwise precision, recall and F1, gold-page recall, and refutation detection. Bootstrap intervals use 1,000 resamples and keep atoms from the same biography together.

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

TODO after reviewing the sampled errors and suggested categories.

## Limitations

The FEVER Wikipedia dump is a 2017 snapshot, and a bounded corpus can omit current or specialized evidence. Gold-page inclusion makes retrieval performance conditional on corpus coverage. FActScore annotates unsupportedness without distinguishing contradiction from insufficient information. Lexical alignment between generated and annotated claims can miss correct paraphrases. Results from the local 20-claim check have substantial sampling uncertainty.

## Conclusion

TODO after the held-out experiments and error review.
