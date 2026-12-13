# Labeling the custom evaluation set

1. Run `python scripts/generate.py --config configs/dev.yaml --limit 50` from the repository root. The script saves each original answer in `answers.jsonl` and writes one proposed atomic claim per line to `to_label.jsonl`.
2. Copy the claim rows to `claims_labeled.jsonl`, replacing the template row. Verify that each is a self-contained, testable claim, and add missed factual claims from the original answer. Keep the same `answer_id` for claims drawn from the same answer.
3. Fill in `label`, `evidence_url`, and `notes` by checking credible sources. Use `SUPPORTED` if the evidence establishes the claim, `REFUTED` if it establishes an incompatible fact, and `NEI` if it is insufficient. Record the relevant quotation, date, or reason in `notes`. Leave `label` null until you finish judging that claim.
4. Keep `answers.jsonl` alongside the labeled file. For portable rows you can also include the original text in an `answer` field. Optional `source_sentence` links an atomic claim to the sentence in the original answer that expressed it. Review that link when correcting decomposition.

Use an evidence corpus covering your questions. You can point the evaluator to a Parquet corpus with `text`, `page_title`, and integer `sent_id` columns by passing `--set corpus=PATH`.
