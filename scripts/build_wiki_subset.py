"""Build a bounded sentence-level Wikipedia corpus and print dataset diagnostics."""
import json
import logging
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from factcheck.config import config_from_args, parser_for
from factcheck.data import (
    build_wiki_subset, fetch_factscore, gold_passages, load_factscore, load_fever,
    select_answers, stratified_splits, title_key, wiki_archive, write_corpus,
)


def main() -> None:
    parser = parser_for(__doc__)
    parser.add_argument("--source", choices=("fever", "factscore"), default="fever")
    parser.add_argument("--archive", type=Path, help="Reuse a local FEVER Wikipedia ZIP")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = config_from_args(args)
    cache_dir = Path(config.cache_dir)
    if args.source == "fever":
        records, source = load_fever(cache_dir)
        evaluation, calibration = stratified_splits(
            records, config.eval_size, config.calibration_size, config.seed,
        )
        titles = set().union(*(row.gold_pages for row in evaluation + calibration))
        diagnostics = {
            "source": source, "source_size": len(records), "source_labels": Counter(row.label for row in records),
            "evaluation_size": len(evaluation), "evaluation_labels": Counter(row.label for row in evaluation),
            "calibration_size": len(calibration), "calibration_labels": Counter(row.label for row in calibration),
            "samples": [asdict(next(row for row in evaluation if row.label == label))
                        for label in dict.fromkeys(row.label for row in evaluation)],
        }
        output = args.output or Path(config.corpus)
    else:
        records = load_factscore(fetch_factscore(Path(config.factscore_path), cache_dir))
        selected = select_answers(records, args.limit, config.seed)
        titles = {row.topic for row in selected if row.topic}
        diagnostics = {
            "source": "FActScore official human biography annotations", "source_size": len(records),
            "selected_answers": len(selected),
            "labels": Counter(claim.label for row in selected for claim in row.claims),
            "samples": [{"id": row.id, "topic": row.topic, "first_claim": asdict(row.claims[0])}
                        for row in selected[:3]],
        }
        output = args.output or Path("data/wiki_subset/factscore.parquet")
    passages, summary = build_wiki_subset(
        args.archive or wiki_archive(cache_dir), titles, config.distractor_pages, config.seed,
    )
    if args.source == "fever":
        if summary["missing_titles"]:
            raise ValueError(f"Required FEVER pages missing from archive: {summary['missing_titles']}")
        index = {(title_key(row.page_title), row.sent_id): row for row in passages}
        for row in evaluation + calibration:
            gold_passages(row, index)
    write_corpus(output, passages)
    diagnostics["corpus"] = {"path": str(output), **summary, "samples": [asdict(row) for row in passages[:3]]}
    summary_path = output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(diagnostics, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
