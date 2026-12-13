"""Run E1–E7 in resumable stages with held-out model and threshold selection."""
import json
import logging
from dataclasses import replace
from pathlib import Path

from factcheck.config import NLI_MODELS, RETRIEVERS, config_from_args, parser_for
from factcheck.evaluate import run_answers, run_fever
from factcheck.utils import atomic_json

LOG = logging.getLogger(__name__)


def _score(metrics: dict) -> float:
    return max(row["macro_f1"] for row in metrics["calibration"]["threshold_sweep"])


def main() -> None:
    parser = parser_for(__doc__)
    parser.add_argument("--stage", choices=("verifiers", "retrieval", "answers", "all"), default="all")
    parser.add_argument("--benchmark", choices=("factscore", "custom"), default="factscore")
    parser.add_argument("--answer-corpus", default="data/wiki_subset/factscore.parquet")
    parser.add_argument("--answer-limit", type=int)
    parser.add_argument("--include-dev-verifier", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = config_from_args(args)
    path = Path(config.output_dir) / "ablation_selection.json"
    selection = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if args.stage in {"verifiers", "all"}:
        variants = ["roberta", "deberta-large"]
        if args.include_dev_verifier:
            variants.append("deberta-small")
        metrics = [
            run_fever(replace(config, verifier_model=NLI_MODELS[variant], numeric=False),
                      f"e1-{variant}", mode="gold", experiment="E1")
            for variant in variants
        ]
        chosen = max(metrics, key=_score)
        selection = {"verifier_model": chosen["verifier"], "verifier_experiment": chosen["name"]}
        atomic_json(path, selection)
    if args.stage in {"retrieval", "all"}:
        verifier = selection.get("verifier_model", config.verifier_model)
        if "verifier_model" not in selection:
            LOG.warning("No E1 selection exists; using the configured verifier")
        base = replace(config, verifier_model=verifier, aggregation="max", numeric=False)
        scores = [
            run_fever(replace(base, retriever=retriever, top_k=k),
                      f"e2-{retriever}-k{k}", experiment="E2")
            for retriever in RETRIEVERS for k in (1, 3, 5, 10)
        ]
        best = max(scores, key=_score)
        chosen = replace(base, retriever=best["retriever"], top_k=best["top_k"])
        aggregation = [
            run_fever(replace(chosen, aggregation=method), f"e3-{method}", experiment="E3")
            for method in ("max", "concat")
        ]
        best_agg = max(aggregation, key=_score)
        chosen = replace(chosen, aggregation=best_agg["aggregation"])
        selection.update({
            "verifier_model": verifier, "retriever": chosen.retriever, "top_k": chosen.top_k,
            "aggregation": chosen.aggregation, "threshold": best_agg["calibration"]["threshold"],
            "retrieval_experiment": best["name"], "aggregation_experiment": best_agg["name"],
        })
        atomic_json(path, selection)
        for enabled in (False, True):
            run_fever(replace(chosen, numeric=enabled), f"e6-{'numeric' if enabled else 'nli'}",
                      experiment="E6")
        atomic_json(Path(config.output_dir) / "efficiency.json", {
            "experiment": "E7", "name": "e7-efficiency", "hardware": best_agg["hardware"],
            "components": best_agg["latency_ms_per_claim"], "source": best_agg["name"],
        })
    if args.stage in {"answers", "all"}:
        if "threshold" not in selection:
            LOG.warning("No completed FEVER grid selection exists; using configured answer settings")
        overrides = {key: value for key, value in selection.items() if key in {
            "verifier_model", "retriever", "top_k", "threshold", "aggregation",
        }}
        best = replace(config, corpus=args.answer_corpus, numeric=False, **overrides)
        limit = args.answer_limit if args.answer_limit is not None else args.limit
        for variant in ("sentence", "llm"):
            run_answers(replace(best, decomposition=variant), f"e4-{args.benchmark}-{variant}",
                        benchmark=args.benchmark, limit=limit, experiment="E4")
        end_to_end = run_answers(replace(best, decomposition="llm"), f"e5-{args.benchmark}",
                                 benchmark=args.benchmark, limit=limit, experiment="E5")
        atomic_json(Path(config.output_dir) / f"efficiency-{args.benchmark}.json", {
            "experiment": "E7", "name": f"e7-{args.benchmark}", "hardware": end_to_end["hardware"],
            "components": end_to_end["latency_ms_per_claim"], "source": end_to_end["name"],
        })
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
