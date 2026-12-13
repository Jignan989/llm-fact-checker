"""Resumable FEVER and answer-level evaluations with held-out calibration."""
from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import torch
import yaml
from tqdm.auto import tqdm

from .config import Config
from .data import (
    LABELS, AnswerExample, ClaimExample, Passage, fetch_factscore, gold_passages, load_corpus,
    load_custom, load_factscore, load_fever, stratified_splits, title_key,
)
from .metrics import answer_spearman, binary_f1_interval, binary_prf, classification, f1_intervals, recall_at_k
from .numeric import numbers
from .pipeline import FactChecker, finalize_claim
from .utils import CheckpointWriter, atomic_json, batches, seed_everything, stable_digest
from .verify import EvidenceScores, decide

LOG = logging.getLogger(__name__)
THRESHOLD_GRID = (0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95)


def _file_digest(path: str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def _prepare(config: Config, name: str, details: dict, input_digest: str) -> tuple[Path, CheckpointWriter]:
    if Path(name).name != name or name in {"", ".", ".."}:
        raise ValueError("Experiment name must be one directory name")
    folder = Path(config.output_dir) / name
    config_doc = {"config": asdict(config), **details, "input_digest": input_digest}
    check = CheckpointWriter(folder / "predictions.jsonl", stable_digest(config_doc))
    (folder / "config.yaml").write_text(yaml.safe_dump(config_doc, sort_keys=False), encoding="utf-8")
    return folder, check


def _calibrate(
    rows: list[ClaimExample], scores: list[EvidenceScores], initial: float,
) -> tuple[float, list[dict]]:
    gold = [row.label for row in rows]
    sweep = []
    for threshold in sorted({*THRESHOLD_GRID, initial}):
        guesses = [decide(score, threshold).label for score in scores]
        sweep.append({"threshold": threshold, "macro_f1": classification(gold, guesses)["macro_f1"]})
    best = max(sweep, key=lambda row: (row["macro_f1"], -abs(row["threshold"] - initial)))
    return best["threshold"], sweep


def _hardware() -> dict:
    return {"torch": torch.__version__, "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None}


def _metric_block(gold: list[str], predicted: list[str], config: Config, groups=None, labels=LABELS) -> dict:
    return {**classification(gold, predicted, labels),
            "bootstrap_95": f1_intervals(gold, predicted, config.bootstrap_samples, config.seed, groups, labels)}


def _evidence_for_gold(
    records: list[ClaimExample], gold_index: dict, retriever, k: int,
) -> list[list[Passage]]:
    fallback = [record.claim for record in records if not record.evidence_groups]
    neg = iter(retriever.retrieve(fallback, k))
    return [gold_passages(record, gold_index) if record.evidence_groups else next(neg) for record in records]


def run_fever(config: Config, name: str, *, mode: str = "retrieval", experiment: str = "manual") -> dict:
    """Evaluate labelled FEVER dev with separate calibration; save every 100 rows."""
    start = perf_counter()
    seed_everything(config.seed)
    corpus = load_corpus(config.corpus)
    records, source = load_fever(Path(config.cache_dir))
    test, calibration = stratified_splits(records, config.eval_size, config.calibration_size, config.seed)
    eval_config = replace(config, retriever="bm25") if mode == "gold" else config
    checker = FactChecker(eval_config, corpus=corpus)
    gold_index = {(title_key(row.page_title), row.sent_id): row for row in corpus} if mode == "gold" else None

    def get_scores(rows):
        evidence = (_evidence_for_gold(rows, gold_index, checker.retriever, config.top_k)
                    if gold_index is not None else None)
        return checker.score_claims([row.claim for row in rows], evidence)

    folder, checkpoint = _prepare(config, name, {
        "benchmark": "fever", "mode": mode, "experiment": experiment, "dataset_source": source,
        "calibration_ids": [row.id for row in calibration], "evaluation_ids": [row.id for row in test],
    }, _file_digest(config.corpus))
    completed = {row["id"] for row in checkpoint.rows}
    if not completed.issubset(row.id for row in test):
        raise ValueError("Checkpoint contains unexpected evaluation IDs")
    cal_path = folder / "calibration.json"
    if cal_path.exists():
        import json

        cal_summary = json.loads(cal_path.read_text(encoding="utf-8"))
    else:
        cal_scores = []
        for block in batches(calibration, 32):
            _, scores, _ = get_scores(list(block))
            cal_scores.extend(scores)
        threshold, sweep = _calibrate(calibration, cal_scores, config.threshold)
        cal_summary = {"threshold": threshold, "threshold_sweep": sweep, "n": len(calibration)}
        atomic_json(cal_path, cal_summary)
    pending = [row for row in test if row.id not in completed]
    if completed and pending:
        get_scores(calibration[:1])  # Warm model and retrieval caches after a reconnect.
    for block in tqdm(list(batches(pending, 100)), desc=name, unit="checkpoint"):
        batch_rows = []
        for chunk in batches(block, 32):
            hits, scores, timings = get_scores(list(chunk))
            aggregate_start = perf_counter()
            decisions = [
                finalize_claim(row.claim, score, passages, cal_summary["threshold"], config.numeric)
                for row, score, passages in zip(chunk, scores, hits, strict=True)
            ]
            timings["aggregation_numeric"] = perf_counter() - aggregate_start
            per_claim = {key: seconds * 1000 / len(chunk) for key, seconds in timings.items()}
            for row, result in zip(chunk, decisions, strict=True):
                batch_rows.append({
                    "id": row.id, "claim": row.claim, "gold": row.label, "prediction": result.label,
                    "confidence": result.confidence, "evidence": asdict(result.evidence) if result.evidence else None,
                    "gold_pages": sorted(row.gold_pages),
                    "retrieved": [{"page_title": passage.page_title, "sent_id": passage.sent_id}
                                  for passage in result.retrieved],
                    "numeric_claim": bool(numbers(row.claim)),
                    "numeric_conflict": asdict(result.numeric_conflict) if result.numeric_conflict else None,
                    "latency_ms": per_claim,
                })
        checkpoint.append(batch_rows)
    rows = checkpoint.rows
    gold = [row["gold"] for row in rows]
    predicted = [row["prediction"] for row in rows]
    metrics = _metric_block(gold, predicted, config)
    numeric = [row for row in rows if row["numeric_claim"]]
    metrics["numeric_subset"] = _metric_block([row["gold"] for row in numeric],
                                              [row["prediction"] for row in numeric], config)
    if mode != "gold":
        metrics["page_recall_at_k"] = {
            str(k): recall_at_k([set(row["gold_pages"]) for row in rows],
                                [[hit["page_title"] for hit in row["retrieved"]] for row in rows], k)
            for k in (1, 3, 5, 10) if k <= config.top_k
        }
    keys = rows[0]["latency_ms"] if rows else {}
    latency = {key: sum(row["latency_ms"][key] for row in rows) / len(rows) for key in keys}
    if latency:
        latency["total"] = sum(latency.values())
    metrics.update({
        "experiment": experiment, "name": name, "benchmark": "fever", "mode": mode,
        "verifier": config.verifier_model, "retriever": eval_config.retriever, "top_k": config.top_k,
        "aggregation": config.aggregation, "numeric": config.numeric, "seed": config.seed,
        "calibration": cal_summary, "hardware": _hardware(), "runtime_s": perf_counter() - start,
        "latency_ms_per_claim": latency, "claims_per_second": 1000 / latency["total"] if latency.get("total") else None,
    })
    atomic_json(folder / "metrics.json", metrics)
    return metrics


def _tokens(text: str) -> set[str]:
    import re

    return set(re.findall(r"\w+", text.casefold()))


def _alignment(gold: ClaimExample, output: Sequence[str], sentence_baseline: bool) -> int | None:
    target = _tokens(gold.claim)
    if not target:
        return None
    source = _tokens(gold.source_sentence)
    best, best_score = None, 0.0
    for index, written in enumerate(output):
        actual = _tokens(written)
        if not actual:
            continue
        if sentence_baseline and source and source == actual:
            return index
        overlap = len(target & actual)
        score = overlap / len(target) if sentence_baseline else 2 * overlap / (len(target) + len(actual))
        if score >= 0.72 and score > best_score:
            best, best_score = index, score
    return best


def run_answers(
    config: Config, name: str, *, benchmark: str, limit: int | None = None, experiment: str = "manual"
) -> dict:
    """Evaluate raw answers, projecting predictions onto human-labeled atomic claims."""
    start = perf_counter()
    seed_everything(config.seed)
    if benchmark == "factscore":
        rows = load_factscore(fetch_factscore(Path(config.factscore_path), Path(config.cache_dir)))
    else:
        rows = load_custom(Path(config.custom_path))
    if limit is not None:
        import random

        random.Random(config.seed).shuffle(rows)
        rows = rows[:limit]
    if not rows:
        raise ValueError("No labeled answers selected")
    checker = FactChecker(config)
    folder, checkpoint = _prepare(config, name, {
        "benchmark": benchmark, "experiment": experiment, "answer_ids": [row.id for row in rows],
    }, stable_digest([_file_digest(config.corpus), [asdict(row) for row in rows]]))
    finished = {row["id"] for row in checkpoint.rows}
    pending = [row for row in rows if row.id not in finished]
    buffer = []
    atoms_since_checkpoint = 0
    for block in tqdm(list(batches(pending, config.batch_size)), desc=name, unit="batch"):
        for result in _check_answers(checker, list(block), config, benchmark):
            buffer.append(result)
            atoms_since_checkpoint += len(result["gold_atoms"])
            if atoms_since_checkpoint >= 100:
                checkpoint.append(buffer)
                buffer, atoms_since_checkpoint = [], 0
    checkpoint.append(buffer)
    results = checkpoint.rows
    atoms = [atom for row in results for atom in row["gold_atoms"]]
    truth = [atom["gold"] for atom in atoms]
    predicted = [atom["prediction"] for atom in atoms]
    if benchmark == "factscore":
        positive = {"NEI"}
    else:
        positive = {"REFUTED"}
    detected = [atom["matched"] and atom["prediction"] in positive for atom in atoms]
    human_positive = [atom["gold"] in positive for atom in atoms]
    hallucination = binary_prf(human_positive, detected)
    label_order = ("SUPPORTED", "NEI") if benchmark == "factscore" else LABELS
    metrics = _metric_block(truth, predicted, config, [atom["answer_id"] for atom in atoms], label_order)
    metrics.update({
        "experiment": experiment, "name": name, "benchmark": benchmark, "answers": len(results),
        "verifier": config.verifier_model, "retriever": config.retriever, "decomposition": config.decomposition,
        "hallucination": hallucination, "hallucination_positive": sorted(positive), "seed": config.seed,
        "hallucination_f1_95": binary_f1_interval(
            human_positive, detected, [atom["answer_id"] for atom in atoms], config.bootstrap_samples, config.seed,
        ),
        "generated_claims": sum(len(row["predictions"]) for row in results),
        "unmatched_generated_claims": sum(row["unmatched_predictions"] for row in results),
        "gold_claim_coverage": sum(atom["matched"] for atom in atoms) / len(atoms),
        "partial_hallucinations_caught": sum(row["partial_catches"] for row in results),
        "mixed_source_sentences": sum(row["mixed_source_sentences"] for row in results),
        "answer_spearman": answer_spearman([row["human_score"] for row in results],
                                            [row["predicted_score"] for row in results]),
        "hardware": _hardware(), "runtime_s": perf_counter() - start,
        "latency_ms_per_claim": {
            key: sum(row["seconds"][key] for row in results) * 1000
            / max(1, sum(len(row["predictions"]) for row in results)) for key in results[0]["seconds"]
        },
    })
    atomic_json(folder / "metrics.json", metrics)
    return metrics


def _check_answers(checker: FactChecker, rows: list[AnswerExample], config: Config, benchmark: str) -> list[dict]:
    begin = perf_counter()
    groups = checker.decomposer.decompose_many([row.answer for row in rows])
    decomposition = perf_counter() - begin
    claims = [claim for group in groups for claim in group]
    hits, scores, timings = checker.score_claims(claims)
    begin = perf_counter()
    verdicts = iter(finalize_claim(claim, score, passages, config.threshold, config.numeric)
                    for claim, score, passages in zip(claims, scores, hits, strict=True))
    positive = {"NEI"} if benchmark == "factscore" else {"REFUTED"}
    results = []
    for row, group in zip(rows, groups, strict=True):
        checked = [next(verdicts) for _ in group]
        link = [_alignment(atom, group, config.decomposition == "sentence") for atom in row.claims]
        projected = []
        by_sentence = {}
        for atom, index in zip(row.claims, link, strict=True):
            result = checked[index] if index is not None else None
            prediction = result.label if result else "UNALIGNED"
            if benchmark == "factscore" and prediction == "REFUTED":
                prediction = "NEI"
            sample = {"answer_id": row.id, "claim": atom.claim, "gold": atom.label, "prediction": prediction,
                      "matched": index is not None, "output_index": index, "source_sentence": atom.source_sentence}
            projected.append(sample)
            if atom.source_sentence:
                by_sentence.setdefault(atom.source_sentence, []).append(sample)
        mixed = [group for group in by_sentence.values() if {entry["gold"] in positive for entry in group} == {True, False}]
        results.append({
            "id": row.id, "answer": row.answer, "topic": row.topic,
            "predictions": [asdict(result) for result in checked], "gold_atoms": projected,
            "unmatched_predictions": len(group) - len({index for index in link if index is not None}),
            "human_score": sum(atom.label in positive for atom in row.claims) / len(row.claims),
            "predicted_score": sum(result.label in ({"REFUTED", "NEI"} if benchmark == "factscore" else positive)
                                   for result in checked) / len(checked) if checked else 0.0,
            "mixed_source_sentences": len(mixed),
            "partial_catches": sum(
                any(entry["matched"] and entry["gold"] in positive and entry["prediction"] in positive for entry in block)
                and any(entry["matched"] and entry["gold"] == "SUPPORTED" and entry["prediction"] == "SUPPORTED"
                        for entry in block) for block in mixed
            ),
        })
    times = {"decomposition": decomposition, **timings, "aggregation_numeric": perf_counter() - begin}
    for row in results:
        row["seconds"] = {key: seconds / len(results) for key, seconds in times.items()}
    return results
