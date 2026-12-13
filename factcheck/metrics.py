"""Classification, retrieval, answer correlation, and bootstrap summaries."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import spearmanr

from .data import LABELS, title_key


def _counts(gold: Sequence[str], predictions: Sequence[str], order: tuple[str, ...]) -> np.ndarray:
    if len(gold) != len(predictions):
        raise ValueError("Gold and prediction lengths differ")
    index = {label: i for i, label in enumerate(order)}
    values = [index[truth] * len(order) + index[prediction]
              for truth, prediction in zip(gold, predictions, strict=True)]
    return np.bincount(values, minlength=len(order)**2).reshape(len(order), len(order))


def _scores(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tp = matrix.diagonal(axis1=-2, axis2=-1)
    predicted = matrix.sum(axis=-2)
    actual = matrix.sum(axis=-1)
    p = np.divide(tp, predicted, out=np.zeros_like(tp, dtype=float), where=predicted > 0)
    r = np.divide(tp, actual, out=np.zeros_like(tp, dtype=float), where=actual > 0)
    f1 = np.divide(2 * tp, actual + predicted, out=np.zeros_like(tp, dtype=float), where=actual + predicted > 0)
    return p, r, f1


def binary_prf(gold: Sequence[bool], predicted: Sequence[bool]) -> dict[str, float]:
    truth = np.asarray(gold, dtype=bool)
    guess = np.asarray(predicted, dtype=bool)
    if truth.shape != guess.shape:
        raise ValueError("Binary gold and prediction lengths differ")
    positives = int(truth.sum())
    count = int(guess.sum())
    correct = int((truth & guess).sum())
    return {"precision": correct / count if count else 0.0,
            "recall": correct / positives if positives else 0.0,
            "f1": 2 * correct / (count + positives) if count + positives else 0.0}


def _order(labels: tuple[str, ...], predictions: Sequence[str]) -> tuple[str, ...]:
    return (*labels, "UNALIGNED") if "UNALIGNED" in predictions else labels


def classification(gold: Sequence[str], predicted: Sequence[str], labels: tuple[str, ...] = LABELS) -> dict:
    order = _order(labels, predicted)
    matrix = _counts(gold, predicted, order)
    p, r, f1 = _scores(matrix)
    return {
        "n": len(gold), "macro_f1": float(f1[:len(labels)].mean()), "confusion_matrix": matrix.tolist(), "labels": list(order),
        "per_class": {label: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]),
                              "support": int(matrix[i].sum())} for i, label in enumerate(labels)},
        "hallucination": binary_prf([row == "REFUTED" for row in gold], [row == "REFUTED" for row in predicted]),
    }


def f1_intervals(
    gold: Sequence[str], predicted: Sequence[str], resamples: int, seed: int,
    groups: Sequence[str] | None = None, labels: tuple[str, ...] = LABELS,
) -> dict:
    """Percentile 95% intervals with independent claims or answer clusters."""
    if not gold:
        return {}
    order = _order(labels, predicted)
    if groups is None:
        matrix = _counts(gold, predicted, order)
        draws = np.random.default_rng(seed).multinomial(len(gold), matrix.ravel() / len(gold), size=resamples)
        matrices = draws.reshape(-1, len(order), len(order))
    else:
        grouped = {}
        for truth, guess, key in zip(gold, predicted, groups, strict=True):
            if key not in grouped:
                grouped[key] = ([], [])
            grouped[key][0].append(truth)
            grouped[key][1].append(guess)
        cluster_matrices = np.stack([_counts(*rows, order) for rows in grouped.values()])
        counts = np.random.default_rng(seed).multinomial(len(grouped), [1 / len(grouped)] * len(grouped),
                                                          size=resamples)
        matrices = np.einsum("bg,gij->bij", counts, cluster_matrices)
    _, _, f1 = _scores(matrices)
    result = {"macro_f1": np.quantile(f1[:, :len(labels)].mean(axis=1), [0.025, 0.975]).tolist(),
              "resamples": resamples}
    if "REFUTED" in labels:
        result["refuted_f1"] = np.quantile(f1[:, labels.index("REFUTED")], [0.025, 0.975]).tolist()
    return result


def recall_at_k(gold: Sequence[set[str]], predictions: Sequence[Sequence[str]], k: int) -> float | None:
    """Fraction of verifiable claims with at least one gold page in the top k."""
    outcomes = []
    for required, retrieved in zip(gold, predictions, strict=True):
        if required:
            outcomes.append(bool({title_key(title) for title in required} &
                                 {title_key(title) for title in retrieved[:k]}))
    return float(np.mean(outcomes)) if outcomes else None


def answer_spearman(human: list[float], predicted: list[float]) -> float | None:
    if len(human) < 2 or len(set(human)) < 2 or len(set(predicted)) < 2:
        return None
    return float(spearmanr(human, predicted).statistic)


def binary_f1_interval(
    gold: Sequence[bool], predicted: Sequence[bool], groups: Sequence[str], resamples: int, seed: int
) -> list[float]:
    """Estimate a percentile interval by resampling complete answer clusters."""
    counts = {}
    for truth, guess, key in zip(gold, predicted, groups, strict=True):
        row = counts.setdefault(key, np.zeros(3, dtype=int))
        row += (truth and guess, truth, guess)
    weights = np.random.default_rng(seed).multinomial(len(counts), [1 / len(counts)] * len(counts), resamples)
    correct, actual, found = (weights @ np.stack(list(counts.values()))).T
    f1 = np.divide(2 * correct, actual + found, out=np.zeros(resamples), where=actual + found > 0)
    return np.quantile(f1, [0.025, 0.975]).tolist()
