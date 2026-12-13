import pytest

from factcheck.metrics import answer_spearman, classification, f1_intervals, recall_at_k


def test_metrics_and_reproducible_confidence_intervals() -> None:
    gold = ["SUPPORTED", "REFUTED", "NEI", "REFUTED"]
    predicted = ["SUPPORTED", "NEI", "NEI", "REFUTED"]
    metrics = classification(gold, predicted)
    assert metrics["confusion_matrix"] == [[1, 0, 0], [0, 1, 1], [0, 0, 1]]
    assert metrics["hallucination"]["f1"] == pytest.approx(2 / 3)
    first = f1_intervals(gold, predicted, 1000, 42)
    assert first == f1_intervals(gold, predicted, 1000, 42)
    assert first["macro_f1"][0] <= first["macro_f1"][1]
    assert recall_at_k([{"A B"}, {"C"}, set()], [["A_B"], ["X", "C"], ["N"]], 1) == 0.5
    assert answer_spearman([0.1, 0.2, 0.3], [0.5, 0.6, 0.7]) == 1.0


def test_unaligned_outputs_reduce_coverage_and_include_two_benchmark_classes() -> None:
    scores = classification(["SUPPORTED", "NEI"], ["SUPPORTED", "UNALIGNED"], ("SUPPORTED", "NEI"))
    assert scores["macro_f1"] == 0.5
    assert scores["labels"] == ["SUPPORTED", "NEI", "UNALIGNED"]
    assert scores["confusion_matrix"][1][2] == 1
