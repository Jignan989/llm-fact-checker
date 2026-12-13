import pytest

from factcheck.data import Passage
from factcheck.verify import EvidenceScores, NLIScore, NLIVerifier, decide, label_indices


def test_model_label_order_and_aggregation(monkeypatch) -> None:
    assert label_indices({"1": "NEUTRAL", "0": "entailment", 2: "Contradiction"}) == {
        "neutral": 1, "entailment": 0, "contradiction": 2,
    }
    with pytest.raises(ValueError, match="explicit"):
        label_indices({0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"})
    a, b = Passage("A", "a", 0), Passage("B", "b", 0)
    scores = EvidenceScores((NLIScore(.7, .1, .2), NLIScore(.1, .85, .05)), (a, b))
    assert decide(scores, .75).label == "REFUTED"
    assert decide(scores, .75).evidence == b
    assert decide(scores, .95).label == "NEI"
    assert decide(EvidenceScores((), ()), .75).evidence is None
    model = NLIVerifier("toy", "cpu", 2)

    def score_pairs(pairs):
        assert pairs == [("A\nB", "claim")]
        return [NLIScore(.9, .05, .05)]

    monkeypatch.setattr(model, "score_pairs", score_pairs)
    assert model.verify(["claim"], [[a, b]], "concat", .7)[0].label == "SUPPORTED"
