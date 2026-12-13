"""Batched NLI scoring with model-configured labels and evidence aggregation."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .data import Passage
from .utils import adaptive_batches, resolve_device


@dataclass(frozen=True, slots=True)
class NLIScore:
    entailment: float
    contradiction: float
    neutral: float


@dataclass(frozen=True, slots=True)
class EvidenceScores:
    """Scores and associated premises, in retrieval order."""

    probabilities: tuple[NLIScore, ...]
    evidence: tuple[Passage, ...]


@dataclass(frozen=True, slots=True)
class Verdict:
    label: str
    confidence: float
    evidence: Passage | None
    scores: EvidenceScores


def label_indices(id2label: dict) -> dict[str, int]:
    """Resolve all three semantic NLI labels from a model config."""
    aliases = {
        "entailment": "entailment", "entails": "entailment",
        "contradiction": "contradiction", "contradicts": "contradiction",
        "neutral": "neutral",
    }
    indices = {aliases[str(label).strip().lower()]: int(index) for index, label in id2label.items()
               if str(label).strip().lower() in aliases}
    if set(indices) != {"entailment", "contradiction", "neutral"} or len(id2label) != 3:
        raise ValueError(f"Expected explicit three-way NLI labels, got {id2label!r}")
    return indices


def decide(scores: EvidenceScores, threshold: float) -> Verdict:
    """Compare the strongest entailment and contradiction against the threshold."""
    if not scores.probabilities:
        return Verdict("NEI", 1.0, None, scores)
    entail = max(range(len(scores.probabilities)), key=lambda i: scores.probabilities[i].entailment)
    contradict = max(range(len(scores.probabilities)), key=lambda i: scores.probabilities[i].contradiction)
    p_entail = scores.probabilities[entail].entailment
    p_contradict = scores.probabilities[contradict].contradiction
    if p_entail >= threshold and p_entail > p_contradict:
        return Verdict("SUPPORTED", p_entail, scores.evidence[entail], scores)
    if p_contradict >= threshold and p_contradict > p_entail:
        return Verdict("REFUTED", p_contradict, scores.evidence[contradict], scores)
    index = entail if p_entail >= p_contradict else contradict
    return Verdict("NEI", 1 - max(p_entail, p_contradict), scores.evidence[index], scores)


class NLIVerifier:
    """Tokenize passage/claim pairs and run a pretrained NLI classifier."""

    def __init__(self, model: str, device: str, batch_size: int):
        self.model_id = model
        self.requested_device = device
        self.batch_size = batch_size
        self.model = None

    def load(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if self.model is not None:
            return
        self.device = resolve_device(self.requested_device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_id, torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        )
        self.indices = label_indices(model.config.id2label)
        self.model = model.to(self.device).eval()

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[NLIScore]:
        if not pairs:
            return []
        self.load()

        def infer(block: Sequence[tuple[str, str]]) -> list[NLIScore]:
            import torch

            premises, hypotheses = zip(*block, strict=True)
            inputs = self.tokenizer(list(premises), list(hypotheses), truncation=True,
                                    padding=True, max_length=512, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                matrix = self.model(**inputs).logits.float().softmax(dim=-1).cpu().tolist()
            return [NLIScore(**{key: row[index] for key, index in self.indices.items()}) for row in matrix]

        return adaptive_batches(pairs, self.batch_size, infer)

    def score(
        self, claims: list[str], passages: list[list[Passage]], aggregation: str
    ) -> list[EvidenceScores]:
        if aggregation not in {"max", "concat"}:
            raise ValueError(f"Unknown aggregation: {aggregation}")
        premises = []
        for hits in passages:
            if hits and aggregation == "concat":
                premises.append([Passage("\n".join(hit.text for hit in hits),
                                         " | ".join(dict.fromkeys(hit.page_title for hit in hits)), -1)])
            else:
                premises.append(hits)
        pairs = [(passage.text, claim) for claim, hits in zip(claims, premises, strict=True) for passage in hits]
        scores = iter(self.score_pairs(pairs))
        return [EvidenceScores(tuple(next(scores) for _ in hits), tuple(hits)) for hits in premises]

    def verify(
        self, claims: list[str], passages: list[list[Passage]], aggregation: str, threshold: float
    ) -> list[Verdict]:
        return [decide(scores, threshold) for scores in self.score(claims, passages, aggregation)]
