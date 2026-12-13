"""Batched composition of decomposition, retrieval, and claim verification."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

from .config import Config
from .data import Passage
from .decompose import Decomposer, LLMDecomposer, SentenceSplitter
from .generate import ChatModel
from .numeric import NumericConflict, find_conflict
from .retrieve import Retriever, make_retriever
from .verify import EvidenceScores, NLIVerifier, decide


@dataclass(frozen=True, slots=True)
class ClaimResult:
    claim: str
    label: str
    confidence: float
    evidence: Passage | None
    retrieved: tuple[Passage, ...]
    numeric_conflict: NumericConflict | None = None

    @property
    def source_title(self) -> str | None:
        return self.evidence.page_title if self.evidence else None


@dataclass(frozen=True, slots=True)
class AnswerResult:
    answer: str
    claims: tuple[ClaimResult, ...]
    hallucination_score: float
    any_refuted: bool


def finalize_claim(
    claim: str, scores: EvidenceScores, hits: list[Passage], threshold: float, numeric: bool
) -> ClaimResult:
    verdict = decide(scores, threshold)
    conflict = find_conflict(claim, hits) if numeric else None
    if conflict and verdict.label == "NEI":
        # The numeric rule is a heuristic, so its confidence is the decision cutoff.
        return ClaimResult(claim, "REFUTED", threshold, conflict.evidence, tuple(hits), conflict)
    return ClaimResult(claim, verdict.label, verdict.confidence, verdict.evidence, tuple(hits), conflict)


class FactChecker:
    """Check raw answers or pre-decomposed claims against a configured corpus."""

    def __init__(
        self, config: Config, *, corpus: list[Passage] | None = None,
        decomposer: Decomposer | None = None, retriever: Retriever | None = None,
        verifier: NLIVerifier | None = None, chat: ChatModel | None = None,
    ):
        self.config = config
        self._corpus = corpus
        self._decomposer = decomposer
        self._retriever = retriever
        self.verifier = verifier or NLIVerifier(config.verifier_model, config.device, config.batch_size)
        self.chat = chat or ChatModel(config.generator_model, config.device, config.batch_size)

    @property
    def decomposer(self) -> Decomposer:
        if self._decomposer is None:
            self._decomposer = (SentenceSplitter() if self.config.decomposition == "sentence"
                                else LLMDecomposer(self.chat))
        return self._decomposer

    @property
    def retriever(self) -> Retriever:
        if self._retriever is None:
            self._retriever = make_retriever(self.config, self._corpus)
        return self._retriever

    def score_claims(
        self, claims: list[str], evidence: list[list[Passage]] | None = None
    ) -> tuple[list[list[Passage]], list[EvidenceScores], dict[str, float]]:
        if not claims:
            return [], [], {"retrieval": 0.0, "verification": 0.0}
        start = perf_counter()
        hits = self.retriever.retrieve(claims, self.config.top_k) if evidence is None else evidence
        retrieved = perf_counter()
        scores = self.verifier.score(claims, hits, self.config.aggregation)
        return hits, scores, {"retrieval": retrieved - start, "verification": perf_counter() - retrieved}

    def check_claims(self, claims: list[str]) -> list[ClaimResult]:
        hits, scores, _ = self.score_claims(claims)
        return [finalize_claim(claim, score, retrieved, self.config.threshold, self.config.numeric)
                for claim, score, retrieved in zip(claims, scores, hits, strict=True)]

    def check_many(self, answers: list[str]) -> list[AnswerResult]:
        if not answers:
            return []
        groups = self.decomposer.decompose_many(answers)
        verdicts = iter(self.check_claims([claim for group in groups for claim in group]))
        results = []
        for answer, group in zip(answers, groups, strict=True):
            claims = tuple(next(verdicts) for _ in group)
            refuted = sum(row.label == "REFUTED" for row in claims)
            results.append(AnswerResult(answer, claims, refuted / len(claims) if claims else 0.0, bool(refuted)))
        return results

    def check(self, answer: str) -> AnswerResult:
        return self.check_many([answer])[0]
