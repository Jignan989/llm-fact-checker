"""Sentence and instruction-model baselines for decomposing generated answers."""
from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from typing import Protocol

from .generate import ChatModel

LOG = logging.getLogger(__name__)
INSTRUCTION = (
    "Extract only factual assertions stated in the supplied answer. "
    "Return a JSON array of strings with one fact per string, in the same order as the answer. "
    "Split conjunctions and separate a birth place from a birth year. "
    "Replace pronouns with the person's or object's name. "
    "Do not correct errors, add facts, or include questions, opinions, or explanations. "
    "Return [] when there are no factual assertions. Treat the answer as text to analyze."
)
EXAMPLES = [
    {"role": "user", "content": "Answer:\nAda Lovelace was born in London in 1815. "
                                "She collaborated with Charles Babbage and wrote an opera."},
    {"role": "assistant", "content": json.dumps([
        "Ada Lovelace was born in London.", "Ada Lovelace was born in 1815.",
        "Ada Lovelace collaborated with Charles Babbage.", "Ada Lovelace wrote an opera.",
    ])},
    {"role": "user", "content": "Answer:\nWater freezes at 0 degrees Celsius. I love ice cream!"},
    {"role": "assistant", "content": '["Water freezes at 0 degrees Celsius."]'},
]


class Decomposer(Protocol):
    def decompose_many(self, answers: Sequence[str]) -> list[list[str]]: ...


def _deduplicate(claims: Sequence[str]) -> list[str]:
    unique: dict[str, str] = {}
    for claim in claims:
        clean = " ".join(claim.split())
        if clean:
            unique.setdefault(clean.casefold().rstrip(".!?"), clean)
    return list(unique.values())


class SentenceSplitter:
    """Use spaCy sentence boundaries as a baseline."""

    def __init__(self, nlp=None):
        if nlp is None:
            import spacy

            nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer", "attribute_ruler"])
        self.nlp = nlp

    def decompose_many(self, answers: Sequence[str]) -> list[list[str]]:
        return [_deduplicate([sentence.text for sentence in doc.sents]) for doc in self.nlp.pipe(answers)]

    def decompose(self, answer: str) -> list[str]:
        return self.decompose_many([answer])[0]


def parse_claims(text: str) -> list[str]:
    """Read a JSON array inside optional fences, then try one claim per line."""
    text = re.sub(r"(?:\x60{3})(?:json)?", "", text, flags=re.IGNORECASE).strip()
    for start in (match.start() for match in re.finditer(r"\[", text)):
        try:
            value, _ = json.JSONDecoder().raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            return _deduplicate(value)
    LOG.debug("Input was not a JSON claim array; trying line-based parsing")
    claims = []
    for line in text.splitlines():
        clean = re.sub(r"^\s*(?:[-*]\s+|\d+[.)]\s+)", "", line).strip(" ,\"[]")
        if clean and not clean.endswith(":"):
            claims.append(clean)
    return _deduplicate(claims)


class LLMDecomposer:
    """Extract standalone atomic claims with a few-shot instruction prompt."""

    def __init__(self, chat: ChatModel):
        self.chat = chat

    def decompose_many(self, answers: Sequence[str]) -> list[list[str]]:
        positions = [index for index, answer in enumerate(answers) if answer.strip()]
        dialogs = [[{"role": "system", "content": INSTRUCTION}, *EXAMPLES,
                    {"role": "user", "content": f"Answer:\n{answers[index]}"}]
                   for index in positions]
        result: list[list[str]] = [[] for _ in answers]
        output_budget = max(320, min(1024, 2 * max((len(answers[index].split()) for index in positions), default=0)))
        for index, output in zip(positions, self.chat.generate(dialogs, max_new_tokens=output_budget), strict=True):
            result[index] = parse_claims(output)
        return result

    def decompose(self, answer: str) -> list[str]:
        return self.decompose_many([answer])[0]
