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
    "List every individual fact stated in the target sentence, one fact per item. "
    "Resolve pronouns with the context. Separate birthplace and birth date. "
    "Copy facts faithfully, even if they are false. Do not take facts from preceding context or "
    "add unstated details. Skip opinions and questions. Return a JSON list, or [] if there are no facts."
)
EXAMPLES = [
    {"role": "user", "content": "Context: Ada Lovelace was a mathematician.\n"
                                "Target sentence: She was born in London in 1815."},
    {"role": "assistant", "content": json.dumps([
        "Ada Lovelace was born in London.", "Ada Lovelace was born in 1815.",
    ])},
    {"role": "user", "content": "Context: Albert Einstein was a physicist.\n"
                                "Target sentence: He lived in Switzerland and discovered penicillin."},
    {"role": "assistant", "content": '["Albert Einstein lived in Switzerland.", "Albert Einstein discovered penicillin."]'},
]
_DATE = r"(?:\d{4}|\d{1,2} [A-Za-z]+ \d{4}|[A-Za-z]+ \d{1,2},? \d{4})"
_PLACE = r"(?:in|at) [A-Z][\w'’., -]*?"
_BIRTH = re.compile(
    rf"(?P<lead>.+? (?:was|were) born) (?:(?P<place_first>{_PLACE}) (?P<date_last>(?:in|on) {_DATE})"
    rf"|(?P<date_first>(?:in|on) {_DATE}) (?P<place_last>{_PLACE}))"
)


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
    parsed = []
    parsed_array = False
    cursor = 0
    for start in (match.start() for match in re.finditer(r"\[", text)):
        if start < cursor:
            continue
        try:
            value, length = json.JSONDecoder().raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            parsed_array = True
            parsed.extend(value)
            cursor = start + length
    if parsed_array:
        return _deduplicate(parsed)
    LOG.debug("Input was not a JSON claim array; trying line-based parsing")
    claims = []
    for line in text.splitlines():
        clean = re.sub(r"^\s*(?:[-*]\s+|\d+[.)]\s+)", "", line).strip(" ,\"[]")
        if clean and not clean.endswith(":"):
            claims.append(clean)
    return _deduplicate(claims)


def _split_explicit_birth_details(sentence: str) -> list[str]:
    """Retain both stated facts in an unambiguous birthplace-and-date clause."""
    match = _BIRTH.fullmatch(sentence.strip().rstrip(".!?"))
    if not match or match["lead"].split()[0].casefold() in {"he", "she", "they", "it", "i", "we", "you"}:
        return []
    place = match["place_first"] or match["place_last"]
    if re.search(r"\b(?:and|but|while|which|before|after)\b", place, flags=re.IGNORECASE):
        return []
    date = match["date_first"] or match["date_last"]
    return [f"{match['lead']} {place}.", f"{match['lead']} {date}."]


def _grounded(claim: str, context: str, target: str) -> bool:
    """Reject invented proper names and numbers during extraction."""
    anchors = set(re.findall(r"\w+", f"{context} {target}".casefold()))
    candidate_anchors = re.findall(r"\b(?:[A-Z][a-z]+\b|\d+(?:\.\d+)?)", claim)
    return all(anchor.casefold() in anchors for anchor in candidate_anchors)


class LLMDecomposer:
    """Extract standalone atomic claims with a few-shot instruction prompt."""

    def __init__(self, chat: ChatModel, splitter: SentenceSplitter | None = None):
        self.chat = chat
        self.splitter = splitter

    def decompose_many(self, answers: Sequence[str]) -> list[list[str]]:
        if self.splitter is None:
            self.splitter = SentenceSplitter()
        sentences = self.splitter.decompose_many(answers)
        result = [[[] for _ in group] for group in sentences]
        prompts, positions = [], []
        for answer_index, group in enumerate(sentences):
            for sentence_index, target in enumerate(group):
                literal = _split_explicit_birth_details(target)
                if literal:
                    result[answer_index][sentence_index] = literal
                    continue
                context = " ".join(group[max(0, sentence_index - 2):sentence_index])
                prompts.append([{"role": "system", "content": INSTRUCTION}, *EXAMPLES,
                                {"role": "user", "content": f"Context: {context}\nTarget sentence: {target}"}])
                positions.append((answer_index, sentence_index, context, target))
        if prompts:
            outputs = self.chat.generate(prompts, max_new_tokens=192)
            for (answer_index, sentence_index, context, target), output in zip(positions, outputs, strict=True):
                claims = parse_claims(output)
                grounded = [claim for claim in claims if _grounded(claim, context, target)]
                result[answer_index][sentence_index] = grounded or ([target] if claims else [])
        return [_deduplicate([claim for group in row for claim in group]) for row in result]

    def decompose(self, answer: str) -> list[str]:
        return self.decompose_many([answer])[0]
