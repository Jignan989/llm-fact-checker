"""Flag explicit numeric conflicts only in closely matching local contexts."""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from decimal import Decimal

from .data import Passage

_MONTHS = {name.casefold(): month for month in range(1, 13)
           for name in (calendar.month_name[month], calendar.month_abbr[month])}
_MONTH_PATTERN = "|".join(sorted(_MONTHS, key=len, reverse=True))
_NUMBER = re.compile(
    rf"(?<!\w)(?:(?P<month>{_MONTH_PATTERN})\s+(?P<day>\d{{1,2}}),?\s+(?P<year>\d{{4}})"
    rf"|(?P<day2>\d{{1,2}})\s+(?P<month2>{_MONTH_PATTERN})\s+(?P<year2>\d{{4}})"
    rf"|(?P<iso>\d{{4}}-\d{{2}}-\d{{2}})"
    rf"|(?P<num>-?\d+(?:,\d{{3}})*(?:\.\d+)?)(?P<unit>%|\s+(?:percent|million|billion|km|kg)\b)?)(?!\w)",
    re.IGNORECASE,
)
_UNCERTAIN = re.compile(r"\b(?:not|no|never|around|about|roughly|least|most|more|less|between|approximately)\b")
_FRAME_STOP = {"a", "an", "the", "in", "on", "at", "of", "for", "as", "to", "is", "was",
               "were", "are", "has", "had", "been", "about"}


@dataclass(frozen=True, slots=True)
class Number:
    value: Decimal | tuple[int, int, int]
    kind: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class NumericConflict:
    claim_value: str
    evidence_value: str
    evidence: Passage


def numbers(text: str) -> list[Number]:
    result = []
    for match in _NUMBER.finditer(text):
        if match["iso"]:
            value = tuple(map(int, match["iso"].split("-")))
            kind = "date"
        elif match["month"] or match["month2"]:
            value = (int(match["year"] or match["year2"]),
                     _MONTHS[(match["month"] or match["month2"]).casefold()], int(match["day"] or match["day2"]))
            kind = "date"
        else:
            raw = match["num"]
            value = Decimal(raw.replace(",", ""))
            unit = (match["unit"] or "").strip().lower()
            kind = "percent" if unit in {"%", "percent"} else unit
            if not kind and raw.isdigit() and len(raw) == 4 and 1000 <= value <= 2100:
                kind = "year"
        result.append(Number(value, kind, match.start(), match.end()))
    return result


def _frame(text: str, position: int) -> set[str]:
    words = re.findall(r"[^\W\d_]+", text[:position].casefold())[-9:]
    return set(words) - _FRAME_STOP


def _comparison(claim: Number, evidence: Number) -> tuple | None:
    if claim.kind == evidence.kind:
        return claim.value, evidence.value
    if claim.kind == "year" and evidence.kind == "date":
        return claim.value, evidence.value[0]
    return None


def find_conflict(claim: str, passages: list[Passage]) -> NumericConflict | None:
    """Require a shared subject/event frame and suppress conflicting evidence votes."""
    extracted = numbers(claim)
    if not extracted or _UNCERTAIN.search(claim.casefold()):
        return None
    for atom in extracted:
        frame = _frame(claim, atom.start)
        if len(frame) < 3:
            continue
        matches = []
        for passage in passages:
            if _UNCERTAIN.search(passage.text.casefold()):
                continue
            for candidate in numbers(passage.text):
                candidate_frame = _frame(passage.text, candidate.start)
                common = frame & candidate_frame
                comparison = _comparison(atom, candidate)
                if comparison is not None and len(common) >= 3 and len(common) / len(frame) >= 0.8:
                    matches.append((*comparison, passage))
        if matches and all(left != right for left, right, _ in matches):
            left, right, passage = matches[0]
            return NumericConflict(str(left), str(right), passage)
    return None
