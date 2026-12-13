"""Create a reproducible, editable audit of claim verification errors."""
from __future__ import annotations

import random
import re
from pathlib import Path

from .data import read_jsonl, title_key

CATEGORIES = (
    "retrieval miss", "NLI error", "bad decomposition", "ambiguous or time-sensitive claim", "numeric",
)
TIME_SENSITIVE = re.compile(r"\b(?:currently|today|latest|incumbent|as of|at present|recently|now)\b", re.I)


def _category(row: dict) -> str:
    if row.get("matched") is False:
        return "bad decomposition"
    required = {title_key(title) for title in row.get("gold_pages", [])}
    hits = {title_key(passage["page_title"]) for passage in row.get("retrieved", [])}
    if required and not required & hits:
        return "retrieval miss"
    if row.get("numeric_conflict") or row.get("numeric_claim"):
        return "numeric"
    if TIME_SENSITIVE.search(row["claim"]) or row.get("gold") == "NEI":
        return "ambiguous or time-sensitive claim"
    return "NLI error"


def collect_errors(fevers: list[Path], answers: list[Path], limit: int, seed: int):
    """Sample from the selected FEVER and answer-level runs without using test labels for selection."""
    import pandas as pd

    candidates = []
    for path in fevers:
        candidates.extend({"experiment": path.parent.name, **row} for row in read_jsonl(path)
                          if row["gold"] != row["prediction"])
    for path in answers:
        for answer in read_jsonl(path):
            for atom in answer["gold_atoms"]:
                if atom["matched"] and atom["gold"] == atom["prediction"]:
                    continue
                evidence = (answer["predictions"][atom["output_index"]].get("evidence") or {}
                            if atom["matched"] else {})
                candidates.append({"experiment": path.parent.name, "id": atom["answer_id"],
                                   **atom, "evidence": evidence})
    if not candidates:
        raise ValueError("No eligible errors found in the selected prediction files")
    rng = random.Random(seed)
    sample = rng.sample(candidates, min(limit, len(candidates)))
    return pd.DataFrame([
        {"experiment": row["experiment"], "id": row["id"], "category": _category(row),
         "claim": row["claim"], "gold": row["gold"], "prediction": row["prediction"],
         "evidence": (row.get("evidence") or {}).get("text", ""), "review_notes": ""}
        for row in sample
    ])


def summarize_errors(frame):
    import pandas as pd

    headings = frame.groupby("category").size().reindex(CATEGORIES, fill_value=0)
    examples = frame.groupby("category")["claim"].apply(lambda rows: " | ".join(rows.head(2)))
    return pd.DataFrame({"count": headings, "examples": examples}).fillna("").rename_axis("category").reset_index()
