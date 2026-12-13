"""Seeding, adaptive inference batches, and resumable output writing."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import TypeVar

import numpy as np

LOG = logging.getLogger(__name__)
T = TypeVar("T")
R = TypeVar("R")


def seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use a Colab GPU runtime or --set device=cpu.")
    return requested


def batches(items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


def adaptive_batches(
    items: Sequence[T], size: int, infer: Callable[[Sequence[T]], list[R]]
) -> list[R]:
    """Retry the same items at half the batch size after a CUDA OOM."""
    import torch

    results = []
    start = 0
    while start < len(items):
        block = items[start:start + size]
        try:
            output = infer(block)
        except RuntimeError as exc:
            oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "cuda out of memory" in str(exc).lower()
            if not oom or len(block) == 1:
                raise
            size = max(1, len(block) // 2)
        else:
            if len(output) != len(block):
                raise ValueError("Inference returned a different number of outputs than inputs")
            results.extend(output)
            start += len(block)
            continue
        LOG.warning("CUDA out of memory; retrying inference with batch size %d", size)
        torch.cuda.empty_cache()
    return results


def stable_digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


class CheckpointWriter:
    """Read durable rows and append new blocks, repairing a partial final record."""

    def __init__(self, path: Path, fingerprint: str):
        self.path = path
        self.fingerprint_path = path.with_suffix(".run.json")
        if self.fingerprint_path.exists():
            metadata = json.loads(self.fingerprint_path.read_text(encoding="utf-8"))
            if metadata["fingerprint"] != fingerprint:
                raise ValueError(f"Existing checkpoint has different settings: {path.parent}")
        elif path.exists():
            raise ValueError(f"Checkpoint metadata is missing: {self.fingerprint_path}")
        else:
            atomic_json(self.fingerprint_path, {"fingerprint": fingerprint})
        self.rows = self._read()

    def _read(self) -> list[dict]:
        if not self.path.exists():
            return []
        rows = []
        with self.path.open("rb+") as source:
            while True:
                offset = source.tell()
                line = source.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    source.truncate(offset)
                    break
                rows.append(json.loads(line))
        if len({row["id"] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate checkpoint IDs: {self.path}")
        return rows

    def append(self, rows: list[dict]) -> None:
        if not rows:
            return
        with self.path.open("ab") as output:
            for row in rows:
                output.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
            output.flush()
            os.fsync(output.fileno())
        self.rows.extend(rows)
        if os.environ.get("FACTCHECK_HF_REPO"):
            from .colab import sync_checkpoint

            sync_checkpoint(self.path.parent)
