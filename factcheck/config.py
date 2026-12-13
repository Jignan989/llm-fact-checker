"""Typed experiment configuration shared by the command-line tools and demo."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

NLI_MODELS = {
    "deberta-small": "cross-encoder/nli-deberta-v3-small",
    "roberta": "FacebookAI/roberta-large-mnli",
    "deberta-large": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
}
RETRIEVERS = ("bm25", "dense", "hybrid", "hybrid-rerank")


@dataclass(frozen=True, slots=True)
class Config:
    """Run settings. Paths are relative to the repository working directory."""

    seed: int = 42
    device: str = "cpu"
    batch_size: int = 8
    eval_size: int = 50
    calibration_size: int = 90
    distractor_pages: int = 500
    corpus: str = "data/wiki_subset/dev.parquet"
    cache_dir: str = "data/cache"
    output_dir: str = "outputs"
    factscore_path: str = "data/factscore"
    custom_path: str = "data/custom/claims_labeled.jsonl"
    decomposition: str = "llm"
    generator_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    verifier_model: str = NLI_MODELS["deberta-small"]
    dense_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    retriever: str = "bm25"
    aggregation: str = "max"
    threshold: float = 0.65
    top_k: int = 5
    numeric: bool = False
    bootstrap_samples: int = 1000

    def __post_init__(self) -> None:
        choices = {
            "device": {"auto", "cpu", "cuda"},
            "decomposition": {"sentence", "llm"},
            "retriever": set(RETRIEVERS),
            "aggregation": {"max", "concat"},
        }
        for field, allowed in choices.items():
            if getattr(self, field) not in allowed:
                raise ValueError(f"{field} must be one of {', '.join(sorted(allowed))}")
        if not 0 <= self.threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        for field in ("batch_size", "top_k", "eval_size", "calibration_size", "bootstrap_samples"):
            value = getattr(self, field)
            if type(value) is not int or value < 1:
                raise ValueError(f"{field} must be a positive integer")
        if self.distractor_pages < 0:
            raise ValueError("distractor_pages must be nonnegative")
        if self.retriever == "hybrid-rerank" and self.top_k > 20:
            raise ValueError("hybrid-rerank uses at most 20 candidates")


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    """Load a YAML mapping and apply repeatable key=value CLI overrides."""
    with Path(path).open(encoding="utf-8") as source:
        values = yaml.safe_load(source) or {}
    if not isinstance(values, dict):
        raise ValueError("Configuration must contain a YAML mapping")
    for override in overrides or []:
        key, separator, raw = override.partition("=")
        if not separator or not key:
            raise ValueError(f"Expected key=value, got {override!r}")
        values[key] = yaml.safe_load(raw)
    return Config(**values)


def parser_for(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/dev.yaml")
    parser.add_argument("--limit", type=int, help="Limit evaluation rows or selected inputs")
    parser.add_argument("--set", metavar="KEY=VALUE", action="append", default=[])
    return parser


def config_from_args(args: argparse.Namespace) -> Config:
    config = load_config(args.config, args.set)
    return replace(config, eval_size=args.limit) if args.limit is not None else config
