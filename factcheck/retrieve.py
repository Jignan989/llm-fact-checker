"""Lexical, dense, fusion, and reranking retrieval for sentence passages."""
from __future__ import annotations

import logging
import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Protocol

import numpy as np

from .data import Passage, load_corpus
from .utils import adaptive_batches, resolve_device, stable_digest

LOG = logging.getLogger(__name__)
BGE_QUERY = "Represent this sentence for searching relevant passages: "


class Retriever(Protocol):
    def retrieve(self, claims: list[str], k: int) -> list[list[Passage]]: ...


def _tokens(text: str) -> list[str]:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    tokens = re.findall(r"\w+", text.casefold())
    return [token for token in tokens if token not in ENGLISH_STOP_WORDS or token in {"no", "not", "never"}] or tokens


class BM25Retriever:
    """Rank text plus Wikipedia page titles with BM25."""

    def __init__(self, corpus: Sequence[Passage]):
        from rank_bm25 import BM25Okapi

        self.corpus = list(corpus)
        tokenized = [_tokens(f"{row.page_title.replace('_', ' ')} {row.text}") for row in corpus]
        self.index = BM25Okapi(tokenized) if any(tokenized) else None
        self.postings = {}
        if self.index is not None:
            by_token = defaultdict(lambda: ([], []))
            for index, frequencies in enumerate(self.index.doc_freqs):
                for token, count in frequencies.items():
                    by_token[token][0].append(index)
                    by_token[token][1].append(count)
            self.postings = {token: (np.asarray(indexes), np.asarray(counts))
                             for token, (indexes, counts) in by_token.items()}
            lengths = np.asarray(self.index.doc_len)
            self.penalty = self.index.k1 * (1 - self.index.b + self.index.b * lengths / self.index.avgdl)

    def retrieve(self, claims: list[str], k: int) -> list[list[Passage]]:
        if k < 1 or self.index is None:
            return [[] for _ in claims]
        result = []
        for claim in claims:
            scores = np.zeros(len(self.corpus))
            matches = np.zeros(len(self.corpus), dtype=bool)
            for term in _tokens(claim):
                if term in self.postings:
                    indexes, counts = self.postings[term]
                    matches[indexes] = True
                    scores[indexes] += (self.index.idf[term] * counts * (self.index.k1 + 1)
                                        / (counts + self.penalty[indexes]))
            candidates = np.flatnonzero(matches)
            ranked = candidates[np.argsort(-scores[candidates], kind="stable")[:k]]
            result.append([self.corpus[index] for index in ranked])
        return result


class DenseRetriever:
    """Search an inner-product FAISS index of unit-normalized BGE embeddings."""

    def __init__(self, corpus: Sequence[Passage], model: str, device: str,
                 batch_size: int, cache_dir: Path, encoder=None):
        self.corpus = list(corpus)
        self.model_id = model
        self.requested_device = device
        self.batch_size = batch_size
        self.cache_dir = cache_dir
        self.encoder = encoder
        self.index = None

    def _encode(self, texts: list[str]) -> np.ndarray:
        def infer(block: Sequence[str]) -> list[np.ndarray]:
            return list(self.encoder.encode(list(block), batch_size=len(block),
                                            normalize_embeddings=True, show_progress_bar=False))

        return np.ascontiguousarray(adaptive_batches(texts, self.batch_size, infer), dtype=np.float32)

    def _build(self) -> None:
        import faiss
        from sentence_transformers import SentenceTransformer

        if self.encoder is None:
            self.encoder = SentenceTransformer(self.model_id, device=resolve_device(self.requested_device))
        docs = [f"{row.page_title.replace('_', ' ')}. {row.text}" for row in self.corpus]
        cache_key = stable_digest([self.model_id, self.requested_device, docs])
        cache = self.cache_dir / f"embeddings-{cache_key}.npy"
        if cache.exists():
            LOG.info("Loading cached dense embeddings from %s", cache)
            embeddings = np.load(cache, allow_pickle=False)
        else:
            LOG.info("Embedding %d passages with %s", len(docs), self.model_id)
            from tqdm.auto import tqdm

            from .utils import batches

            segments = batches(docs, 1024)
            embeddings = np.concatenate([
                self._encode(list(block))
                for block in tqdm(segments, total=(len(docs) + 1023) // 1024, desc="Dense corpus embedding")
            ])
            cache.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=cache.parent, suffix=".npy", delete=False) as file:
                temp = Path(file.name)
                np.save(file, embeddings, allow_pickle=False)
            temp.replace(cache)
        if embeddings.ndim != 2 or len(embeddings) != len(self.corpus):
            raise ValueError(f"Invalid embedding array in {cache}")
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

    def retrieve(self, claims: list[str], k: int) -> list[list[Passage]]:
        if not claims or not self.corpus or k < 1:
            return [[] for _ in claims]
        if self.index is None:
            self._build()
        query_vectors = self._encode([BGE_QUERY + claim for claim in claims])
        _, indexes = self.index.search(query_vectors, min(k, len(self.corpus)))
        return [[self.corpus[index] for index in row] for row in indexes]


class HybridRetriever:
    """Fuse lexical and dense ranks through reciprocal rank fusion."""

    def __init__(self, lexical: Retriever, dense: Retriever, rank_constant: int = 60):
        self.lexical = lexical
        self.dense = dense
        self.rank_constant = rank_constant

    def retrieve(self, claims: list[str], k: int) -> list[list[Passage]]:
        if k < 1:
            return [[] for _ in claims]
        candidate_count = max(20, k)
        lexical = self.lexical.retrieve(claims, candidate_count)
        dense = self.dense.retrieve(claims, candidate_count)
        result = []
        for ranking_a, ranking_b in zip(lexical, dense, strict=True):
            scores = defaultdict(float)
            items = {}
            for ranking in (ranking_a, ranking_b):
                for position, passage in enumerate(ranking, start=1):
                    items[passage.key] = passage
                    scores[passage.key] += 1 / (self.rank_constant + position)
            result.append([items[key] for key in sorted(scores, key=lambda key: (-scores[key], key))[:k]])
        return result


class CrossEncoderReranker:
    """Score the top 20 retrieved passages against each query with a cross-encoder."""

    def __init__(self, retriever: Retriever, model: str, device: str, batch_size: int, encoder=None):
        self.retriever = retriever
        self.model_id = model
        self.device = device
        self.batch_size = batch_size
        self.encoder = encoder

    def retrieve(self, claims: list[str], k: int) -> list[list[Passage]]:
        if not claims or k < 1:
            return [[] for _ in claims]
        retrieved = self.retriever.retrieve(claims, 20)
        pairs = [(claim, passage.text) for claim, hits in zip(claims, retrieved, strict=True) for passage in hits]
        if not pairs:
            return retrieved
        if self.encoder is None:
            from sentence_transformers import CrossEncoder

            self.encoder = CrossEncoder(self.model_id, device=resolve_device(self.device), max_length=512)
        scores = iter(adaptive_batches(
            pairs, self.batch_size, lambda block: list(self.encoder.predict(
                list(block), batch_size=len(block), show_progress_bar=False)),
        ))
        return [[passage for _, passage in sorted(
                    [(next(scores), passage) for passage in hits], key=lambda item: -item[0])[:k]]
                for hits in retrieved]


def make_retriever(config, corpus: Sequence[Passage] | None = None) -> Retriever:
    """Build a configured retriever with lazy model loading."""
    corpus = load_corpus(config.corpus) if corpus is None else corpus
    if config.retriever == "dense":
        return DenseRetriever(corpus, config.dense_model, config.device, config.batch_size, Path(config.cache_dir))
    lexical = BM25Retriever(corpus)
    if config.retriever == "bm25":
        return lexical
    dense = DenseRetriever(corpus, config.dense_model, config.device, config.batch_size, Path(config.cache_dir))
    hybrid = HybridRetriever(lexical, dense)
    if config.retriever == "hybrid":
        return hybrid
    return CrossEncoderReranker(hybrid, config.reranker_model, config.device, config.batch_size)
