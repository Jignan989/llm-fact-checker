import numpy as np

from factcheck.data import Passage
from factcheck.retrieve import BM25Retriever, CrossEncoderReranker, DenseRetriever, HybridRetriever


def test_retrieval_rank_fusion_and_embedding_cache(tmp_path) -> None:
    corpus = [Passage("Mars has two moons.", "Mars", 0), Passage("Earth has a moon.", "Earth", 0),
              Passage("Cabbages are vegetables.", "Cabbage", 0)]

    class Encoder:
        calls = []

        def encode(self, values, **kwargs):
            self.calls.extend(values)
            return np.array([[1, 0] if "Mars" in text else [0, 1] for text in values], dtype=np.float32)

    lexical = BM25Retriever(corpus)
    assert lexical.retrieve(["Mars moons"], 1) == [[corpus[0]]]
    assert lexical.retrieve(["unmatched"], 5) == [[]]
    encoder = Encoder()
    dense = DenseRetriever(corpus, "toy", "cpu", 2, tmp_path, encoder)
    assert HybridRetriever(lexical, dense).retrieve(["Mars moons"], 1) == [[corpus[0]]]
    assert any(row.startswith("Represent this sentence") for row in encoder.calls)
    assert len(list(tmp_path.glob("*.npy"))) == 1
    encoder.calls.clear()
    assert DenseRetriever(corpus, "toy", "cpu", 2, tmp_path, encoder).retrieve(["Mars"], 1) == [[corpus[0]]]
    assert len(encoder.calls) == 1

    class Reranker:
        def predict(self, pairs, **kwargs):
            return [1 if "Earth" in text else 0 for _, text in pairs]

    assert CrossEncoderReranker(lexical, "toy", "cpu", 2, Reranker()).retrieve(["Mars Earth"], 1) == [[corpus[1]]]
