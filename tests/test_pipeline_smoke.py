from dataclasses import replace

import spacy

from factcheck.config import Config
from factcheck.data import Passage
from factcheck.decompose import SentenceSplitter
from factcheck.pipeline import FactChecker


def test_pipeline_runs_batched_tiny_transformer_on_cpu(tmp_path) -> None:
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n.\nmars\nearth\nhas\nmoons\n", encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab))
    tokenizer.save_pretrained(tmp_path)
    config = BertConfig(vocab_size=10, hidden_size=12, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=16, id2label={0: "neutral", 1: "entailment", 2: "contradiction"})
    BertForSequenceClassification(config).save_pretrained(tmp_path)
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    checker = FactChecker(
        replace(Config(), verifier_model=str(tmp_path), top_k=2),
        decomposer=SentenceSplitter(nlp),
        corpus=[Passage("Mars has two moons.", "Mars", 0), Passage("Earth has one moon.", "Earth", 0),
                Passage("Jupiter has moons.", "Jupiter", 0)],
    )
    result = checker.check("Mars has moons. Earth has moons. Jupiter has moons.")
    assert len(result.claims) == 3
    assert all(row.source_title in {"Mars", "Earth", "Jupiter"} for row in result.claims)
    assert all(0 <= row.confidence <= 1 for row in result.claims)
    assert result.any_refuted == any(row.label == "REFUTED" for row in result.claims)
    assert checker.check("").claims == ()
