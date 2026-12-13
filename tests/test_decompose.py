import spacy

from factcheck.decompose import LLMDecomposer, SentenceSplitter, parse_claims


def test_parse_fences_deduplication_and_fallback() -> None:
    fence = chr(96) * 3
    assert parse_claims(f'{fence}json\n["One.", "one", "Two."]\n{fence}') == ["One.", "Two."]
    assert parse_claims("Facts:\n1. One.\n- Two.") == ["One.", "Two."]
    assert parse_claims('["One."], ["Two."]') == ["One.", "Two."]
    assert parse_claims("[]") == []


def test_sentence_and_injected_chat() -> None:
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    assert SentenceSplitter(nlp).decompose("One. Two?") == ["One.", "Two?"]

    class ToyChat:
        def generate(self, dialogs, max_new_tokens):
            assert len(dialogs) == 2 and dialogs[0][-1]["content"].endswith("Target sentence: One.")
            return ['["One."]', '["Two."]']

    decomposer = LLMDecomposer(ToyChat(), SentenceSplitter(nlp))
    assert decomposer.decompose_many(["One.", "", "Two."]) == [["One."], [], ["Two."]]
    assert decomposer.decompose("Grace Hopper was born in New York in 1906.") == [
        "Grace Hopper was born in New York.", "Grace Hopper was born in 1906.",
    ]
