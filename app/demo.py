"""Run the local Gradio demo, or print a real-model Marie Curie example."""
from __future__ import annotations

import difflib
import html
import json
import logging
import re
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path

from factcheck.config import NLI_MODELS, RETRIEVERS, load_config, parser_for
from factcheck.data import Passage, load_corpus
from factcheck.generate import ChatModel
from factcheck.pipeline import AnswerResult, FactChecker
from factcheck.utils import seed_everything

EXAMPLE = "Marie Curie was born in Warsaw in 1867. She won two Nobel Prizes and discovered penicillin."
DEMO_PASSAGES = [
    Passage("Marie Curie was born on 7 November 1867 in Warsaw, Poland.", "Marie Curie", 0),
    Passage("Marie Curie was awarded two Nobel Prizes, in Physics in 1903 and Chemistry in 1911.", "Marie Curie", 1),
    Passage("Alexander Fleming discovered penicillin in 1928.", "Alexander Fleming", 0),
    Passage("Marie Curie and Pierre Curie discovered the elements polonium and radium in 1898.", "Marie Curie", 2),
]
COLORS = {"SUPPORTED": "#166534", "REFUTED": "#991b1b", "NEI": "#4b5563"}


def _badge(text: str, label: str) -> str:
    return (f'<mark style="background:{COLORS[label]};color:white;border-radius:4px;padding:2px 4px">'
            f'{html.escape(text)} <small>({label})</small></mark>')


def render_claims(result: AnswerResult) -> str:
    """Highlight alignable spans in the original and show all rewritten atoms."""
    words = list(re.finditer(r"\b\w+\b", result.answer))
    tokens = [match[0].casefold() for match in words]
    spans = []
    for claim in result.claims:
        matcher = difflib.SequenceMatcher(None, tokens, re.findall(r"\b\w+\b", claim.claim.casefold()),
                                          autojunk=False)
        match = matcher.find_longest_match()
        if match.size >= 3 or (match.size and match.size == len(matcher.b)):
            start, end = words[match.a].start(), words[match.a + match.size - 1].end()
            spans.append((start, end, claim.label))
    highlighted = []
    cursor = 0
    for start, end, label in sorted(spans, key=lambda span: (span[0], -(span[1] - span[0]))):
        if start >= cursor:
            highlighted.extend([html.escape(result.answer[cursor:start]), _badge(result.answer[start:end], label)])
            cursor = end
    highlighted.append(html.escape(result.answer[cursor:]))
    atoms = "".join(f"<li>{_badge(row.claim, row.label)}</li>" for row in result.claims)
    return f'<div style="white-space:pre-wrap">{"".join(highlighted)}</div><ol>{atoms}</ol>'


def build_demo(config_path: str = "configs/dev.yaml", overrides: list[str] | None = None):
    import gradio as gr

    config = load_config(config_path, overrides)
    seed_everything(config.seed)
    chat = ChatModel(config.generator_model, config.device, config.batch_size)
    corpus = DEMO_PASSAGES
    if Path(config.corpus).exists():
        local = load_corpus(config.corpus)
        seen = {passage.key for passage in local}
        corpus = [*local, *(passage for passage in DEMO_PASSAGES if passage.key not in seen)]

    @lru_cache(maxsize=2)
    def checker_for(retriever: str, verifier: str) -> FactChecker:
        return FactChecker(replace(config, retriever=retriever, verifier_model=verifier), corpus=corpus, chat=chat)

    def check(question: str, answer: str, retriever: str, verifier: str):
        if not answer.strip():
            if not question.strip():
                raise gr.Error("Enter a question or paste an answer.")
            answer = chat.answer([question])[0]
        result = checker_for(retriever, verifier).check(answer)
        rows = [[row.claim, row.label, round(row.confidence, 3), row.evidence.text[:320] if row.evidence else "",
                 row.source_title or ""] for row in result.claims]
        status = (f"**Hallucination score {result.hallucination_score:.1%}** · "
                  f"{len(rows)} claims · {'At least one refutation' if result.any_refuted else 'No refuted claims'}")
        if not rows:
            status = "**No factual claims were extracted.**"
        return render_claims(result), rows, status

    options = [(name, model) for name, model in NLI_MODELS.items()]
    if config.verifier_model not in NLI_MODELS.values():
        options.insert(0, (config.verifier_model, config.verifier_model))
    with gr.Blocks(title="LLM Fact Checker") as demo:
        gr.Markdown("# LLM Fact Checker")
        if corpus is DEMO_PASSAGES:
            gr.Markdown("Using the bundled Marie Curie and Alexander Fleming passages. "
                        "Build a Wikipedia subset for wider coverage.")
        with gr.Row():
            question = gr.Textbox(label="Question", placeholder="Generate an answer to a factual question")
            answer = gr.Textbox(label="Or paste an answer", lines=5, placeholder=EXAMPLE)
        with gr.Row():
            retriever = gr.Dropdown(RETRIEVERS, value=config.retriever, label="Retriever")
            verifier = gr.Dropdown(options, value=config.verifier_model, label="Verifier")
        submit = gr.Button("Fact-check answer", variant="primary")
        status = gr.Markdown()
        annotated = gr.HTML(label="Highlighted answer")
        table = gr.Dataframe(headers=["Claim", "Label", "Confidence", "Evidence", "Source title"],
                             datatype=["str", "str", "number", "str", "str"], interactive=False)
        submit.click(check, [question, answer, retriever, verifier], [annotated, table, status])
        gr.Examples([["", EXAMPLE]], inputs=[question, answer])
    return demo


def main() -> None:
    parser = parser_for(__doc__)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int)
    parser.add_argument("--example", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    overrides = list(args.set)
    if args.example:
        config = load_config(args.config, overrides)
        seed_everything(config.seed)
        result = FactChecker(config, corpus=DEMO_PASSAGES[:args.limit]).check(EXAMPLE)
        print(json.dumps(asdict(result), indent=2, ensure_ascii=True))
        return
    build_demo(args.config, overrides).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
