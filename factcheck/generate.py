"""Greedy chat generation shared by question answering and atomic decomposition."""
from __future__ import annotations

from collections.abc import Sequence

from .utils import adaptive_batches, resolve_device

Dialog = list[dict[str, str]]


class ChatModel:
    """Lazy-loaded Hugging Face causal LM with a left-padded chat batch."""

    def __init__(self, model: str, device: str, batch_size: int):
        self.model_id = model
        self.requested_device = device
        self.batch_size = batch_size
        self.model = None

    def _load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = resolve_device(self.requested_device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, padding_side="left", truncation_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id, torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        ).to(self.device).eval()

    def generate(self, dialogs: Sequence[Dialog], max_new_tokens: int) -> list[str]:
        if not dialogs:
            return []
        if self.model is None:
            self._load()

        def infer(block: Sequence[Dialog]) -> list[str]:
            import torch

            rendered = [self.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
                        for chat in block]
            inputs = self.tokenizer(rendered, padding=True, truncation=True, max_length=4096,
                                    add_special_tokens=False, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                output = self.model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                    temperature=None, top_p=None, top_k=None, pad_token_id=self.tokenizer.pad_token_id,
                )
            return self.tokenizer.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)

        return adaptive_batches(dialogs, self.batch_size, infer)

    def answer(self, questions: Sequence[str]) -> list[str]:
        dialogs = [[
            {"role": "system", "content": "Answer the factual question in two to four concise sentences. "
                                          "Use specific facts and avoid speculation."},
            {"role": "user", "content": question},
        ] for question in questions]
        return [answer.strip() for answer in self.generate(dialogs, max_new_tokens=160)]
