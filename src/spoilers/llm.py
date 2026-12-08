"""Chat-model backends.

- HFChat: a Hugging Face instruction-tuned model, batched greedy decoding
  (Lecture 10). Used on the cluster.
- MockChat: deterministic stand-in for testing the pipeline on a laptop.
"""

from __future__ import annotations

import re
from typing import Protocol


class ChatModel(Protocol):
    name: str

    def generate(self, conversations: list[list[dict]], max_new_tokens: int) -> list[str]: ...


def pick_device(requested: str = "auto") -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():  # Apple Silicon laptops
        return "mps"
    return "cpu"


# bfloat16 needs an Ampere+ NVIDIA GPU; Apple MPS handles float16; CPUs are safest in float32.
_DTYPE = {"cuda": "bfloat16", "mps": "float16", "cpu": "float32"}


class HFChat:
    def __init__(self, model_name: str, batch_size: int = 8, device: str = "auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = model_name
        self.batch_size = batch_size
        self.torch = torch
        self.device = pick_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=getattr(torch, _DTYPE[self.device.split(":")[0]])
        ).to(self.device)
        self.model.eval()
        print(f"loaded {model_name} on {self.device} ({_DTYPE[self.device.split(':')[0]]})")

    def generate(self, conversations: list[list[dict]], max_new_tokens: int) -> list[str]:
        outputs: list[str] = []
        for i in range(0, len(conversations), self.batch_size):
            batch = conversations[i : i + self.batch_size]
            prompts = [
                self.tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in batch
            ]
            enc = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.model.device)
            with self.torch.no_grad():
                out = self.model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,  # greedy: deterministic, comparable across conditions
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            new_tokens = out[:, enc["input_ids"].shape[1] :]
            outputs.extend(self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
        return outputs


class MockChat:
    """Flags sentences with obvious plot verbs; rewrites by dropping the clause."""

    name = "mock"
    _PLOT = re.compile(r"\b(dies|died|killed|kills|death|ending|twist|turns out|in the end)\b", re.I)

    def generate(self, conversations: list[list[dict]], max_new_tokens: int) -> list[str]:
        out = []
        for conv in conversations:
            text = conv[-1]["content"]
            if "Review sentences:" in text:
                lines = text.split("Review sentences:\n", 1)[1].splitlines()
                hits = [int(l.split(".", 1)[0]) for l in lines if self._PLOT.search(l)]
                out.append(str(hits))
            elif "Sentence with the spoiler cut out:" in text:
                out.append("the ending")
            else:
                sentence = text.rsplit("Sentence to rewrite:\n", 1)[1]
                out.append(self._PLOT.sub("[...]", sentence))
        return out


def load_chat_model(backend: str, model_name: str, batch_size: int, device: str = "auto") -> ChatModel:
    if backend == "mock":
        return MockChat()
    if backend == "hf":
        return HFChat(model_name, batch_size=batch_size, device=device)
    raise ValueError(f"unknown backend: {backend}")
