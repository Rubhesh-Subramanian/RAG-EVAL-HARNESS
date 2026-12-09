"""Provider-agnostic LLM wrapper plus an offline extractive baseline.

LLM_PROVIDER=anthropic|openai selects a real model (LLM_MODEL overrides the default).
With no provider, the extractive baseline answers with the best-matching source sentence,
so the whole harness runs in CI without an API key.
"""

from __future__ import annotations

import os
import re
from typing import Protocol

from .bm25 import tokenize

REFUSAL = "I can't find that in the provided sources."


class LLM(Protocol):
    name: str

    def complete(self, system: str, prompt: str) -> str: ...


class AnthropicLLM:
    def __init__(self) -> None:
        import anthropic

        self.client = anthropic.Anthropic()
        self.name = os.getenv("LLM_MODEL", "claude-sonnet-5-5")

    def complete(self, system: str, prompt: str) -> str:
        msg = self.client.messages.create(model=self.name, max_tokens=400, system=system,
                                          messages=[{"role": "user", "content": prompt}])
        return msg.content[0].text


class OpenAILLM:
    def __init__(self) -> None:
        from openai import OpenAI

        self.client = OpenAI()
        self.name = os.getenv("LLM_MODEL", "gpt-4o-mini")

    def complete(self, system: str, prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.name,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}])
        return resp.choices[0].message.content or ""


class ExtractiveLLM:
    """Baseline: returns the context sentence with the most query-word overlap."""

    name = "extractive-baseline"

    def __init__(self, min_overlap: int = 2):
        self.min_overlap = min_overlap

    def complete(self, system: str, prompt: str) -> str:
        context, _, question = prompt.rpartition("Question:")
        context = context.replace("Sources:", " ")
        q = set(tokenize(question))
        best, best_score = "", 0
        # Split on sentence ends, newlines and [n] source markers
        for sentence in re.split(r"(?<=[.!?])\s+|\n+|\[\d+\]", context):
            score = len(q & set(tokenize(sentence)))
            if score > best_score:
                best, best_score = sentence.strip(), score
        if best_score < self.min_overlap:
            return REFUSAL
        return best


def get_llm() -> LLM:
    provider = os.getenv("LLM_PROVIDER", "").lower()
    if provider == "anthropic":
        return AnthropicLLM()
    if provider == "openai":
        return OpenAILLM()
    return ExtractiveLLM()
