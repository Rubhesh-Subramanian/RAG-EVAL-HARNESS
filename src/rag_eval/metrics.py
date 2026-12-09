"""Deterministic RAG metrics. No LLM judge needed, so scores are reproducible in CI."""

from __future__ import annotations

import re
from dataclasses import dataclass

REFUSAL_MARKERS = ("can't find", "cannot find", "not in the provided sources", "don't know", "do not know")


@dataclass
class EvalItem:
    id: str
    question: str
    facts: list[list[str]]  # each fact is a list of acceptable phrasings
    sources: list[str]
    answerable: bool = True


def normalise(text: str) -> str:
    text = text.lower().replace("’", "'")
    text = re.sub(r"\s+", " ", text)
    return text


def hit_at_k(retrieved: list[str], expected: list[str]) -> float:
    """1 if any expected source was retrieved, else 0."""
    return float(bool(set(retrieved) & set(expected)))


def reciprocal_rank(retrieved: list[str], expected: list[str]) -> float:
    for rank, src in enumerate(retrieved, 1):
        if src in expected:
            return 1.0 / rank
    return 0.0


def fact_recall(answer: str, facts: list[list[str]]) -> float:
    """Share of required facts present in the answer (any accepted phrasing counts)."""
    if not facts:
        return 1.0
    a = normalise(answer)
    found = sum(any(normalise(alt) in a for alt in alts) for alts in facts)
    return found / len(facts)


def is_refusal(answer: str) -> bool:
    a = normalise(answer)
    return any(m in a for m in REFUSAL_MARKERS)


@dataclass
class ItemScore:
    id: str
    answerable: bool
    hit: float
    rr: float
    recall: float
    refused: bool
    answer: str
    retrieved: list[str]

    @property
    def correct(self) -> bool:
        if self.answerable:
            return self.recall == 1.0 and not self.refused
        return self.refused


def score_item(item: EvalItem, answer: str, retrieved: list[str]) -> ItemScore:
    return ItemScore(
        id=item.id,
        answerable=item.answerable,
        hit=hit_at_k(retrieved, item.sources) if item.answerable else float("nan"),
        rr=reciprocal_rank(retrieved, item.sources) if item.answerable else float("nan"),
        recall=fact_recall(answer, item.facts) if item.answerable else float("nan"),
        refused=is_refusal(answer),
        answer=answer,
        retrieved=retrieved,
    )


def summarise(scores: list[ItemScore]) -> dict[str, float]:
    ans = [s for s in scores if s.answerable]
    neg = [s for s in scores if not s.answerable]

    def mean(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 3) if xs else float("nan")

    return {
        "hit_rate": mean([s.hit for s in ans]),
        "mrr": mean([s.rr for s in ans]),
        "fact_recall": mean([s.recall for s in ans]),
        "refusal_accuracy": mean([float(s.refused) for s in neg]),
        "false_refusal_rate": mean([float(s.refused) for s in ans]),
        "overall_accuracy": mean([float(s.correct) for s in scores]),
    }
