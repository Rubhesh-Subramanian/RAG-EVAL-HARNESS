"""The RAG system under test: BM25 retrieval + grounded generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .bm25 import BM25
from .corpus import Chunk, load_corpus
from .llm import LLM, REFUSAL

SYSTEM = (
    "Answer the question using ONLY the numbered sources. Quote exact figures. "
    f"If the sources do not contain the answer, reply exactly: {REFUSAL}"
)


@dataclass
class PipelineConfig:
    corpus_dir: str = "data/sample_corpus"
    chunk_size: int = 60
    chunk_overlap: int = 15
    top_k: int = 3
    min_score: float = 0.0  # retrieval scores below this are dropped


@dataclass
class RAGResult:
    question: str
    answer: str
    retrieved: list[Chunk] = field(default_factory=list)

    @property
    def retrieved_sources(self) -> list[str]:
        # Keep rank order, drop duplicates
        return list(dict.fromkeys(c.source for c in self.retrieved))


class RAGPipeline:
    def __init__(self, config: PipelineConfig, llm: LLM, root: Path = Path(".")):
        self.config = config
        self.llm = llm
        self.chunks = load_corpus(root / config.corpus_dir, config.chunk_size, config.chunk_overlap)
        self.index = BM25([c.text for c in self.chunks])

    def run(self, question: str) -> RAGResult:
        hits = [(i, s) for i, s in self.index.top(question, self.config.top_k) if s >= self.config.min_score]
        retrieved = [self.chunks[i] for i, _ in hits]
        if not retrieved:
            return RAGResult(question, REFUSAL, [])
        context = "\n\n".join(f"[{n}] {c.text}" for n, c in enumerate(retrieved, 1))
        prompt = f"Sources:\n{context}\n\nQuestion: {question}"
        return RAGResult(question, self.llm.complete(SYSTEM, prompt), retrieved)
