"""Load documents and split them into overlapping word-window chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    text: str


def parse_doc(raw: str) -> tuple[dict[str, str], str]:
    """Split a markdown file with simple `key: value` front matter into (meta, body)."""
    meta: dict[str, str] = {}
    body = raw
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, flags=re.DOTALL)
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
        body = m.group(2)
    return meta, body.strip()


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    words = text.split()
    if not words:
        return []
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def load_corpus(directory: Path, size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(directory.glob("*.md")):
        meta, body = parse_doc(path.read_text(encoding="utf-8"))
        source = meta.get("source", path.stem)
        for i, text in enumerate(chunk_text(body, size, overlap)):
            chunks.append(Chunk(id=f"{path.stem}#{i}", source=source, text=text))
    if not chunks:
        raise FileNotFoundError(f"No .md documents found in {directory}")
    return chunks
