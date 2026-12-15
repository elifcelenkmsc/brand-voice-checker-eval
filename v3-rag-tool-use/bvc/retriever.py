"""A small, dependency-free BM25 retriever over the guideline corpus.

Retrieval is deliberately simple and inspectable: chunks are the `## [ID] Title`
sections of guidelines.md, scored with BM25 (Okapi). Swapping in embeddings later
means replacing `Retriever.search` only.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

STOPWORDS = set(
    "a an and are as at be but by for from has have in is it its of on or so that the "
    "their this to was we will with you your our not no any".split()
)


def _stem(tok: str) -> str:
    for suf in ("ing", "ed", "es", "s", "ly"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 4:
            return tok[: -len(suf)]
    return tok


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9£%]+", text.lower())
    return [_stem(t) for t in toks if t not in STOPWORDS]


@dataclass
class Chunk:
    id: str
    title: str
    text: str


def load_chunks(path: str | Path) -> list[Chunk]:
    raw = Path(path).read_text(encoding="utf-8")
    chunks = []
    for m in re.finditer(r"^## \[([A-Z0-9-]+)\] (.+?)\n(.*?)(?=^## \[|\Z)", raw, re.S | re.M):
        chunks.append(Chunk(m.group(1), m.group(2).strip(), m.group(3).strip()))
    if not chunks:
        raise ValueError(f"no '## [ID] Title' chunks found in {path}")
    return chunks


class Retriever:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        # Titles and ids are included so a query like "testimonial" hits RISK-TESTIMONIAL.
        self.docs = [tokenize(f"{c.title} {c.title} {c.text}") for c in chunks]
        self.avgdl = sum(len(d) for d in self.docs) / len(self.docs)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        q = tokenize(query)
        scored = []
        for chunk, doc, tf in zip(self.chunks, self.docs, self.tf):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    denom = f + self.k1 * (1 - self.b + self.b * len(doc) / self.avgdl)
                    s += self.idf[t] * f * (self.k1 + 1) / denom
            if s > 0:
                scored.append((chunk, s))
        scored.sort(key=lambda x: -x[1])
        return scored[:k]

    def get(self, chunk_id: str) -> Chunk | None:
        return next((c for c in self.chunks if c.id == chunk_id), None)
