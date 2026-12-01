"""The Library: one shared knowledge store for every member of the council.

Small models compress reasoning well but cannot hold the long tail of facts. Instead
of making every member bigger, the council keeps knowledge in RAM, once, and hands each
member the few passages a question needs. This is BM25 over local text files; swap in
a product-key memory or a vector index for scale.
"""
from __future__ import annotations

import glob
import math
import re
from collections import Counter, defaultdict

_WORD = re.compile(r"[a-z0-9]+")
_STOP = set("the a an of to in and or is are was were be by for on with as at from that this it its".split())


def _tok(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP]


class Library:
    def __init__(self, passages: list[str] | None = None, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs: list[str] = []
        self.lens: list[int] = []
        self.index: dict[str, list[tuple[int, int]]] = defaultdict(list)
        if passages:
            self.add(passages)

    def add(self, passages: list[str]):
        for p in passages:
            i = len(self.docs)
            toks = _tok(p)
            self.docs.append(p)
            self.lens.append(len(toks))
            for w, tf in Counter(toks).items():
                self.index[w].append((i, tf))

    @classmethod
    def from_files(cls, patterns: list[str], chunk_words: int = 180) -> "Library":
        passages = []
        for pat in patterns:
            for path in sorted(glob.glob(pat)):
                words = open(path, encoding="utf-8", errors="replace").read().split()
                for s in range(0, len(words), chunk_words):
                    passages.append(" ".join(words[s:s + chunk_words]))
        return cls(passages)

    def search(self, query: str, k: int = 3) -> list[tuple[float, str]]:
        if not self.docs:
            return []
        N = len(self.docs)
        avg = sum(self.lens) / N
        scores: dict[int, float] = defaultdict(float)
        for w in set(_tok(query)):
            posting = self.index.get(w)
            if not posting:
                continue
            idf = math.log(1 + (N - len(posting) + 0.5) / (len(posting) + 0.5))
            for i, tf in posting:
                denom = tf + self.k1 * (1 - self.b + self.b * self.lens[i] / avg)
                scores[i] += idf * tf * (self.k1 + 1) / denom
        best = sorted(scores.items(), key=lambda kv: -kv[1])[:k]
        return [(s, self.docs[i]) for i, s in best]

    def notes(self, query: str, k: int = 3, max_chars: int = 1800) -> str:
        hits = self.search(query, k)
        if not hits:
            return ""
        body = "\n".join(f"[{j + 1}] {p}" for j, (_, p) in enumerate(hits))
        return "Reference notes (may be incomplete or irrelevant):\n" + body[:max_chars] + "\n\n"
