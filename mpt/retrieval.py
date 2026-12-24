"""BM25 search tool over one 'page' of facts per company (including companies the model never trained on)."""
from __future__ import annotations
import math
import re
from collections import Counter

def tok(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())

class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.tf = [Counter(tok(d)) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / len(docs)
        df: Counter[str] = Counter(w for t in self.tf for w in t)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.k1, self.b = k1, b

    def search(self, query: str, k: int = 1) -> list[str]:
        q = tok(query)
        scores = []
        for i, t in enumerate(self.tf):
            s = 0.0
            for w in q:
                if w in t:
                    f = t[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            scores.append(s)
        order = sorted(range(len(self.docs)), key=lambda i: -scores[i])
        return [self.docs[i] for i in order[:k] if scores[i] > 0]
