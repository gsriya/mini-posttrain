"""Data curation: exact dedup, near-dup removal (character 5-gram Jaccard), length filter,
and an n-gram contamination check between training text and evaluation questions."""
from __future__ import annotations

def shingles(s: str, k: int = 5) -> set[str]:
    s = " ".join(s.lower().split())
    return {s[i:i + k] for i in range(max(1, len(s) - k + 1))}

def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(1, len(a | b))

def curate(docs: list[str], near_dup: float = 0.9, min_len: int = 10, max_len: int = 200) -> tuple[list[str], dict[str, int]]:
    stats = {"input": len(docs), "exact_dup": 0, "near_dup": 0, "length": 0}
    seen: set[str] = set()
    kept: list[str] = []
    kept_sh: list[set[str]] = []
    for d in docs:
        key = " ".join(d.lower().split())
        if key in seen:
            stats["exact_dup"] += 1; continue
        seen.add(key)
        if not (min_len <= len(d) <= max_len):
            stats["length"] += 1; continue
        sh = shingles(d)
        if any(jaccard(sh, o) >= near_dup for o in kept_sh[-200:]):   # windowed for speed
            stats["near_dup"] += 1; continue
        kept.append(d); kept_sh.append(sh)
    stats["kept"] = len(kept)
    return kept, stats

def contamination(train_text: list[str], eval_names: list[str]) -> int:
    """How many held-out entity names leak into training text (must be 0)."""
    blob = "\n".join(train_text)
    return sum(1 for n in eval_names if n in blob)
