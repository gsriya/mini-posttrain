"""Agent loop: the model writes a search query, the harness runs the tool and inserts the result,
then the model writes the answer. Also builds SFT examples with loss masks."""
from __future__ import annotations
import random
import torch
from .data import Company
from .model import TinyGPT, Vocab
from .retrieval import BM25

def page(c: Company, rng: random.Random) -> str:
    """One knowledge-base record per company; field order shuffled so the model must read by key."""
    fields = [("city", c.city), ("year", c.year), ("sector", c.sector), ("ceo", c.ceo)]
    rng.shuffle(fields)
    return f"{c.name}: " + "; ".join(f"{k} {v}" for k, v in fields) + "."

def masked_example(text: str, vocab: Vocab, block: int) -> tuple[list[int], list[float]]:
    """Loss on everything after the question line, except tool output between <result> and </result>."""
    ids = vocab.encode(text)[: block + 1]
    m = [0.0] * len(ids)
    q_end = text.index("\n") + 1
    r0 = text.find("<result>")
    r1 = text.find("</result>")
    for i in range(q_end, len(ids)):
        if r0 != -1 and r0 + len("<result>") <= i < r1:
            continue
        m[i] = 1.0
    pad = block + 1 - len(ids)
    return ids + [0] * pad, m + [0.0] * pad

def batchify(exs: list[tuple[list[int], list[float]]]) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.tensor([e[0] for e in exs]), torch.tensor([e[1] for e in exs])

def run_agent(model: TinyGPT, vocab: Vocab, tool: BM25 | None, q: str,
              temperature: float = 0.0, gen: torch.Generator | None = None) -> dict[str, str]:
    prompt = f"Q: {q}\n<search>"
    query = model.generate(vocab.encode(prompt), "</search>", vocab, 40, temperature, gen).removesuffix("</search>")
    hits = tool.search(query) if tool else []
    result = hits[0] if hits else ""
    prompt2 = prompt + query + f"</search>\n<result>{result}</result>\nA:"
    ans = model.generate(vocab.encode(prompt2), "\n", vocab, 20, temperature, gen).strip()
    return {"query": query, "result": result, "answer": ans,
            "trace": f"Q: {q}\n<search>{query}</search>\n<result>{result}</result>\nA: {ans}\n"}

def run_closed(model: TinyGPT, vocab: Vocab, q: str) -> str:
    return model.generate(vocab.encode(f"Q: {q}\nA:"), "\n", vocab, 20).strip()
