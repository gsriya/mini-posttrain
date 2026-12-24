"""Tiny character-level GPT (pre-norm decoder) in PyTorch."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

class Vocab:
    def __init__(self, chars: str) -> None:
        self.chars = ["<pad>"] + sorted(set(chars))
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    def encode(self, s: str) -> list[int]:
        return [self.stoi.get(c, self.stoi.get(" ", 0)) for c in s]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.chars[i] for i in ids if i > 0)

    def __len__(self) -> int:
        return len(self.chars)

class Block(nn.Module):
    def __init__(self, d: int, h: int, block: int, p: float) -> None:
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.h, self.p = h, p
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(p))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.p if self.training else 0.0)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x))

class TinyGPT(nn.Module):
    def __init__(self, vocab: int, d: int = 192, layers: int = 4, heads: int = 6, block: int = 256, p: float = 0.1) -> None:
        super().__init__()
        self.block = block
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(block, d)
        self.blocks = nn.ModuleList(Block(d, heads, block, p) for _ in range(layers))
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight          # weight tying

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        T = idx.size(1)
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x))

    @torch.no_grad()
    def generate(self, ids: list[int], stop: str, vocab: Vocab, max_new: int = 60,
                 temperature: float = 0.0, gen: torch.Generator | None = None) -> str:
        """Greedy (temperature 0) or sampled decoding until `stop` appears in the generated text."""
        self.eval()
        out = ""
        x = list(ids)
        for _ in range(max_new):
            logits = self(torch.tensor([x[-self.block:]]))[0, -1]
            if temperature > 0:
                nxt = int(torch.multinomial(torch.softmax(logits / temperature, -1), 1, generator=gen))
            else:
                nxt = int(logits.argmax())
            x.append(nxt); out += vocab.chars[nxt] if nxt else ""
            if out.endswith(stop):
                break
        return out

def seq_logprob(model: TinyGPT, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Sum of log-probs of target tokens where mask m == 1 (x: B x T inputs incl. targets)."""
    logits = model(x[:, :-1])
    lp = torch.log_softmax(logits, -1).gather(-1, x[:, 1:, None]).squeeze(-1)
    return (lp * m[:, 1:]).sum(-1)

def masked_ce(model: TinyGPT, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    logits = model(x[:, :-1])
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="none")
    mm = m[:, 1:].reshape(-1)
    return (loss * mm).sum() / mm.sum().clamp(min=1)
