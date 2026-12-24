import random
import torch
from mpt.data import make_world, documents, agent_trace
from mpt.curate import curate, contamination
from mpt.retrieval import BM25
from mpt.model import TinyGPT, Vocab, masked_ce
from mpt.agent import page, masked_example

def test_curation_removes_duplicates_and_reports():
    docs, st = curate(["Ab is in Lyon.", "Ab is in Lyon.", "ab  is in lyon.", "x"])
    assert docs == ["Ab is in Lyon."] and st["exact_dup"] == 2 and st["length"] == 1

def test_no_heldout_leak():
    w = make_world(50, seed=1)
    docs, _ = curate(documents(w[:40], random.Random(0)))
    assert contamination(docs, [c.name for c in w[40:]]) == 0

def test_bm25_finds_company_page():
    w = make_world(30, seed=2); r = random.Random(0)
    tool = BM25([page(c, r) for c in w])
    assert tool.search(f"{w[7].name} ceo")[0].startswith(w[7].name + ":")

def test_loss_mask_skips_tool_output():
    c = make_world(1)[0]
    text = agent_trace("Who runs X?", c, "ceo", "SECRET")
    v = Vocab(text)
    ids, m = masked_example(text, v, 160)
    masked_chars = "".join(v.chars[i] for i, k in zip(ids, m) if k == 0 and i)
    assert "SECRET" in masked_chars and "Q: Who runs X?" in masked_chars

def test_model_learns_tiny_sequence():
    torch.manual_seed(0)
    v = Vocab("abc\n"); m = TinyGPT(len(v), d=32, layers=1, heads=2, block=16, p=0.0)
    x = torch.tensor([v.encode("abcabcabcabcabcab")]); mk = torch.ones_like(x).float()
    opt = torch.optim.AdamW(m.parameters(), 1e-2)
    for _ in range(60):
        loss = masked_ce(m, x, mk); opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.1
