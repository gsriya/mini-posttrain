"""Full pipeline: data -> curation -> pre-training -> SFT (closed-book vs retrieval agent) -> DPO -> evaluation.
Writes docs/results.json. CPU only: about 15 minutes on 2 cores."""
from __future__ import annotations
import copy, json, random, time
import torch
import torch.nn.functional as F
from mpt.data import make_world, documents, questions, closed_book, agent_trace, ATTRS
from mpt.curate import curate, contamination
from mpt.retrieval import BM25
from mpt.model import TinyGPT, Vocab, masked_ce, seq_logprob
from mpt.agent import page, masked_example, batchify, run_agent, run_closed

torch.set_num_threads(2); torch.manual_seed(0); random.seed(0)
BLOCK, R = 160, random.Random(0)
LOG: list[str] = []
def log(s: str) -> None:
    print(s, flush=True); LOG.append(s)

# ---- data ------------------------------------------------------------------------------------------
world = make_world(500, seed=0)
R.shuffle(world)
train_w, dpo_w, test_w = world[:300], world[300:400], world[400:]
docs, cstats = curate(documents(train_w, R))
pages = [page(c, R) for c in world]
tool = BM25(pages)
leak = contamination(docs, [c.name for c in dpo_w + test_w])
log(f"curation {cstats}; held-out names leaked into training text: {leak}")
chars = "".join(docs) + "".join(pages) + "Q:A<>/search result?\n" + "".join(t for c in world for t in c.name)
for qt in __import__("mpt.data", fromlist=["QUESTION_TEMPLATES"]).QUESTION_TEMPLATES.values():
    chars += "".join(qt)
V = Vocab(chars)

def train(model: TinyGPT, exs, steps: int, lr: float, bs: int = 16, tag: str = "") -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    model.train(); t0 = time.time()
    for s in range(steps):
        x, m = batchify(random.sample(exs, bs))
        loss = masked_ce(model, x, m)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if s % 200 == 0 or s == steps - 1:
            log(f"{tag} step {s} loss {loss.item():.3f} ({time.time()-t0:.0f}s)")

# ---- pre-training on curated text (packed) ----------------------------------------------------------
stream = V.encode(" ".join(docs))
pre = [(stream[i:i + BLOCK + 1], [1.0] * (BLOCK + 1)) for i in range(0, len(stream) - BLOCK - 1, BLOCK // 2)]
base = TinyGPT(len(V), d=128, layers=4, heads=4, block=BLOCK)
log(f"params {sum(p.numel() for p in base.parameters())}, pretrain sequences {len(pre)}")
if not __import__("os").path.exists("docs/sft.pt"):
    train(base, pre, 800, 2e-3, tag="pretrain")

# ---- SFT data ---------------------------------------------------------------------------------------
sft_q = questions(train_w, R, k=2)
closed_exs = [masked_example(closed_book(q, c, a), V, BLOCK) for q, c, a in sft_q]
agent_exs = []
for q, c, a in sft_q:
    hits = tool.search(f"{c.name} {a}")
    agent_exs.append(masked_example(agent_trace(q, c, a, hits[0] if hits else ""), V, BLOCK))

import os
if os.path.exists("docs/sft.pt"):                      # resume: skip pre-training and SFT
    ck = torch.load("docs/sft.pt")
    closed = copy.deepcopy(base); closed.load_state_dict(ck["closed"])
    agent = copy.deepcopy(base); agent.load_state_dict(ck["agent"])
    log("loaded SFT checkpoints from docs/sft.pt")
else:
    closed = copy.deepcopy(base); train(closed, closed_exs, 1000, 1e-3, tag="sft-closed")
    agent = copy.deepcopy(base); train(agent, agent_exs, 1000, 1e-3, tag="sft-agent")
    torch.save({"closed": closed.state_dict(), "agent": agent.state_dict()}, "docs/sft.pt")

# ---- evaluation -------------------------------------------------------------------------------------
def evaluate(model: TinyGPT, world_part, mode: str, use_tool: bool = True, n: int | None = None) -> dict[str, float]:
    qs = questions(world_part, random.Random(123), k=1)[:n]
    em = calls = hit = 0
    for q, c, a in qs:
        if mode == "closed":
            em += run_closed(model, V, q) == c.get(a)
        else:
            r = run_agent(model, V, tool if use_tool else None, q)
            em += r["answer"] == c.get(a); calls += c.name in r["query"]; hit += r["result"].startswith(c.name + ":")
    out = {"n": len(qs), "exact_match": em / len(qs)}
    if mode == "agent":
        out |= {"valid_tool_call": calls / len(qs), "retrieval_hit": hit / len(qs)}
    return out

RES: dict = {"curation": cstats, "heldout_name_leaks": leak, "params": sum(p.numel() for p in base.parameters())}
RES["closed_book_sft"] = {"seen_companies": evaluate(closed, train_w[:100], "closed"), "unseen_companies": evaluate(closed, test_w, "closed")}
RES["agent_sft"] = {"seen_companies": evaluate(agent, train_w[:100], "agent"), "unseen_companies": evaluate(agent, test_w, "agent"),
                    "unseen_companies_tool_disabled": evaluate(agent, test_w, "agent", use_tool=False)}
log(json.dumps(RES, indent=1))

# ---- DPO on companies not used in SFT ---------------------------------------------------------------
gen = torch.Generator().manual_seed(0)
pairs = []
for q, c, a in questions(dpo_w, R, k=2):
    for _ in range(3):
        r = run_agent(agent, V, tool, q, temperature=1.0, gen=gen)
        if r["answer"] != c.get(a):
            hits = tool.search(f"{c.name} {a}")
            chosen = agent_trace(q, c, a, hits[0] if hits else "")
            pairs.append((masked_example(chosen, V, BLOCK), masked_example(r["trace"], V, BLOCK)))
            break
log(f"DPO pairs from model's own sampled mistakes: {len(pairs)}")
RES["dpo_pairs"] = len(pairs)
def dpo(alpha: float, lr: float, steps: int = 300, beta: float = 0.1, tag: str = "dpo") -> TinyGPT:
    """DPO against the frozen SFT model; alpha > 0 adds NLL on the chosen trace (keeps good answers likely)."""
    torch.manual_seed(1); random.seed(1)
    ref = copy.deepcopy(agent).eval(); pol = copy.deepcopy(agent)
    opt = torch.optim.AdamW(pol.parameters(), lr=lr)
    for s in range(steps):
        bt = random.sample(pairs, min(16, len(pairs)))
        xc, mc = batchify([p[0] for p in bt]); xr, mr = batchify([p[1] for p in bt])
        pol.eval()                                     # dropout off: policy and reference must match at step 0
        with torch.no_grad():
            rc, rr = seq_logprob(ref, xc, mc), seq_logprob(ref, xr, mr)
        pc, pr = seq_logprob(pol, xc, mc), seq_logprob(pol, xr, mr)
        pref = -F.logsigmoid(beta * ((pc - rc) - (pr - rr))).mean()
        nll = -(pc / mc[:, 1:].sum(-1)).mean()
        loss = pref + alpha * nll
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
        if s % 100 == 0 or s == steps - 1:
            log(f"{tag} step {s} pref {pref.item():.3f} nll {nll.item():.3f} chosen-vs-ref {(pc - rc).mean().item():+.2f}")
    return pol

if pairs:
    plain = dpo(alpha=0.0, lr=5e-5, tag="dpo-plain")
    RES["agent_sft_dpo_plain"] = {"seen_companies": evaluate(plain, train_w[:100], "agent"), "unseen_companies": evaluate(plain, test_w, "agent")}
    reg = dpo(alpha=1.0, lr=2e-5, tag="dpo+nll")
    RES["agent_sft_dpo_nll"] = {"seen_companies": evaluate(reg, train_w[:100], "agent"), "unseen_companies": evaluate(reg, test_w, "agent")}

json.dump(RES, open("docs/results.json", "w"), indent=2)
open("docs/train_log.txt", "w").write("\n".join(LOG) + "\n")
log(json.dumps(RES, indent=1))
