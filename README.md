# mini-posttrain

**The whole LLM loop at toy scale, measured honestly:** data generation → curation → pre-training → SFT → DPO → evaluation of a **retrieval agent**. Everything runs in PyTorch on 2 CPU cores in about 18 minutes.

The point is not the model size (0.8M parameters, character-level). The point is the workflow and the evaluation discipline: held-out data, no contamination, ablations, error analysis, and reporting the experiment that failed.

## The task
- **A synthetic world of 500 companies**, each with 4 facts: city, founding year, sector, CEO. Names and facts are random, so nothing can be known in advance.
- **Train split (300 companies):** their facts appear in the pre-training text and in SFT questions.
- **DPO split (100 companies):** used only for preference pairs.
- **Test split (100 companies):** never appear in any training text. They exist only in the search index.
- **What a correct answer on the test split proves:** the model must *use the tool*. It can't have memorised the fact.

The agent's format (the harness runs the tool and inserts the result):
```
Q: Who runs Ravezo?
<search>Ravezo ceo</search>
<result>Ravezo: year 1972; ceo Cleo; city Turin; sector security.</result>
A: Cleo
```

## Pipeline (`train.py`)
1. **Data generation** (`mpt/data.py`): paraphrased fact sentences from several templates, plus question templates.
2. **Curation** (`mpt/curate.py`):
   - exact deduplication (removed **240** of 2,640 documents)
   - near-duplicate removal (character 5-gram Jaccard ≥ 0.9; removed 2)
   - length filter
   - **contamination check**: **0** held-out company names appear in training text
3. **Pre-training:** a character-level decoder (4 layers, d=128, fused causal attention, weight tying) trained on the packed curated text.
4. **SFT**, two variants from the same pre-trained checkpoint:
   - closed-book question answering
   - retrieval agent: BM25 search tool (`mpt/retrieval.py`); the loss is masked on the question and on tool output, so the model only learns its own actions
5. **DPO** on the agent's *own sampled mistakes* for the DPO-split companies (511 preference pairs). Run twice:
   - plain DPO
   - DPO + NLL on the chosen answer
6. **Evaluation** (greedy decoding, 400 questions per set):
   - exact match
   - valid tool-call rate
   - retrieval hit rate
   - a tool-disabled ablation
   - error analysis by attribute

## Results (`docs/results.json`, `docs/error_analysis.json`)
| Model | Seen companies (EM) | **Unseen companies (EM)** | Valid tool call (unseen) |
|---|---|---|---|
| Closed-book SFT | 17.0% | 8.5% | – |
| **Retrieval agent (SFT)** | **71.5%** | **57.3%** | 99.5% |
| Agent with the tool disabled (ablation) | – | 0.25% | – |
| Agent + plain DPO | 28.5% | 25.8% | 82.8% |
| Agent + DPO + NLL | 58.5% | 51.0% | 97.5% |

What the numbers show:
- **Tool use works and is actually used.** On unseen companies the agent reaches 57.3%, against 8.5% closed-book. Switch the tool off and it drops to 0.25%.
- **The bottleneck is copying, not search.** Search finds the right record 99.5% of the time. Accuracy by attribute:

  | Sector | City | CEO | Year |
  |---|---|---|---|
  | 99% | 72% | 56% | **2%** |

  The tiny model guesses a plausible year (or a name it saw often) instead of copying the exact value from the retrieved record. Examples are in `docs/error_analysis.json`.
- **DPO did not help here, and I report that.**
  - *The bug I found:* my first DPO run left dropout on in the policy but not in the reference model, so the two disagreed at step 0. The fix is in this version: the log now shows `chosen-vs-ref +0.00` at step 0.
  - *Plain DPO after the fix:* it still lowers the log-probability of the *chosen* traces by about 5 nats and collapses tool use (82.8% valid calls). This is a known DPO failure mode.
  - *DPO + NLL:* adding an NLL term on the chosen trace keeps chosen likelihood above the reference (+0.52) and recovers most of the loss. It is still 6 points below SFT.
  - *Why:* most mistakes are copying errors that sampling at temperature 1 rarely fixes, so the preference signal is weak. I did not tune DPO against the test set.

## Limitations
- Toy scale: 0.8M parameters, character-level, a synthetic world, 400 test questions per row (about ±5 points 95% CI).
- The DPO hyperparameters (β=0.1, lr, 300 steps) are standard choices, not tuned on a validation split.
- One run per configuration. The seed is fixed, but there is no multi-seed variance yet.

## Next steps
- Fix the copy bottleneck: more SFT diversity in values, a larger model, or subword tokens for numbers.
- Choose DPO settings on the DPO split (not the test split); try IPO or KTO.
- Rejection-sampling fine-tuning as a stronger baseline than DPO.
- Multi-seed confidence intervals.

## Run
```
pip install -r requirements.txt
python -m pytest -q tests      # 5 tests: curation, contamination, search tool, loss masking, model learning
python train.py                # ~18 min on 2 CPU cores; writes docs/results.json, docs/train_log.txt
```
CI (`.github/workflows/ci.yml`) runs a lint check and the tests on every push.

Author: Sriya Gurrawar · github.com/gsriya
