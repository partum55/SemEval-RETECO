# Fine-tuning the re-ranker on RECOR

**Question.** The unadapted `BAAI/bge-reranker-base` makes the ranking *worse* than its own candidates
(dev nDCG@10 0.283 vs 0.322 for bge-base). Does fine-tuning it on our training conversations fix that?

**Answer: yes.** The fine-tuned model scores **0.438** on dev, +0.155 over the unadapted model and +0.116 over its
candidates (95% CIs above 0). With the hybrid candidates and RRF it reaches **0.493**, +0.093 over the final system
built on the unadapted `bge-reranker-v2-m3` (0.400).

## Setup

| | |
|---|---|
| Model | `BAAI/bge-reranker-base` (278M), CrossEncoder, max 512 tokens per (query, passage) pair |
| Query text | `rerank_query.build_rerank_query`, mode `q-all` (question + all earlier questions), budget 256 tokens: the same text as at evaluation |
| Candidates for negatives | `bge-base-qonly` top-100, **train split only** |
| Negatives | up to 30 per turn, positives excluded; candidates with word Jaccard > 0.8 to a relevant passage dropped as likely false negatives |
| Groups | 1 positive + 7 random negatives, at most 3 positives per turn (seed 0) |
| Validation | 10% of train conversations held out (50 of 496 conversations, 204 turns); split by conversation |
| Training | BinaryCrossEntropyLoss, AdamW, lr 2e-5, weight decay 0.01, warmup 10%, linear decay, 1 epoch, batch 16 x 2 accumulation, fp16 |
| Hardware | Kaggle, Tesla T4; 814 steps in 712 s (12 min) |
| Checkpoint choice | every 250 steps, re-ranking the top-50 of the held-out turns with `rerank.rerank_run`; dev is not used |

Data (`mining_stats.json`): 1,909 training turns, 26,048 pairs (3,256 positive), 30 negatives per turn on average,
35 near-duplicate negatives dropped.

## Validation (held-out train conversations, nDCG@10)

| step | 0 (unadapted) | 250 | 500 | **750** | 814 (end) |
|---|---|---|---|---|---|
| nDCG@10 | 0.386 | 0.402 | 0.427 | **0.441** | 0.429 |

Step 750 was kept (`train_log.json`); it clears the pre-set threshold of +0.005 over step 0.

## Dev results

Macro nDCG@10 over the 11 domains; 95% CI from the paired bootstrap over conversations (`stats.paired_bootstrap`).
All comparisons were written into `scripts/finetune_report.py` before the dev numbers were seen.

| system | nDCG@10 | T1 | T2 | T3 | T4 | T5+ |
|---|---|---|---|---|---|---|
| bge-base-qonly (first stage) | 0.322 | 0.308 | 0.305 | 0.334 | 0.365 | 0.341 |
| `rerank-ft-baseline-qonly` (unadapted bge-reranker-base) | 0.283 | 0.302 | 0.288 | 0.277 | 0.277 | 0.257 |
| **`rerank-ft-qonly` (fine-tuned)** | **0.438** | 0.452 | 0.413 | 0.445 | 0.449 | 0.482 |
| hybrid-qonly (first stage) | 0.353 | 0.331 | 0.345 | 0.363 | 0.394 | 0.357 |
| `rerank-ft-baseline-fused-qonly` (unadapted, hybrid + RRF 0.7) | 0.328 | 0.324 | 0.324 | 0.332 | 0.350 | 0.328 |
| **`rerank-ft-fused-qonly` (fine-tuned, hybrid + RRF 0.7)** | **0.493** | 0.473 | 0.454 | 0.517 | 0.559 | 0.551 |
| rerank-qonly (final system, m3, hybrid + RRF 0.7) | 0.400 | 0.399 | 0.401 | 0.414 | 0.421 | 0.306 |

| comparison | Δ nDCG@10 | 95% CI |
|---|---|---|
| fine-tuned − unadapted (bge-base candidates) | +0.155 | [+0.126, +0.184] |
| fine-tuned − its candidates (bge-base) | +0.116 | [+0.083, +0.148] |
| unadapted − its candidates (bge-base) | −0.039 | [−0.064, −0.014] |
| fine-tuned − unadapted (hybrid + RRF 0.7) | +0.165 | [+0.139, +0.192] |
| fine-tuned + RRF − its candidates (hybrid) | +0.141 | [+0.115, +0.167] |
| fine-tuned + RRF − final system with m3 | +0.093 | [+0.069, +0.116] |

The unadapted baseline reproduces the number measured independently with `run_rerank.py` in the re-ranker
experiments (0.2831), so both runs share the same environment.

## Is it memorisation?

The corpus is shared by train and dev, so a model could learn which passages tend to be relevant. Only **4 of the
1,665** relevant dev passages (0.2%) are relevant anywhere in train, and no dev turn has all its relevant passages
among them. The gain comes from learning the task (multi-turn questions against these passages), not from
remembering passages.

## Notes and limits

- Every setting was fixed before training (plan section "Налаштування й числа"); nothing was tuned on dev. The
  fusion weight 0.7 was taken from the m3 search on train, not re-tuned for this model.
- The fine-tuned model reads **all** earlier questions (`q-all`), the final m3 system the last two; that is likely why
  it does much better on the deepest turns (T5+: 0.551 vs 0.306).
- Choosing between the fine-tuned and the m3 system now uses dev, which was seen once for both; the gap
  (+0.093, CI well above 0) is far larger than the effects tuned on train.
- One run, one seed; no repeat over seeds.

## Reproduce

Kaggle notebook `notebooks/finetune_kaggle.ipynb` (GPU T4, internet on; code and bge-base document vectors attached
as Kaggle datasets), 42 minutes end to end:

```
uv run python scripts/run_dense.py --model bge-base --variants qonly
uv run python scripts/mine_negatives.py
uv run --with datasets --with accelerate python scripts/train_reranker.py
uv run python scripts/run_rerank.py --first-stage bge-base-qonly --model <model> --mode q-all --budget 256 --depth 50 --split dev --name rerank-ft-qonly
uv run python scripts/finetune_report.py
```

Model: `reteco-team/reranker-ft` on Hugging Face (private, team organisation). Full run log: `kaggle_run.log`.
